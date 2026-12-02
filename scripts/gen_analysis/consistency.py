"""E-A3, part 2 (C4): can a blind receiver flag its own confident failures? GPU job.

The diffusion receiver's failures are mostly sharp (failures.py: 54-57% of its class flips look as
real as the originals), so image quality cannot flag them, and on the plain DiT the disagreement
between draws did not either (AUROC 0.38-0.48). This tests a channel-consistency check: re-encode
each reconstruction through the transmitter (DINOv2 features, both encoders, the 16-QAM snap) and
compare the symbols it would have sent with the symbols actually received. A receiver holds the
transmitter's weights, so it can compute this without the original.

    residual_<stream> = mean_k |y_k - z'_k|^2 / sigma2_hat

z' = re-encoded symbols, y = received symbols, sigma2_hat = mean |y|^2 - E_s, the blind energy
estimate of the noise power (no SNR is told). A reconstruction consistent with what was sent gives
about 1; one that would have been sent as different symbols gives more.

On the N class-spread test images (the evaluation's indexing, channel seeds and draw-0 sampling seed,
so draw 0 is the scored reconstruction), per SNR, DRAWS reconstructions from the same received
symbols. Saves OUT.npz with, per <snr>:
    res_sem_<snr>, res_det_<snr>   (DRAWS, N)  the normalised residuals per stream
    ser_sem_<snr>, ser_det_<snr>   (DRAWS, N)  fraction of re-encoded symbols that differ from the
                                               transmitted ones (oracle diagnostic, needs the original)
    sig2_<snr>                     (N,)        the blind noise estimate; true_sig2_<snr> the truth
    top1_<snr>, ptop1_<snr>        (DRAWS, N)  ConvNeXt-L top-1 class of each draw and its probability
    cls_<snr>                      (DRAWS, N, D) unit DINOv2 CLS embeddings (draw disagreement)
and orig_top1 (N,) for the originals. consistency_report.py turns these into AUROCs, risk-coverage,
best-of-N and a split-conformal acceptance rule.

usage: consistency.py RUN_DIR OUT.npz [--n 1000] [--draws 4] [--snrs -5,0,5] [--cfg 1.5] [--steps 10]
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from semcom.gen.evaluate import load_run, seed_of  # noqa: E402
from semcom.gen.frozen import load_frozen  # noqa: E402
from semcom.gen.model import to_symbols  # noqa: E402

argv = sys.argv[1:]
if "--wandb-mode" in argv:
    i = argv.index("--wandb-mode")
    del argv[i:i + 2]


def opt(flag, default):
    if flag in argv:
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


n, draws = int(opt("--n", "1000")), int(opt("--draws", "4"))
snrs = [float(v) for v in opt("--snrs", "-5,0,5").split(",")]
cfg_scale, steps = float(opt("--cfg", "1.5")), int(opt("--steps", "10"))
dry = "--dry-run" in argv
argv = [a for a in argv if a != "--dry-run"]
run, out = R / argv[0], Path(argv[1])
if dry:
    if not (run / "config.yaml").exists():
        raise SystemExit(f"{run}: no config.yaml")
    print(f"consistency: {run.name}, n={n}, draws={draws}, SNRs {snrs}, guidance {cfg_scale} -> {out}")
    sys.exit(0)
out.parent.mkdir(parents=True, exist_ok=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg = load_run(run, dev)
if not (cfg.cache_dir / "test_images.npy").exists():
    from semcom.gen.data import prepare  # noqa: E402

    prepare(cfg, dev)
vae, dino = load_frozen(cfg, dev)
images = np.load(cfg.cache_dir / "test_images.npy", mmap_mode="r")
lat_all = np.load(cfg.cache_dir / "test_latents.npy", mmap_mode="r")
dino_all = np.load(cfg.cache_dir / "test_dino.npy", mmap_mode="r")
idx = np.linspace(0, images.shape[0] - 1, n).round().astype(int)  # = evaluate --subset spread
eb = cfg.eval_batch
k_sem = cfg.c_sem * cfg.grid * cfg.grid // 2

import torchvision  # noqa: E402

cnx = torchvision.models.convnext_large(weights="IMAGENET1K_V1").to(dev).eval()
c_mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
c_std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def batch_of(sl):
    ii = idx[sl]
    return {"image": torch.from_numpy(np.asarray(images[ii])).float().div(255).to(dev),
            "latent": torch.from_numpy(np.asarray(lat_all[ii])).float().to(dev),
            "dino": torch.from_numpy(np.asarray(dino_all[ii])).float().to(dev)}


@torch.no_grad()
def convnext(x):
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        p = F.softmax(cnx((x - c_mean) / c_std).float(), 1)
    v, i = p.max(1)
    return i.cpu().numpy(), v.cpu().numpy()


@torch.no_grad()
def reencode(x):
    """The symbols the transmitter would send for image x: (z_sem, z_det), each (B, k, 2)."""
    feats, cls = dino(x, cfg.grid)
    z_s, z_d = model.transmit({"image": x, "dino": feats.float()})
    return z_s.float(), z_d.float(), F.normalize(cls.float(), dim=1)


if hasattr(model, "es_ref"):  # as evaluate, dump.py and posterior.py: the energy actually sent
    with torch.no_grad():
        z = torch.cat([model.channel_input(batch_of(slice(a, a + 50))).float().cpu() for a in range(0, n, 50)])
    model.es_ref.fill_(z.pow(2).sum(-1).mean().item())
es = float(model.es_ref.item()) if hasattr(model, "es_ref") else cfg.avg_power

res = {"index": idx, "draws": draws, "cfg": cfg_scale, "steps": steps, "es": es}
orig_top1 = np.zeros(n, np.int64)
for s in snrs:
    tag = f"{s:g}"
    keys = ("res_sem", "res_det", "ser_sem", "ser_det", "top1", "ptop1")
    arr = {k: np.zeros((draws, n)) for k in keys}
    cls_all = np.zeros((draws, n, dino.dim), np.float16)
    sig2, true_sig2 = np.zeros(n), np.zeros(n)
    for b in range((n + eb - 1) // eb):
        sl = slice(b * eb, min(n, (b + 1) * eb))
        batch, m = batch_of(sl), sl.stop - sl.start
        snr_t = torch.full((m,), s, device=dev)
        with torch.no_grad():
            if s == snrs[0]:
                orig_top1[sl] = convnext(batch["image"])[0]
            z_s, z_d = model.transmit(batch)
            chg = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))
            y_s, y_d, _ = model.received_rx(batch, snr_t, chg)
            y = torch.cat([to_symbols(y_s), to_symbols(y_d)], dim=1).float()
            z = torch.cat([z_s, z_d], dim=1).float()
            p_y = y.pow(2).sum(-1).mean(1)
            sig2[sl] = (p_y - es).clamp_min(1e-6).cpu().numpy()  # blind noise estimate
            true_sig2[sl] = (y - z).pow(2).sum(-1).mean(1).cpu().numpy()
            for j in range(draws):
                chg = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))  # same channel noise
                key = ("sample", s, steps, b) if j == 0 else ("draw", s, b, j)
                sg = torch.Generator(device=dev).manual_seed(seed_of(*key))
                xj = model.reconstruct(batch, snr_t, vae, steps, chg, sg, cfg_scale=cfg_scale).float().clamp(0, 1)
                r_s, r_d, cls = reencode(xj)
                zr = torch.cat([r_s, r_d], dim=1)
                d2 = (y - zr).pow(2).sum(-1)  # (m, k)
                sg2 = torch.from_numpy(sig2[sl]).to(dev).float()
                arr["res_sem"][j, sl] = (d2[:, :k_sem].mean(1) / sg2).cpu().numpy()
                arr["res_det"][j, sl] = (d2[:, k_sem:].mean(1) / sg2).cpu().numpy()
                diff = (zr - z).abs().sum(-1) > 1e-4
                arr["ser_sem"][j, sl] = diff[:, :k_sem].float().mean(1).cpu().numpy()
                arr["ser_det"][j, sl] = diff[:, k_sem:].float().mean(1).cpu().numpy()
                arr["top1"][j, sl], arr["ptop1"][j, sl] = convnext(xj)
                cls_all[j, sl] = cls.half().cpu().numpy()
        print(f"  {s:+g} dB: {sl.stop}/{n}", end="\r", flush=True)
    for k_ in keys:
        res[f"{k_}_{tag}"] = arr[k_]
    res[f"cls_{tag}"], res[f"sig2_{tag}"], res[f"true_sig2_{tag}"] = cls_all, sig2, true_sig2
    res["orig_top1"] = orig_top1
    flip0 = arr["top1"][0] != orig_top1
    print(f"{s:+g} dB: draw-0 flips {flip0.mean():.3f}; residual sem {arr['res_sem'][0].mean():.2f} "
          f"(flips {arr['res_sem'][0][flip0].mean():.2f}, kept {arr['res_sem'][0][~flip0].mean():.2f}), "
          f"det {arr['res_det'][0].mean():.2f}; noise estimate / truth {sig2.mean() / true_sig2.mean():.3f}", flush=True)
    np.savez_compressed(out, **res)  # after every SNR
print("wrote", out)
