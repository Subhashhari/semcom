"""E-A4 (C5): what each transmitted stream carries. GPU job (box). Inference only.

For the DiT receiver, a fraction F of the received symbols of ONE stream (the semantic stream from
DINOv2 features, 1,024 symbols, or the detail stream from pixels, 3,072 symbols) is erased at the
receiver, by two rules so the result does not hinge on how an erasure looks to the network:
  zero   the erased symbols are set to 0 (what a receiver fills in for a lost symbol)
  noise  they are replaced by fresh Gaussian noise of the received symbols' power (a symbol the
         receiver cannot tell apart from a received one)
The erased positions are a fixed random subset per image. For comparison, the CNN gets the same
erasures on a random F of all its 4,096 symbols. Per image: PSNR, LPIPS-Alex, DINOv2 cosine to the
original, ConvNeXt-L agreement with the original's class. Pixel/perceptual scores falling with
detail erasure and meaning scores with semantic erasure is the division of labour C5 claims.

    python scripts/gen_analysis/erasure.py OUT.npz DIT_RUN[@G] CNN_RUN [--n 500] [--snrs 0] [--fracs 0,0.25,0.5,0.75,1]

Same images (every 2nd of the 1,000 spread images for n = 500), channel seeds and draw-0 sampling
seeds as the evaluation, so F = 0 is the scored reconstruction. Saves OUT.npz after every setting:
<system>_<stream>_<rule>_<F>_<snr>_<metric> arrays of length n.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))


def main(argv):
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    n = int(opt("--n", "500"))
    snrs = [float(v) for v in opt("--snrs", "0").split(",")]
    fracs = [float(v) for v in opt("--fracs", "0,0.25,0.5,0.75,1").split(",")]
    if "--wandb-mode" in argv:
        i = argv.index("--wandb-mode")
        del argv[i:i + 2]
    out = R / argv[0]
    dit_spec, cnn_run = argv[1], argv[2]

    import lpips
    import torch
    import torch.nn.functional as F
    import torchvision

    from semcom.gen.evaluate import load_run, seed_of
    from semcom.gen.frozen import load_frozen
    from semcom.gen.model import channel, from_symbols, to_symbols

    dev = torch.device("cuda")
    run, _, g = dit_spec.partition("@")
    guidance = float(g) if g else 1.0
    dit, cfg = load_run(R / run, dev)
    cnn, ccfg = load_run(R / cnn_run, dev)
    vae, dino = load_frozen(cfg, dev)
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    cnx = torchvision.models.convnext_large(weights="IMAGENET1K_V1").to(dev).eval()
    cm = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    cs = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    imgs = np.load(cfg.cache_dir / "test_images.npy", mmap_mode="r")
    dino_all = np.load(cfg.cache_dir / "test_dino.npy", mmap_mode="r")
    lat_all = np.load(cfg.cache_dir / "test_latents.npy", mmap_mode="r")
    idx_all = np.linspace(0, imgs.shape[0] - 1, 1000).round().astype(int)
    pos = np.linspace(0, 999, n).round().astype(int)
    eb = cfg.eval_batch
    k_sem = cfg.c_sem * cfg.grid * cfg.grid // 2

    def batch_of(b):
        ii = idx_all[b * eb:(b + 1) * eb]
        return {"image": torch.from_numpy(np.asarray(imgs[ii])).float().div(255).to(dev),
                "dino": torch.from_numpy(np.asarray(dino_all[ii])).float().to(dev),
                "latent": torch.from_numpy(np.asarray(lat_all[ii])).float().to(dev)}

    with torch.no_grad():  # the energy actually sent on the 1,000 images, as the evaluation
        for m in (dit, cnn):
            z = torch.cat([m.channel_input(batch_of(b)).float().cpu() for b in range(1000 // eb)])
            m.es_ref.fill_(z.pow(2).sum(-1).mean().item())

    @torch.no_grad()
    def score(x, xh):
        o = {"psnr": (10 * torch.log10(1 / (xh - x).pow(2).flatten(1).mean(1).clamp_min(1e-10))),
             "lpips": lp(xh * 2 - 1, x * 2 - 1).flatten()}
        _, c0 = dino(x, cfg.grid)
        _, c1 = dino(xh, cfg.grid)
        o["dino"] = F.cosine_similarity(c0.float(), c1.float(), dim=1)
        with torch.autocast("cuda", dtype=torch.float16):
            p0 = cnx((F.interpolate(x, size=224, mode="bicubic", antialias=True).clamp(0, 1) - cm) / cs).argmax(1)
            p1 = cnx((F.interpolate(xh, size=224, mode="bicubic", antialias=True).clamp(0, 1) - cm) / cs).argmax(1)
        o["agree"] = (p0 == p1).float()
        return {k: v.float().cpu().numpy() for k, v in o.items()}

    def erase(y, frac, rule, gen):
        """y (B, k, 2): erase a fixed random fraction of the symbols (per image) by `rule`."""
        if frac == 0:
            return y
        b, k, _ = y.shape
        keys = torch.rand(b, k, generator=gen, device=y.device)
        mask = (keys < frac).unsqueeze(-1)
        if rule == "zero":
            fill = torch.zeros_like(y)
        else:
            pw = y.pow(2).sum(-1).mean(1, keepdim=True).unsqueeze(-1)  # per-image power per symbol
            fill = torch.randn(y.shape, generator=gen, device=y.device) * (pw / 2).sqrt()
        return torch.where(mask, fill, y)

    res = {"pos": pos, "index": idx_all[pos], "fracs": np.array(fracs), "snrs": np.array(snrs)}
    if out.exists():  # resume after a restart: settings already saved are skipped
        res.update(dict(np.load(out)))
    sel_by_batch = {}
    for p in pos:
        sel_by_batch.setdefault(int(p) // eb, []).append(int(p) % eb)
    settings = [("dit", st, rule, f) for st in ("sem", "det") for rule in ("zero", "noise") for f in fracs]
    settings += [("cnn", "all", rule, f) for rule in ("zero", "noise") for f in fracs]
    for s in snrs:
        for system, stream, rule, frac in settings:
            if frac == 0 and rule == "noise":
                continue  # identical to zero at F = 0
            tag = f"{system}_{stream}_{rule}_{frac:g}_{s:g}"
            if f"{tag}_agree" in res:
                continue
            acc = {}
            for b, rows in sel_by_batch.items():
                batch = batch_of(b)
                x = batch["image"][rows]
                snr_t = torch.full((len(batch["image"]),), s, device=dev)
                eg = torch.Generator(device=dev).manual_seed(seed_of("erase", s, b))
                with torch.no_grad():
                    chg = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))
                    if system == "dit":
                        y_s, y_d, told = dit.received_rx(batch, snr_t, chg)
                        ys, yd = to_symbols(y_s), to_symbols(y_d)
                        if stream == "sem":
                            ys = erase(ys, frac, rule, eg)
                        else:
                            yd = erase(yd, frac, rule, eg)
                        y_s = from_symbols(ys.contiguous(), cfg.c_sem, cfg.grid)
                        y_d = from_symbols(yd.contiguous(), cfg.c_det, cfg.grid)
                        sg = torch.Generator(device=dev).manual_seed(seed_of("sample", s, 10, b))
                        zl = dit.sample_latent(y_s, y_d, told, 10, sg, 0.0, guidance)
                        xh = vae.decode(zl.float()).float().clamp(0, 1)[rows]
                    else:
                        z = cnn.jscc.transmit(batch["image"], snr_t)
                        y = channel(z, snr_t, ccfg.channel, cnn.signal_energy(z), chg, None)
                        y = erase(y, frac, rule, eg)
                        xh = cnn.jscc.decode(y, snr_t, z).float().clamp(0, 1)[rows]
                for k_, v in score(x, xh).items():
                    acc.setdefault(k_, []).append(v)
            for k_, v in acc.items():
                res[f"{tag}_{k_}"] = np.concatenate(v)
            print(f"{tag}: PSNR {res[f'{tag}_psnr'].mean():.2f} LPIPS {res[f'{tag}_lpips'].mean():.3f} "
                  f"DINOv2 {res[f'{tag}_dino'].mean():.3f} class kept {res[f'{tag}_agree'].mean():.3f}", flush=True)
            np.savez_compressed(out, **res)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
