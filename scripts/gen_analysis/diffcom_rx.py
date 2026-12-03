"""External generative baseline (2 Dec): DiffCom's receiver on the CNN's channel. GPU job (T4).

DiffCom (Wang et al., arXiv 2406.07390, IEEE JSAC 2025) turns a deep-JSCC link into a generative
receiver without training: posterior sampling with an unconditional ImageNet diffusion prior,
guided by the received symbols through the JSCC encoder and decoder. Its HiFi variant starts from
the JSCC decoder's output, noised to a level set by the channel SNR. Its own JSCC (ADJSCC; network
code not released) sends 4,096 analog symbols at 256 px, our budget; here the JSCC is our converged
blind 16-QAM CNN, so DiffCom sees exactly the received symbols the CNN baseline decodes. The
receiver is told the true SNR (DiffCom needs it for its start step): an upper reference.

Per image, from the received y (the CNN baseline's channel noise: semcom.gen.evaluate's seeds per
batch) and the CNN's output x_mse:
    x_T = sqrt(abar_T) (2 x_mse - 1) + sqrt(1 - abar_T) n,   T from the SNR (DiffCom's rule, CBR 1/48)
    for t = T-1 .. 0: one ancestral step of the prior from x_t, then
        x_{t-1} -= lr * grad_{x_t} [ zeta ||y - E(x0_hat)|| + gamma ||x_mse - D(E(x0_hat))|| ]
with E = the CNN transmitter (16-QAM snap, straight-through gradient), D = its decoder and
HiFi-DiffCom's settings (zeta = gamma = 0.25, lr 1, 1,000-step linear schedule, unit skip), as in
DiffCom's code (github.com/wsxtyrdd/diffcom, a8cc4d6; reimplemented here, not copied). The prior's
UNet and Gaussian diffusion come from OpenAI's guided-diffusion (MIT licence), cloned at run time at a
pinned commit; the prior is OpenAI's 256x256 unconditional ImageNet model.

    python scripts/gen_analysis/diffcom_rx.py CNN_RUN OUT_DIR SET [--n 100] [--snrs -5,0,5]
        [--guided ext/guided-diffusion] [--prior ext/256x256_diffusion_uncond.pt] [--fp32]

SET: spread (Imagenette's class-spread test images, every 1000/n-th of the 1,000), or clic / div2k
(scripts/gen_analysis/ood.py's sets, first n), or imagenetval100 (DiffPIR's ImageNet-val 100, as PNGs in
data/ood/imagenetval100; plan 5.4, T1). Caveat for spread: Imagenette's test images are
ImageNet training images, which the prior was trained on. OUT_DIR gets dump.py-format files:
_original.npz (image, index), diffcom__<snr>.npz and cnn__<snr>.npz (recon), saved after every image.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))

GUIDED_URL, GUIDED_COMMIT = "https://github.com/openai/guided-diffusion.git", "22e0df8183507e13a7813f8d38d51b072ca1e67c"
PRIOR_URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt"
ZETA, GAMMA, LR = 0.25, 0.25, 1.0


def opt(argv, name, default):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def t_start(snr_db: float, alphas_cumprod: np.ndarray) -> int:
    """DiffCom's adaptive start (HiFi-DiffCom, CBR 1/48): the step whose log10 SNR matches
    5 log10((1 + snr)^(1/48))."""
    snr = 10 ** (snr_db / 10)
    dsnr = np.log10((1 + snr) ** (1 / 48)) * 5
    log_snrs = np.log10(alphas_cumprod / (1 - alphas_cumprod))
    return int(1000 - np.searchsorted(log_snrs[::-1], dsnr))


def main(argv: list[str]) -> None:
    n = int(opt(argv, "--n", "100"))
    snrs = [float(v) for v in opt(argv, "--snrs", "-5,0,5").split(",")]
    # On Kaggle, outside /kaggle/working: everything there is saved as the job's output (2 GB prior)
    ext = Path("/tmp/semcom_ext") if Path("/kaggle").exists() else R / "ext"
    dc_dir = Path(opt(argv, "--guided", str(ext / "guided-diffusion")))
    prior = Path(opt(argv, "--prior", str(ext / "256x256_diffusion_uncond.pt")))
    fp32 = "--fp32" in argv
    dry = "--dry-run" in argv
    argv = [a for a in argv if a not in ("--fp32", "--dry-run")]
    if "--wandb-mode" in argv:
        i = argv.index("--wandb-mode")
        del argv[i:i + 2]
    run, out, which = R / argv[0], R / argv[1], argv[2]
    if which not in ("spread", "clic", "div2k", "kodak", "imagenetval100"):
        raise SystemExit(f"unknown set {which}")
    if dry:
        if not (run / "config.yaml").exists():
            raise SystemExit(f"{run}: no config.yaml")
        print(f"diffcom_rx: {run.name} on {which}, n={n}, SNRs {snrs} -> {out}")
        return

    import torch

    from semcom.gen.data import _split_paths, load_image
    from semcom.gen.evaluate import load_run, seed_of
    from semcom.gen.model import channel

    if not (dc_dir / "guided_diffusion").exists():
        dc_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", GUIDED_URL, str(dc_dir)], check=True)
        subprocess.run(["git", "-C", str(dc_dir), "checkout", "-q", GUIDED_COMMIT], check=True)
    if not prior.exists():
        prior.parent.mkdir(parents=True, exist_ok=True)
        print("downloading the ImageNet prior", flush=True)
        urllib.request.urlretrieve(PRIOR_URL, prior)
    sys.path.insert(0, str(dc_dir))
    import guided_diffusion.unet as gd_unet
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    # guided-diffusion's own activation checkpointing asks for the (frozen) weights' gradients; DPS
    # needs only the gradient in x. PyTorch's non-reentrant checkpointing replaces it (3 Dec: without
    # any checkpointing the 256 px UNet's activations filled the 5060's 8 GB and spilled to system
    # memory, 74-1,070 s per image). The model runs in its own fp16 mode, no autocast, so the
    # recomputation sees the same dtypes as the forward pass.
    import torch.utils.checkpoint as tuc

    gd_unet.checkpoint = lambda func, inputs, params, flag: (
        tuc.checkpoint(func, *inputs, use_reentrant=False) if flag and torch.is_grad_enabled() else func(*inputs))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(run, dev)
    if cfg.model != "cnn":
        raise SystemExit("diffcom_rx needs a CNN run (the JSCC whose channel DiffCom decodes)")
    jscc = model.jscc

    # the images, in the evaluation's order and batches (eb), so the channel noise matches
    if which == "spread":
        paths = _split_paths(cfg)["test"]
        idx_all = np.linspace(0, len(paths) - 1, 1000).round().astype(int)  # = evaluate --subset spread
        x_all = np.stack([load_image(paths[i], cfg.image_size) for i in idx_all])
        pos = np.linspace(0, 999, n).round().astype(int)  # which of the 1,000 are decoded here
    else:
        if not any((R / "data/ood" / which).glob("*.png")):  # a fresh session: fetch the sets (ood.py)
            sys.path.insert(0, str(R / "scripts" / "gen_analysis"))
            import ood

            ood.fetch(R / "data/ood")
        files = sorted(f for f in (R / "data/ood" / which).glob("*.png") if not f.name.startswith("._"))
        x_all = np.stack([load_image(f, 256) for f in files])
        idx_all = np.arange(len(files))
        pos = np.arange(min(n, len(files)))
    eb = cfg.eval_batch
    xt = torch.from_numpy(x_all).float() / 255
    with torch.no_grad():  # the energy actually sent on this set, as the evaluation
        z = torch.cat([jscc.transmit(xt[a:a + eb].to(dev), torch.zeros(len(xt[a:a + eb]), device=dev)).float().cpu()
                       for a in range(0, len(xt), eb)])
        model.es_ref.fill_(z.pow(2).sum(-1).mean().item())

    defaults = model_and_diffusion_defaults()
    defaults.update(image_size=256, num_channels=256, num_res_blocks=2, attention_resolutions="32,16,8",
                    num_head_channels=64, resblock_updown=True, use_scale_shift_norm=True, learn_sigma=True,
                    class_cond=False, diffusion_steps=1000, noise_schedule="linear", use_checkpoint=True,
                    use_fp16=(dev.type == "cuda" and not fp32))
    unet, diffusion = create_model_and_diffusion(**defaults)
    unet.load_state_dict(torch.load(prior, map_location="cpu"))
    if defaults["use_fp16"]:  # the model's own fp16 path (as OpenAI's samplers); autocast breaks its
        unet.convert_to_fp16()  # attention blocks, which recompute themselves in the backward pass
    unet.to(dev).eval().requires_grad_(False)
    abar = np.asarray(diffusion.alphas_cumprod)

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "_original.npz", image=x_all[pos], index=idx_all[pos], label=np.zeros(len(pos), np.int64))
    for s in snrs:
        f_dc, f_cnn = out / f"diffcom__{s:g}.npz", out / f"cnn__{s:g}.npz"
        done = np.load(f_dc)["recon"] if f_dc.exists() else np.zeros((0, 3, 256, 256), np.uint8)
        cnn_done = np.load(f_cnn)["recon"] if f_cnn.exists() else np.zeros((0, 3, 256, 256), np.uint8)
        T = t_start(s, abar)
        print(f"{s:+g} dB: start step {T}, {len(done)}/{len(pos)} already done", flush=True)
        recs, cnns = list(done), list(cnn_done)
        for j, p in enumerate(pos):
            if j < len(done):
                continue
            t0 = time.time()
            b, r = int(p) // eb, int(p) % eb
            xb = xt[b * eb:(b + 1) * eb].to(dev)
            snr_b = torch.full((len(xb),), s, device=dev)
            with torch.no_grad():  # the batch's channel noise, as CNNBaseline.reconstruct draws it
                zb = jscc.transmit(xb, snr_b)
                chg = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))
                yb = channel(zb, snr_b, cfg.channel, model.signal_energy(zb), chg, None)
                y, z0 = yb[r:r + 1], zb[r:r + 1]
                x_mse = jscc.decode(y, snr_b[:1], z0).float().clamp(0, 1)
            snr1 = snr_b[:1]

            def loss_of(x0_hat):
                x01 = (x0_hat / 2 + 0.5)
                s_ = jscc.transmit(x01, snr1)
                x_conf = jscc.decode(s_, snr1, s_).float()
                return ZETA * torch.linalg.norm(y - s_) + GAMMA * torch.linalg.norm(x_mse - x_conf)

            torch.manual_seed(seed_of("diffcom", s, int(p)))
            x = (np.sqrt(abar[T]) * (2 * x_mse - 1) + np.sqrt(1 - abar[T]) * torch.randn_like(x_mse)).float()
            for t in range(T - 1, -1, -1):
                x = x.detach().requires_grad_(True)
                o = diffusion.p_sample(unet, x, torch.tensor([t], device=dev), clip_denoised=True)
                x0_hat = o["pred_xstart"].float()
                if t == 0:
                    x = x0_hat.detach()
                    break
                g = torch.autograd.grad(loss_of(x0_hat), x)[0]
                x = (o["sample"].float() - LR * g).detach()
            recs.append(((x / 2 + 0.5).clamp(0, 1) * 255).round().byte().cpu().numpy()[0])
            cnns.append((x_mse * 255).round().byte().cpu().numpy()[0])
            np.savez_compressed(f_dc, recon=np.stack(recs), index=idx_all[pos[:len(recs)]])
            np.savez_compressed(f_cnn, recon=np.stack(cnns), index=idx_all[pos[:len(cnns)]])
            o8 = x_all[p].astype(np.float64) / 255
            psnr = lambda a: 10 * np.log10(1 / ((a.astype(np.float64) / 255 - o8) ** 2).mean())  # noqa: E731
            print(f"  {s:+g} dB image {j + 1}/{len(pos)}: DiffCom {psnr(recs[-1]):.2f} dB, CNN {psnr(cnns[-1]):.2f} dB "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
