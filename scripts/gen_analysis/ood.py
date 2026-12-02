"""E-A5 (C1): out-of-distribution test sets, CLIC 2020 professional-valid and DIV2K-valid (Kodak
when a copy is in ROOT/kodak: its host refuses scripted downloads, HTTP 401), for the headline receiver and
the CNN. GPU job (box). Reconstructions are written in dump.py's format, so semantic_metrics.py and
extra_metrics.py score them as they score the Imagenette test set.

    python scripts/gen_analysis/ood.py fetch [--root data/ood]
    python scripts/gen_analysis/ood.py dump OUT_DIR SET RUN[@G] [RUN[@G] ...] [--root data/ood] [--snrs -5,0,5]

fetch  downloads CLIC 2020 professional-valid (41 PNGs, up to 2K) and DIV2K-valid (100 PNGs, 2K)
       into ROOT, and tries Kodak (24 PNGs, 768x512).
dump   SET is clic, div2k or kodak. Every image is preprocessed as the training data (semcom.gen.data.
       load_image: short side resized to 256, centre crop), so the test differs from Imagenette in
       content only. For each RUN (and guidance G), each SNR: the reconstructions of all images, the
       same channel noise for every run (seeds as semcom.gen.evaluate, per batch), draw 0 of the
       sampler. OUT_DIR/_original.npz holds the images, OUT_DIR/<run name>[@gG]__<snr>.npz the
       reconstructions (key "recon"), as dump.py --keep 1.
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))

KODAK = "http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
DIV2K = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
CLIC = "https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def unzip_pngs(url: str, d: Path, n: int) -> None:
    if len(list(d.glob("*.png"))) >= n:
        return
    d.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=1800).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.lower().endswith(".png") and not Path(name).name.startswith("._"):  # skip macOS resource forks
                (d / Path(name).name).write_bytes(z.read(name))


def fetch(root: Path) -> None:
    unzip_pngs(CLIC, root / "clic", 41)
    unzip_pngs(DIV2K, root / "div2k", 100)
    k = root / "kodak"
    k.mkdir(parents=True, exist_ok=True)
    try:
        for i in range(1, 25):
            f = k / f"kodim{i:02d}.png"
            if not f.exists():
                f.write_bytes(urllib.request.urlopen(urllib.request.Request(KODAK.format(i), headers=UA), timeout=120).read())
    except OSError as e:  # the Kodak host refuses scripted downloads (HTTP 401, 2 Dec 2026)
        print(f"kodak not downloaded ({e}); place kodim01-24.png in {k} to use it")
    for s in ("clic", "div2k", "kodak"):
        print(f"{s}: {len(list((root / s).glob('*.png')))} images")


def dump(out: Path, root: Path, which: str, specs: list[str], snrs: list[float]) -> None:
    import torch

    from semcom.gen.data import load_image
    from semcom.gen.evaluate import load_run, seed_of
    from semcom.gen.frozen import load_frozen

    files = sorted(f for f in (root / which).glob("*.png") if not f.name.startswith("._"))
    if not files:
        raise SystemExit(f"no images in {root / which}: run fetch first")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs = np.stack([load_image(f, 256) for f in files])
    np.savez_compressed(out / "_original.npz", image=imgs, label=np.zeros(len(imgs), np.int64),
                        files=np.array([f.name for f in files]))
    x_all = torch.from_numpy(imgs).float() / 255
    for spec in specs:
        run, _, g = spec.partition("@")
        guidance = float(g) if g else 1.0
        model, cfg = load_run(R / run, dev)
        vae, dino = load_frozen(cfg, dev)
        name = Path(run).name + (f"@g{guidance:g}" if g else "")
        generative = cfg.model != "cnn"
        eb = cfg.eval_batch
        with torch.no_grad():
            feats = torch.cat([dino(x_all[a:a + 25].to(dev), cfg.grid)[0].float().cpu() for a in range(0, len(imgs), 25)])
            if hasattr(model, "es_ref"):  # the energy actually sent on these images (as evaluate)
                z = torch.cat([model.channel_input({"image": x_all[a:a + eb].to(dev), "dino": feats[a:a + eb].to(dev)}).float().cpu()
                               for a in range(0, len(imgs), eb)])
                model.es_ref.fill_(z.pow(2).sum(-1).mean().item())
        for s in snrs:
            f = out / f"{name}__{s:g}.npz"
            if f.exists():
                continue
            recs = []
            with torch.no_grad():
                for b in range((len(imgs) + eb - 1) // eb):
                    sl = slice(b * eb, min(len(imgs), (b + 1) * eb))
                    batch = {"image": x_all[sl].to(dev), "dino": feats[sl].to(dev)}
                    snr_t = torch.full((sl.stop - sl.start,), s, device=dev)
                    chg = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))
                    sg = torch.Generator(device=dev).manual_seed(seed_of("sample", s, 10 if generative else None, b))
                    recs.append(model.reconstruct(batch, snr_t, vae, 10 if generative else None, chg, sg,
                                                  cfg_scale=guidance).float().clamp(0, 1).cpu())
            rec = (torch.cat(recs) * 255).round().byte().numpy()
            np.savez_compressed(f, recon=rec)
            mse = ((rec.astype(np.float64) - imgs) ** 2).reshape(len(imgs), -1).mean(1) / 255 ** 2
            print(f"OOD {which} {name} {s:+g} dB: PSNR {np.mean(10 * np.log10(1 / mse)):.2f} dB", flush=True)


def main(argv: list[str]) -> None:
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    root = R / opt("--root", "data/ood")
    snrs = [float(v) for v in opt("--snrs", "-5,0,5").split(",")]
    cmd = argv.pop(0)
    if cmd == "fetch":
        fetch(root)
    elif cmd == "dump":
        dump(R / argv[0], root, argv[1], argv[2:], snrs)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
