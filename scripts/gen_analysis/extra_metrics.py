"""The rest of the pre-registered metric list (month plan 6.2) on full dumps (dump.py --keep 1):
LPIPS-VGG, MS-SSIM, KID and CMMD, which semantic_metrics.py does not compute. Runs on CPU or GPU.

    python scripts/gen_analysis/extra_metrics.py features OUT_DIR ORIGINAL.npz KEY=RECON.npz ... [--batch 20]
    python scripts/gen_analysis/extra_metrics.py report OUT_DIR KEY_A KEY_B [--snrs -5,0,5] [--boot 1000]

features: per image, against the original: LPIPS-VGG, LPIPS-Alex (a cross-check of the evaluation's
          LPIPS), MS-SSIM (torchmetrics, data range 1), PSNR (a cross-check); per image, for the
          set-level metrics: the Inception-v3 pool features of FID (torchmetrics' 2048-d extractor,
          the one semcom.gen.metrics uses) and the CLIP ViT-L/14-336 image embedding of CMMD
          (Jayasumana et al. 2024). The originals' features too. OUT_DIR/<KEY>.npz per set; a set
          already done is skipped. KEY for a reconstruction set: <system>__<snr>, e.g. dit__0.
report:   per SNR, A minus B, paired over the same images, with 95% bootstrap intervals on all
          images and on the even / odd halves (as semantic_report.py):
          - per-image metrics: mean differences;
          - KID (polynomial kernel, unbiased MMD^2, x1000) and CMMD (Gaussian kernel, sigma 10, on
            unit CLIP embeddings, unbiased MMD^2, x1000), each set against the originals. The
            bootstrap resamples image indices once per draw for the originals and both systems
            (paired); pairs of copies of the same image are left out of the within-set sums, so
            the statistic stays a U-statistic on distinct images;
          - FID from the same features (point estimate; a check against eval-spread*.json).
          Writes OUT_DIR/report_<A>_vs_<B>.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CLIP_ID = "openai/clip-vit-large-patch14-336"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CMMD_SIGMA, SCALE = 10.0, 1000.0
PER_IMAGE = {"lpips_vgg": -1, "lpips_alex": -1, "ms_ssim": 1, "psnr": 1}  # +1: higher is better


# ---------------------------------------------------------------- kernels and MMD (numpy, testable)

def poly_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """KID's kernel: (x.y / d + 1)^3."""
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def rbf_kernel(x: np.ndarray, y: np.ndarray, sigma: float = CMMD_SIGMA) -> np.ndarray:
    """CMMD's kernel: exp(-|x - y|^2 / (2 sigma^2))."""
    d2 = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
    return np.exp(-np.maximum(d2, 0) / (2 * sigma ** 2))


def mmd_u(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray, idx: np.ndarray | None = None) -> float:
    """Unbiased MMD^2 from precomputed kernel matrices of two sets indexed by the same images.

    idx: a bootstrap resample of image indices (with repeats), applied to both sets; within-set
    pairs of two copies of the same image are excluded (as the diagonal is without resampling).
    The cross term keeps every pair (x_i, y_j), as in the unbiased estimator."""
    n = kxx.shape[0]
    if idx is None:
        idx = np.arange(n)
    a, b, c = kxx[np.ix_(idx, idx)], kyy[np.ix_(idx, idx)], kxy[np.ix_(idx, idx)]
    same = idx[:, None] == idx[None, :]
    m = (~same).sum()
    return float(a[~same].sum() / m + b[~same].sum() / m - 2 * c.mean())


def fid(f1: np.ndarray, f2: np.ndarray) -> float:
    from scipy import linalg

    m1, m2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


# ---------------------------------------------------------------- features

def features(out: Path, original: Path, sets: dict[str, Path], batch: int) -> None:
    import torch
    import torch.nn.functional as F

    import lpips
    from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as msssim
    from torchmetrics.image.fid import NoTrainInceptionV3
    from transformers import CLIPModel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out.mkdir(parents=True, exist_ok=True)
    orig = np.load(original)["image"]  # (N, 3, H, W) uint8
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    alex = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    incep = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(dev).eval()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(dev).eval()
    mean = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def set_feats(img8: np.ndarray) -> dict[str, np.ndarray]:
        inc, emb = [], []
        for a in range(0, len(img8), batch):
            u8 = torch.from_numpy(np.ascontiguousarray(img8[a:a + batch])).to(dev)
            inc.append(incep(u8).double().cpu())
            x = F.interpolate(u8.float() / 255, size=336, mode="bicubic", align_corners=False).clamp(0, 1)
            e = clip.get_image_features(pixel_values=(x - mean) / std)
            if not torch.is_tensor(e):  # transformers 5: the projected embedding is pooler_output
                e = e.pooler_output
            emb.append(F.normalize(e.float(), dim=-1).cpu())
            print(f"  features {a + len(u8)}/{len(img8)}", end="\r", flush=True)
        return {"inception": torch.cat(inc).numpy(), "clip": torch.cat(emb).numpy()}

    f0 = out / "original.npz"
    if not f0.exists():
        print("originals", flush=True)
        np.savez(f0, **set_feats(orig))
    for key, path in sets.items():
        f = out / f"{key}.npz"
        if f.exists():
            continue
        rec = np.load(path)["recon"]
        assert rec.shape == orig.shape, (key, rec.shape, orig.shape)
        print(key, flush=True)
        res = {k: [] for k in PER_IMAGE}
        with torch.no_grad():
            for a in range(0, len(rec), batch):
                x = torch.from_numpy(np.ascontiguousarray(orig[a:a + batch])).to(dev).float() / 255
                y = torch.from_numpy(np.ascontiguousarray(rec[a:a + batch])).to(dev).float() / 255
                res["lpips_vgg"].append(vgg(y * 2 - 1, x * 2 - 1).flatten().cpu())
                res["lpips_alex"].append(alex(y * 2 - 1, x * 2 - 1).flatten().cpu())
                res["ms_ssim"].append(msssim(y, x, data_range=1.0, reduction="none").flatten().cpu())
                mse = (y - x).pow(2).flatten(1).mean(1)
                res["psnr"].append((10 * torch.log10(1 / mse.clamp_min(1e-10))).cpu())
        per = {k: torch.cat(v).numpy() for k, v in res.items()}
        np.savez(f, **per, **set_feats(rec))
        print(key, {k: round(float(v.mean()), 4) for k, v in per.items()}, flush=True)


# ---------------------------------------------------------------- report

def ci(v: np.ndarray, rng: np.random.Generator, boot: int) -> tuple[float, float, float]:
    idx = rng.integers(0, len(v), (boot, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def set_ci(stat, n: int, rng: np.random.Generator, boot: int, positions: np.ndarray) -> tuple:
    """Point estimate and 95% interval of stat(idx) over bootstrap resamples of `positions`."""
    est = stat(positions)
    draws = [stat(positions[rng.integers(0, len(positions), len(positions))]) for _ in range(boot)]
    return est, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def report(out: Path, a: str, b: str, snrs: list[str], boot: int) -> None:
    rng = np.random.default_rng(0)
    o = np.load(out / "original.npz")
    rows, md = {}, [f"# {a} minus {b}: LPIPS-VGG, MS-SSIM, KID, CMMD\n",
                    "Paired over the same images; 95% bootstrap intervals on all images, even and odd halves. "
                    "Sign: positive = A better (lower-is-better metrics are negated). Clear = every interval excludes 0.\n",
                    "| SNR | metric | A | B | A better by (all) | even half | odd half | clear |", "|---|---|---|---|---|---|---|---|"]
    kxx_poly = poly_kernel(o["inception"], o["inception"])
    kxx_rbf = rbf_kernel(o["clip"], o["clip"])
    for s in snrs:
        A, B = np.load(out / f"{a}__{s}.npz"), np.load(out / f"{b}__{s}.npz")
        n = len(A["psnr"])
        halves = {"all": np.arange(n), "even": np.arange(0, n, 2), "odd": np.arange(1, n, 2)}
        r = {}
        for k, sign in PER_IMAGE.items():
            d = sign * (A[k] - B[k])
            r[k] = {"A": float(A[k].mean()), "B": float(B[k].mean()),
                    **{h: ci(d[p], rng, boot) for h, p in halves.items()}}
        for name, kxx, feat, kern in (("kid", kxx_poly, "inception", poly_kernel), ("cmmd", kxx_rbf, "clip", rbf_kernel)):
            ka = (kern(A[feat], A[feat]), kern(o[feat], A[feat]))
            kb = (kern(B[feat], B[feat]), kern(o[feat], B[feat]))

            def diff(idx, ka=ka, kb=kb, kxx=kxx):  # B's distance minus A's: positive = A better
                return SCALE * (mmd_u(kxx, kb[0], kb[1], idx) - mmd_u(kxx, ka[0], ka[1], idx))

            r[name] = {"A": SCALE * mmd_u(kxx, ka[0], ka[1]), "B": SCALE * mmd_u(kxx, kb[0], kb[1]),
                       **{h: set_ci(diff, n, rng, boot, p) for h, p in halves.items()}}
        r["fid"] = {"A": fid(o["inception"], A["inception"]), "B": fid(o["inception"], B["inception"])}
        rows[s] = r
        for k, v in r.items():
            if k == "fid":
                md.append(f"| {s} | FID (check) | {v['A']:.2f} | {v['B']:.2f} | | | | |")
                continue
            clear = all(v[h][1] > 0 or v[h][2] < 0 for h in halves) and len({np.sign(v[h][0]) for h in halves}) == 1
            cell = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"  # noqa: E731
            md.append(f"| {s} | {k} | {v['A']:.4f} | {v['B']:.4f} | {cell(v['all'])} | {cell(v['even'])} | "
                      f"{cell(v['odd'])} | {('A' if v['all'][0] > 0 else 'B') if clear else 'tie'} |")
    (out / f"report_{a}_vs_{b}.json").write_text(json.dumps(rows, indent=1))
    (out / f"report_{a}_vs_{b}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main(argv: list[str]) -> None:
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    cmd = argv.pop(0)
    if cmd == "features":
        batch = int(opt("--batch", "20"))
        out, original = Path(argv[0]), Path(argv[1])
        features(out, original, {k: Path(v) for k, v in (x.split("=", 1) for x in argv[2:])}, batch)
    elif cmd == "report":
        snrs = opt("--snrs", "-5,0,5").split(",")
        boot = int(opt("--boot", "1000"))
        report(Path(argv[0]), argv[1], argv[2], snrs, boot)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
