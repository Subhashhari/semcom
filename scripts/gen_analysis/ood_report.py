"""E-A5 report: out-of-distribution sets (ood.py), per-image metrics, paired A minus B. CPU only.

    python scripts/gen_analysis/ood_report.py OOD_DIR OUT.md KEY_A KEY_B [--snrs -5,0,5] [--boot 2000] [--subset POS.npz]

OOD_DIR = results/gen/analysis/ood-<set> with metrics/ (semantic_metrics.py) and extra/
(extra_metrics.py features). Per SNR and metric: means for A and B and the paired difference,
oriented so that positive = A better, with 95% bootstrap intervals on all images and on the even /
odd halves; "clear" = all three exclude 0. Set-level metrics (FID/KID/CMMD) are left out: these sets
have 41-100 images. --subset: only the images at positions POS.npz["pos"] (e.g. those a model
never trained on).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# metric: (folder, key, +1 if higher is better)
METRICS = {
    "PSNR": ("extra", "psnr", 1), "MS-SSIM": ("extra", "ms_ssim", 1),
    "LPIPS-Alex": ("extra", "lpips_alex", -1), "LPIPS-VGG": ("extra", "lpips_vgg", -1),
    "DISTS": ("metrics", "dists", -1), "DreamSim": ("metrics", "dreamsim", -1),
    "CLIP similarity": ("metrics", "clip_sim", 1), "Caption similarity": ("metrics", "caption_sim", 1),
    "CLIP-IQA": ("metrics", "clipiqa", 1), "BRISQUE": ("metrics", "brisque", -1),
}


def ci(v, rng, boot):
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(argv):
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    snrs = opt("--snrs", "-5,0,5").split(",")
    boot = int(opt("--boot", "2000"))
    sub = opt("--subset", None)
    d, out, a, b = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    rng = np.random.default_rng(0)
    keep = np.load(sub)["pos"] if sub else slice(None)
    o_top1 = np.load(d / "metrics" / "original.npz")["in1k_top1"][keep]
    md = [f"# {d.name}: {a} minus {b} (positive = {a} better)\n",
          "| SNR | metric | " + a + " | " + b + " | difference [all] (even, odd) | clear |", "|---|---|---|---|---|---|"]
    for s in snrs:
        rows = dict(METRICS)
        for name, (fold, key, sign) in rows.items():
            A, B = np.load(d / fold / f"{a}__{s}.npz")[key][keep], np.load(d / fold / f"{b}__{s}.npz")[key][keep]
            n = len(A)
            dv = sign * (A - B)
            parts = {h: ci(dv[p], rng, boot) for h, p in
                     (("all", np.arange(n)), ("even", np.arange(0, n, 2)), ("odd", np.arange(1, n, 2)))}
            clear = all(v[1] > 0 or v[2] < 0 for v in parts.values()) and len({np.sign(v[0]) for v in parts.values()}) == 1
            al = parts["all"]
            md.append(f"| {s} | {name} | {A.mean():.4f} | {B.mean():.4f} | {al[0]:+.4f} [{al[1]:+.4f}, {al[2]:+.4f}] "
                      f"({parts['even'][0]:+.4f}, {parts['odd'][0]:+.4f}) | {(a if al[0] > 0 else b) if clear else 'tie'} |")
        ag = {k: (np.load(d / "metrics" / f"{k}__{s}.npz")["in1k_top1"][keep] == o_top1) for k in (a, b)}
        dv = ag[a].astype(float) - ag[b].astype(float)
        al = ci(dv, rng, boot)
        md.append(f"| {s} | ConvNeXt agreement | {ag[a].mean():.3f} | {ag[b].mean():.3f} | {al[0]:+.3f} [{al[1]:+.3f}, {al[2]:+.3f}] | "
                  f"{(a if al[0] > 0 else b) if (al[1] > 0 or al[2] < 0) else 'tie'} (all images only) |")
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
