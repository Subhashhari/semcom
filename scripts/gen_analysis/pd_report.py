"""C3: the perception-distortion curve one received signal gives the receiver (posterior.py --pd),
against the CNN, paired image by image. CPU only.

    python scripts/gen_analysis/pd_report.py POSTERIOR.npz CNN_RUN OUT_DIR [--tag-suffix ""] [--boot 2000]

For each SNR and blend a (0 = one draw, 1 = the K-draw mean): PSNR and LPIPS-Alex of the blend minus
the CNN's (the CNN's eval_images-spread.npz: same 1,000 class-spread images and channel noise, both
scored on the 5060), with 95% bootstrap intervals on all images and on the even / odd halves; and the
blend's FID beside the CNN's (set level, no interval). Writes OUT_DIR/pd_report.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def ci(v, rng, boot):
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main(argv):
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    suffix = opt("--tag-suffix", "")
    boot = int(opt("--boot", "2000"))
    d = np.load(argv[0])
    cnn_dir, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    c = np.load(cnn_dir / "eval_images-spread.npz")
    cfid = json.loads((cnn_dir / "eval-spread.json").read_text())["results"]
    rng = np.random.default_rng(0)
    rep = {}
    md = ["# Perception-distortion from one received signal vs the CNN (C3)\n",
          "Blend a: (1 - a) x one draw + a x the 8-draw mean. Differences = ours minus CNN, paired over the "
          "1,000 spread images (95% bootstrap: all / even / odd); PSNR higher is better, LPIPS lower is better. "
          "Clear = all three intervals exclude 0.\n",
          "| SNR | a | PSNR ours / CNN | PSNR diff [all] (even, odd) | LPIPS ours / CNN | LPIPS diff [all] (even, odd) | FID ours / CNN |",
          "|---|---|---|---|---|---|---|"]
    n = None
    for key in sorted(k for k in d.files if k.startswith("pd_psnr_")):
        tag = key[len("pd_psnr_"):]
        if suffix and not tag.endswith(suffix):
            continue
        snr = tag.split("_")[1]
        pp, pl, pf = d[f"pd_psnr_{tag}"], d[f"pd_lpips_{tag}"], d[f"pd_fid_{tag}"]
        cp, cl = c[f"psnr_{snr}"], c[f"lpips_{snr}"]
        n = len(cp)
        halves = {"all": np.arange(n), "even": np.arange(0, n, 2), "odd": np.arange(1, n, 2)}
        rep[tag] = []
        for i, a in enumerate(ALPHAS):
            dp, dl = pp[i] - cp, pl[i] - cl
            r = {"a": a, "psnr": float(pp[i].mean()), "lpips": float(pl[i].mean()), "fid": float(pf[i]),
                 "psnr_diff": {h: ci(dp[p], rng, boot) for h, p in halves.items()},
                 "lpips_diff": {h: ci(dl[p], rng, boot) for h, p in halves.items()}}
            rep[tag].append(r)

            def cell(x):
                clear = all(x[h][1] > 0 or x[h][2] < 0 for h in halves) and len({np.sign(x[h][0]) for h in halves}) == 1
                return (f"{x['all'][0]:+.3f} [{x['all'][1]:+.3f}, {x['all'][2]:+.3f}] "
                        f"({x['even'][0]:+.3f}, {x['odd'][0]:+.3f}){' clear' if clear else ''}")
            md.append(f"| {float(snr):+g} | {a:g} | {pp[i].mean():.2f} / {cp.mean():.2f} | {cell(r['psnr_diff'])} | "
                      f"{pl[i].mean():.3f} / {cl.mean():.3f} | {cell(r['lpips_diff'])} | {pf[i]:.1f} / {cfid[snr]['fid']:.1f} |")
    (out / "pd_report.json").write_text(json.dumps(rep, indent=1))
    (out / "pd_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
