"""E-A3, part 1 (C4): count each receiver's semantic failures per SNR, and split them into
sharp-wrong and blurry-wrong. CPU only; reads semantic_metrics.py outputs.

    python scripts/gen_analysis/failures.py METRICS_DIR OUT_DIR KEY_A KEY_B [--snrs -5,0,5] [--boot 2000]

METRICS_DIR holds <key>__<snr>.npz, original.npz and detections.json (semantic_metrics.py, or a
merged folder such as results/gen/analysis/p256-bft-cfg15/metrics-vs-cnn). Per image and system:

  flip            ConvNeXt-L top-1 class differs from the original's
  lost            the original's top-1 class is not in the reconstruction's top-5
  confident_flip  a flip whose wrong class gets ConvNeXt probability >= 0.5
  sharp_flip      a flip whose reconstruction's CLIP-IQA is at least the originals' median CLIP-IQA
  blurry_flip     a flip below it (CLIP-IQA: no-reference quality; the originals set the bar)
  obj_added       DETR finds an object class the original's detections lack
  obj_dropped     DETR misses an object class found in the original

Rates per SNR for both systems, and A minus B with paired bootstrap 95% intervals on all images
and on the even / odd halves (as semantic_report.py). Writes OUT_DIR/failures.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CONF = 0.5


def per_image(m: Path, key: str, snr: str, orig: dict, det: dict, iqa_bar: float) -> dict[str, np.ndarray]:
    d = np.load(m / f"{key}__{snr}.npz")
    top1 = d["in1k_top1"]
    flip = top1 != orig["in1k_top1"]
    lost = ~(d["in1k_top5"] == orig["in1k_top1"][:, None]).any(1)
    p_wrong = d["in1k_prob"].astype(np.float32)[np.arange(len(top1)), top1]
    sharp = d["clipiqa"] >= iqa_bar
    o_sets = [{lab for lab, _ in im} for im in det["sets"]["original"]]
    r_sets = [{lab for lab, _ in im} for im in det["sets"][f"{key}__{snr}"]]
    return {
        "flip": flip,
        "lost": lost,
        "confident_flip": flip & (p_wrong >= CONF),
        "sharp_flip": flip & sharp,
        "blurry_flip": flip & ~sharp,
        "obj_added": np.array([bool(r - o) for o, r in zip(o_sets, r_sets)]),
        "obj_dropped": np.array([bool(o - r) for o, r in zip(o_sets, r_sets)]),
    }


def ci(v: np.ndarray, rng: np.random.Generator, boot: int) -> list[float]:
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main(argv: list[str]) -> None:
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    snrs = opt("--snrs", "-5,0,5").split(",")
    boot = int(opt("--boot", "2000"))
    m, out, a, b = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    orig = dict(np.load(m / "original.npz"))
    det = json.loads((m / "detections.json").read_text())
    iqa_bar = float(np.median(orig["clipiqa"]))
    res = {"iqa_bar": iqa_bar, "conf": CONF, "snrs": {}}
    md = [f"# Failure counts: {a} vs {b}\n",
          f"Flip = ConvNeXt-L top-1 differs from the original's. Sharp = CLIP-IQA >= {iqa_bar:.3f} (the originals' "
          f"median). Confident = the wrong class has probability >= {CONF}. Rates in % of 1,000 images; "
          f"difference {a} minus {b} with paired 95% intervals (all / even / odd images); clear = all three exclude 0.\n",
          f"| SNR | failure | {a} % | {b} % | difference (all) | even | odd | clear |", "|---|---|---|---|---|---|---|---|"]
    for s in snrs:
        A, B = per_image(m, a, s, orig, det, iqa_bar), per_image(m, b, s, orig, det, iqa_bar)
        n = len(A["flip"])
        halves = {"all": np.arange(n), "even": np.arange(0, n, 2), "odd": np.arange(1, n, 2)}
        row = {}
        for k in A:
            d = A[k].astype(float) - B[k].astype(float)
            row[k] = {"A": float(A[k].mean()), "B": float(B[k].mean()), **{h: ci(d[p], rng, boot) for h, p in halves.items()}}
            # of the flips, the sharp share (the C4 statement "generative failures are sharp")
        for name, X in ((a, A), (b, B)):
            f = X["flip"].sum()
            row[f"sharp_share_{name}"] = float(X["sharp_flip"].sum() / f) if f else float("nan")
        res["snrs"][s] = row
        for k in A:
            v = row[k]
            clear = all(v[h][1] > 0 or v[h][2] < 0 for h in halves) and len({np.sign(v[h][0]) for h in halves}) == 1
            cell = lambda t: f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"  # noqa: E731
            md.append(f"| {s} | {k} | {100 * v['A']:.1f} | {100 * v['B']:.1f} | {cell(v['all'])} | {cell(v['even'])} | "
                      f"{cell(v['odd'])} | {'yes' if clear else 'no'} |")
        md.append(f"| {s} | share of flips that are sharp | {100 * row[f'sharp_share_{a}']:.0f} | "
                  f"{100 * row[f'sharp_share_{b}']:.0f} | | | | |")
    (out / "failures.json").write_text(json.dumps(res, indent=1))
    (out / "failures.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
