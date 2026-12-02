"""Report for consistency.py (E-A3 part 2, C4): does the channel-consistency residual flag the
receiver's semantic failures, where draw disagreement did not? CPU only.

    python scripts/gen_analysis/consistency_report.py CONSISTENCY.npz OUT_DIR [METRICS_DIR] [--key dit]
        [--alphas 0.02,0.05] [--boot 1000]

Failure of a reconstruction = its ConvNeXt-L top-1 class differs from the original's (a flip).
With METRICS_DIR (semantic_metrics.py output for the same draw-0 reconstructions, e.g.
results/gen/analysis/p256-bft-cfg15/metrics-vs-cnn with --key dit), also the sharp flips
(CLIP-IQA at least the originals' median), the failures image quality cannot reveal.

Per SNR, for draw 0 (the scored reconstruction):
  AUROC of each score for flips and sharp flips, with bootstrap intervals:
    res_sem, res_det, res_sum    the normalised re-encoding residuals (consistency.py)
    dis_dino                     1 - mean DINOv2 cosine between draw 0 and the other draws
    dis_class                    share of the other draws whose ConvNeXt class differs from draw 0's
  risk-coverage: flip rate among the accepted images when the lowest-scoring c% are accepted
  best-of-N: the flip rate when the receiver keeps, of its N draws, the one with the lowest res_sum
  split-conformal risk control (Angelopoulos et al. 2022): on the even images, the largest threshold
    t with (n / (n + 1)) * mean[score <= t and flip] + 1 / (n + 1) <= alpha; on the odd images the
    realised rate of accepted-and-wrong (guaranteed <= alpha in expectation), the accept rate and the
    flip rate among accepted images. Writes OUT_DIR/consistency_report.json and .md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def auroc(score: np.ndarray, pos: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative), ties counted half."""
    p, n = score[pos], score[~pos]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([p, n]), kind="mergesort")
    ranks = np.empty(len(order))
    vals = np.concatenate([p, n])[order]
    i = 0
    while i < len(vals):  # average ranks over ties
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def auroc_ci(score, pos, rng, boot):
    est = auroc(score, pos)
    b = [auroc(score[i], pos[i]) for i in (rng.integers(0, len(score), len(score)) for _ in range(boot))]
    return [est, float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]


def crc_threshold(score: np.ndarray, wrong: np.ndarray, alpha: float) -> float:
    """Largest t with (n/(n+1)) mean[score <= t and wrong] + 1/(n+1) <= alpha (-inf if none)."""
    n = len(score)
    best = -np.inf
    for t in np.sort(np.unique(score)):
        risk = ((score <= t) & wrong).mean()
        if n / (n + 1) * risk + 1 / (n + 1) <= alpha:
            best = t
        else:
            break  # the loss only grows with t
    return float(best)


def main(argv: list[str]) -> None:
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    key = opt("--key", "dit")
    sel = opt("--score", "res_sum")  # the score the risk-coverage and the accept rule use
    alphas = [float(a) for a in opt("--alphas", "0.02,0.05").split(",")]
    boot = int(opt("--boot", "1000"))
    d = np.load(argv[0])
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    mdir = Path(argv[2]) if len(argv) > 2 else None
    rng = np.random.default_rng(0)
    orig = d["orig_top1"]
    snrs = sorted({k.split("_")[-1] for k in d.files if k.startswith("res_sem_")}, key=float)
    iqa_bar = None
    if mdir:
        iqa_bar = float(np.median(np.load(mdir / "original.npz")["clipiqa"]))
    rep, md = {}, ["# Channel-consistency check (E-A3 part 2)\n",
                   "Failure = ConvNeXt-L top-1 differs from the original's; sharp = CLIP-IQA at least the originals' median. "
                   "AUROC 0.5 = no information, 1 = perfect flagging; 95% bootstrap intervals.\n"]
    for s in snrs:
        top1 = d[f"top1_{s}"]
        flips = top1 != orig[None, :]
        f0 = flips[0]
        res_sem, res_det = d[f"res_sem_{s}"], d[f"res_det_{s}"]
        res_sum = (res_sem + 3 * res_det) / 4  # per-symbol residual over all 4,096 (1,024 semantic, 3,072 detail)
        cls = d[f"cls_{s}"].astype(np.float32)
        cos = (cls[0][None] * cls[1:]).sum(-1)  # (N-1, n)
        scores = {"res_sem": res_sem[0], "res_det": res_det[0], "res_sum": res_sum[0],
                  "dis_dino": 1 - cos.mean(0), "dis_class": (top1[1:] != top1[0][None]).mean(0)}
        targets = {"flip": f0}
        if mdir:
            m = np.load(mdir / f"{key}__{s}.npz")
            agree = float((m["in1k_top1"] == top1[0]).mean())  # same images: should be near 1
            targets["sharp_flip"] = f0 & (m["clipiqa"] >= iqa_bar)
        else:
            agree = float("nan")
        r = {"flip_rate": float(f0.mean()), "draw0_matches_metrics": agree,
             "auroc": {t: {k: auroc_ci(v, pos, rng, boot) for k, v in scores.items()} for t, pos in targets.items()}}
        # risk-coverage for the chosen score
        order = np.argsort(scores[sel])
        r["risk_coverage"] = {f"{c:g}": float(f0[order[: max(1, int(c * len(f0)))]].mean())
                              for c in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0)}
        best = res_sum.argmin(0)
        sim = np.einsum("jnd,knd->jkn", cls, cls)  # (N, N, n) DINOv2 cosines between the draws
        medoid = ((sim.sum(1) - 1) / (sim.shape[0] - 1)).argmax(0)  # the draw closest to the others
        cols = np.arange(flips.shape[1])
        r["best_of_n"] = {"draw0_flip": float(f0.mean()),
                          "lowest_residual_flip": float(flips[best, cols].mean()),
                          "most_central_flip": float(flips[medoid, cols].mean()),
                          "any_draw_correct": float((~flips).any(0).mean())}
        ev, od = np.arange(0, len(f0), 2), np.arange(1, len(f0), 2)
        r["crc"] = {}
        for a in alphas:
            t = crc_threshold(scores[sel][ev], f0[ev], a)
            acc = scores[sel][od] <= t
            r["crc"][f"{a:g}"] = {"threshold": t, "accept_rate": float(acc.mean()),
                                  "accepted_and_wrong": float((acc & f0[od]).mean()),
                                  "flip_among_accepted": float(f0[od][acc].mean()) if acc.any() else float("nan")}
        rep[s] = r
        md.append(f"\n## {float(s):+g} dB: draw-0 flip rate {100 * f0.mean():.1f}% (draw 0 matches the metric files: {agree:.3f})\n")
        md.append("| score | " + " | ".join(f"AUROC {t}" for t in targets) + " |")
        md.append("|---|" + "---|" * len(targets))
        for k in scores:
            md.append(f"| {k} | " + " | ".join(
                f"{r['auroc'][t][k][0]:.3f} [{r['auroc'][t][k][1]:.3f}, {r['auroc'][t][k][2]:.3f}]" for t in targets) + " |")
        md.append(f"\nRisk-coverage by {sel} (flip rate when accepting the lowest-scoring share): "
                  + ", ".join(f"{float(c) * 100:.0f}% -> {100 * v:.1f}%" for c, v in r["risk_coverage"].items()))
        b = r["best_of_n"]
        md.append(f"\nBest of {flips.shape[0]} draws: lowest residual {100 * b['lowest_residual_flip']:.1f}%, most central "
                  f"(DINOv2) {100 * b['most_central_flip']:.1f}% flips (draw 0: {100 * b['draw0_flip']:.1f}%; some draw "
                  f"correct for {100 * b['any_draw_correct']:.1f}% of images)")
        for a, c in r["crc"].items():
            md.append(f"\nConformal accept rule on {sel}, alpha {a}: accept {100 * c['accept_rate']:.1f}% of the odd images; "
                      f"accepted-and-wrong {100 * c['accepted_and_wrong']:.1f}% (bound {100 * float(a):.0f}%); "
                      f"flip rate among accepted {100 * c['flip_among_accepted']:.1f}%")
    (out / "consistency_report.json").write_text(json.dumps(rep, indent=1))
    (out / "consistency_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
