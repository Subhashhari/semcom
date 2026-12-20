"""T6, second half (month plan, C5): the draw spread as an SNR estimator, against the estimators a
receiver can run on the received symbols. CPU only.

    t6_report.py POSTERIOR_SNR.npz ESTIMATORS.npz OUT_DIR

POSTERIOR_SNR.npz: posterior.py at -10 to +10 dB, K = 4, guidance 1.5 (spread_0_<snr>_g1.5, per image).
ESTIMATORS.npz: spread_snr_estimators.py on the same images and SNRs (est_<cue>_<snr>).

The spread estimator: isotonic regression of the SNR on log(spread), fitted on the even images over
all SNRs and applied to the odd images (a receiver would fit it once, offline). Every estimator is
scored on the odd images against the nominal SNR: bias, RMSE and the share within 1 dB, per SNR and
over -5..+5 dB (the training range) and -10..+10 dB. Also: how much of the variance of log(spread)
the SNR explains and how much the image does (two-way decomposition, no interaction term), and the
AUROC with which each estimator orders an image's two SNRs 5 dB apart (the same image at s and s+5).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

post, est, out = np.load(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
if not np.array_equal(post["index"], est["index"]):
    raise SystemExit("the two files are on different images")
snrs = [float(s) for s in est["snrs"]]
S = np.array(snrs)
n = len(post["index"])
ls = np.stack([np.log(post[f"spread_0_{s:g}_g1.5"]) for s in snrs])  # (n_snr, n)
ev, od = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1

iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(ls[:, ev].ravel(), np.repeat(S, ev.sum()))
E = {"spread (K=4)": np.stack([iso.predict(ls[i]) for i in range(len(snrs))])}
for cue, name in (("energy", "energy"), ("dd", "decision-directed"), ("hybrid", "hybrid"),
                  ("m2m4", "M2M4 (uniform kurtosis)"), ("m2m4_emp", "M2M4 (kurtosis sent)")):
    v = np.stack([est[f"est_{cue}_{s:g}"] for s in snrs])
    E[name] = np.clip(np.where(np.isfinite(v), v, 40.0), -20, 40)  # a failed estimate counts as +40 dB

# variance decomposition of log(spread): SNR effect, image effect, residual
grand = ls.mean()
snr_eff = ls.mean(1, keepdims=True) - grand
img_eff = ls.mean(0, keepdims=True) - grand
resid = ls - grand - snr_eff - img_eff
tot = ((ls - grand) ** 2).sum()
decomp = {"snr": float((snr_eff ** 2).sum() * n / tot), "image": float((img_eff ** 2).sum() * len(snrs) / tot),
          "residual": float((resid ** 2).sum() / tot)}

from scipy.stats import spearmanr  # noqa: E402

# within one SNR, does an image's spread predict its own draw error (what C4 relies on)?
within = {f"{s:g}": float(spearmanr(ls[i], post[f"mse_0_{s:g}_g1.5"][0]).statistic) for i, s in enumerate(snrs)}
rep = {"decomposition_log_spread": decomp, "spearman_spread_vs_draw_mse_within_snr": within,
       "per_snr": {}, "overall": {}, "order_5db": {}}
for name, v in E.items():
    e = v[:, od] - S[:, None]
    rep["per_snr"][name] = {f"{s:g}": {"bias": float(e[i].mean()), "rmse": float(np.sqrt((e[i] ** 2).mean())),
                                       "within_1db": float((np.abs(e[i]) <= 1).mean())} for i, s in enumerate(snrs)}
    for lab, sel in (("-5..+5 dB", np.abs(S) <= 5), ("-10..+10 dB", np.ones(len(S), bool))):
        rep["overall"].setdefault(lab, {})[name] = {"rmse": float(np.sqrt((e[sel] ** 2).mean())),
                                                   "mae": float(np.abs(e[sel]).mean()),
                                                   "within_1db": float((np.abs(e[sel]) <= 1).mean())}
    # same image, SNRs 5 dB apart: share of pairs the estimator orders correctly (ties half)
    pairs = [(i, j) for i in range(len(S)) for j in range(len(S)) if abs(S[j] - S[i] - 5) < 1e-9]
    acc = [((v[j, od] > v[i, od]) + 0.5 * (v[j, od] == v[i, od])).mean() for i, j in pairs]
    rep["order_5db"][name] = {f"{S[i]:g} vs {S[j]:g}": float(a) for (i, j), a in zip(pairs, acc)}

(out / "t6_report.json").write_text(json.dumps(rep, indent=1))

L = ["# T6: is the draw spread an SNR estimator?\n",
     f"DiT-B (16-QAM, never told the SNR), guidance 1.5, K = 4 draws, {n} class-spread images, AWGN at "
     f"{', '.join(f'{s:g}' for s in snrs)} dB. The spread-to-SNR map (isotonic) is fitted on the even images; "
     "everything below is on the odd images. A failed estimate (non-positive noise) counts as +40 dB.\n",
     f"Variance of log(spread) explained by the SNR {100 * decomp['snr']:.0f}%, by the image "
     f"{100 * decomp['image']:.0f}%, residual {100 * decomp['residual']:.0f}%.\n",
     "Within one SNR, Spearman correlation of an image's spread with its own draw-0 MSE: " +
     ", ".join(f"{s} dB {v:+.2f}" for s, v in within.items()) + "\n",
     "| estimator | RMSE, -5..+5 dB | within 1 dB | RMSE, -10..+10 dB | within 1 dB |", "|---|---|---|---|---|"]
for name in E:
    a, b = rep["overall"]["-5..+5 dB"][name], rep["overall"]["-10..+10 dB"][name]
    L.append(f"| {name} | {a['rmse']:.2f} dB | {100 * a['within_1db']:.0f}% | {b['rmse']:.2f} dB | {100 * b['within_1db']:.0f}% |")
L += ["\nPer SNR, bias / RMSE (dB):\n", "| estimator | " + " | ".join(f"{s:g}" for s in snrs) + " |",
      "|---|" + "---|" * len(snrs)]
for name in E:
    L.append(f"| {name} | " + " | ".join(f"{rep['per_snr'][name][f'{s:g}']['bias']:+.2f} / "
                                          f"{rep['per_snr'][name][f'{s:g}']['rmse']:.2f}" for s in snrs) + " |")
L += ["\nSame image at two SNRs 5 dB apart: share of pairs ordered correctly:\n",
      "| estimator | " + " | ".join(rep["order_5db"]["spread (K=4)"]) + " |",
      "|---|" + "---|" * len(rep["order_5db"]["spread (K=4)"])]
for name in E:
    L.append(f"| {name} | " + " | ".join(f"{100 * v:.0f}%" for v in rep["order_5db"][name].values()) + " |")
L.append("\n![estimates](t6_estimates.png)")
(out / "t6_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
for name, col, off in (("spread (K=4)", "#2a78d6", -0.25), ("energy", "#52514e", 0.0), ("hybrid", "#d6802a", 0.25)):
    v = E[name][:, od]
    q = np.percentile(v, [10, 50, 90], axis=1)
    ax.errorbar(S + off, q[1], yerr=[q[1] - q[0], q[2] - q[1]], fmt="o", ms=4, lw=1.2, color=col, label=name, capsize=0)
ax.plot([-11, 11], [-11, 11], color="#b5b3ad", lw=0.8, ls="--", zorder=0)
ax.set_xlabel("channel SNR (dB)")
ax.set_ylabel("estimated SNR (dB): median, 10th-90th pct")
ax.set_xlim(-11, 11)
ax.set_ylim(-14, 24)
ax.grid(color="#e4e3df", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Per-image SNR estimates, 250 held-out images", fontsize=9, loc="left")
fig.savefig(out / "t6_estimates.png", dpi=160)
