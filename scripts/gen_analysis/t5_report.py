"""T5 (month plan, C4): does draw disagreement beat trivial failure detectors, and how stable is the
conformal accept rule over random calibration splits? CPU only, from saved files.

Inputs (all on the same 1,000 class-spread images, DiT-B at guidance 1.5, draw 0 = the scored
reconstruction):
    CONSISTENCY.npz   consistency.py: ConvNeXt-L top-1 of 4 draws, DINOv2 CLS of 4 draws, the blind
                      noise estimate, the re-encoding residuals
    METRICS_DIR       semantic_metrics.py on the same draw-0 reconstructions: ConvNeXt-L probabilities,
                      CLIP-IQA, BRISQUE (dit__<snr>.npz, original.npz)
    SECOND.npz        second_classifier.py: ViT-B/16 and ResNet-50 probabilities (originals and draw 0)
    BANK.pt           DINOv2 CLS of 100 training images per class (dump.py), for the k-NN margin

Failure targets per image:
    flip        ConvNeXt-L top-1 of draw 0 differs from the original's (the definition used so far)
    sharp_flip  a flip whose CLIP-IQA is at least the originals' median (quality cannot reveal it)
    flip_vit    ViT-B/16 top-1 of draw 0 differs from the original's (a second definition: the
                ConvNeXt scores are then the independent baselines, the ViT ones circular)

Detectors (higher = more likely a failure), all computable at the receiver without the original:
    dis_dino[K]   1 - mean DINOv2 cosine between draw 0 and K-1 other draws (K = 2, 3, 4)
    cnx_*/vit_*/r50_*  1 - max-softmax (msp), entropy (ent), 1 - top-2 margin (mar) on draw 0
    knn_mar       1 - DINOv2 k-NN vote margin of draw 0 against the training bank (k = 10)
    clipiqa       -CLIP-IQA of draw 0; brisque  BRISQUE of draw 0 (no-reference image quality)
    noise         the blind per-image noise estimate (mean|y|^2 - E_s)
    res_sem       the semantic-stream re-encoding residual (consistency.py)
    combo_*       logistic regression on dis_dino4 plus one classifier score, cross-fitted on
                  even/odd images (each half scored by the model fitted on the other)

Reports per SNR: AUROC with a 95% bootstrap interval, the paired bootstrap difference
dis_dino4 minus each detector, the area under the risk-coverage curve (AURC; mean flip rate over all
acceptance levels, lower is better) and the flip rate when the best-scoring half is accepted. Then
split-conformal risk control (Angelopoulos et al. 2022, as consistency_report.py) over SPLITS random
half/half splits, per SNR and pooled over the SNRs (one threshold for every SNR, which is what a
receiver that is not told the SNR can use): mean, SD and 95th percentile of the realised
accepted-and-wrong rate, the share of splits above alpha, and the accept rate; for the pooled rule
also the per-SNR accepted-and-wrong rate (conditional risk; the guarantee is marginal only).

usage: t5_report.py CONSISTENCY.npz METRICS_DIR SECOND.npz BANK.pt OUT_DIR ORIGINAL_DUMP.npz [--splits 1000] [--boot 2000]

ORIGINAL_DUMP.npz: dump.py's _original.npz (DINOv2 CLS of the originals), for the continuous errors:
Spearman correlation of each detector with DreamSim, DISTS and the DINOv2 distance of draw 0 to the original.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

argv = sys.argv[1:]


def opt(flag, default):
    if flag in argv:
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


SPLITS, BOOT = int(opt("--splits", "1000")), int(opt("--boot", "2000"))
ALPHAS = (0.02, 0.05, 0.10)
cons, mdir, sec, bankf, out = np.load(argv[0]), Path(argv[1]), np.load(argv[2]), argv[3], Path(argv[4])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
snrs = sorted({k.split("_")[-1] for k in cons.files if k.startswith("res_sem_")}, key=float)
bank, bank_y = torch.load(bankf, map_location="cpu")
bank = torch.nn.functional.normalize(bank.float(), dim=1)


def auroc(score, pos):
    r = rankdata(score)
    p = pos.sum()
    q = len(pos) - p
    return float((r[pos].sum() - p * (p + 1) / 2) / (p * q)) if p and q else float("nan")


def aurc(score, wrong):
    """Mean flip rate among accepted images over every acceptance level (best-scoring first)."""
    w = wrong[np.argsort(score, kind="stable")]
    return float((np.cumsum(w) / np.arange(1, len(w) + 1)).mean())


def probs_scores(p, tag):
    p = p.astype(np.float64)
    p = p / p.sum(1, keepdims=True)
    top2 = np.sort(p, 1)[:, -2:]
    return {f"{tag}_msp": 1 - top2[:, 1], f"{tag}_ent": -(p * np.log(p + 1e-12)).sum(1),
            f"{tag}_mar": 1 - (top2[:, 1] - top2[:, 0])}


def knn_margin(e, k=10):
    e = torch.nn.functional.normalize(torch.from_numpy(e.astype(np.float32)), dim=1)
    top, ti = (e @ bank.T).topk(k, dim=1)
    votes = torch.zeros(len(e), int(bank_y.max()) + 1).scatter_add_(1, bank_y[ti], top)
    v = votes.sort(1, descending=True).values
    return (1 - (v[:, 0] - v[:, 1]) / v.sum(1)).numpy()


def crc_threshold(score, wrong, alpha):
    """Largest t with (n/(n+1)) mean[score <= t and wrong] + 1/(n+1) <= alpha (-inf if none)."""
    n = len(score)
    o = np.argsort(score, kind="stable")
    s, cw = score[o], np.cumsum(wrong[o])
    end = np.r_[s[1:] != s[:-1], True]  # last position of each run of tied scores
    ok = end & (cw <= alpha * (n + 1) - 1)
    return s[np.flatnonzero(ok)[-1]] if ok.any() else -np.inf


def fmt_ci(v):
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


orig_iqa = np.load(mdir / "original.npz")["clipiqa"]
iqa_bar = float(np.median(orig_iqa))
vit_orig = sec["vit_prob_orig"].astype(np.float32).argmax(1)
orig_emb = np.load(argv[5])["emb"].astype(np.float32) if len(argv) > 5 else None
CONT = ["dis_dino4", "vit_mar", "r50_mar", "cnx_mar", "clipiqa"]
md_cont = ["\n## Continuous error of draw 0 (no classifier): Spearman correlation with each detector\n",
           "Columns: DreamSim | DISTS | DINOv2 distance to the original; within each, " + " / ".join(CONT) + ".\n",
           "| SNR | DreamSim | DISTS | DINOv2 distance |", "|---|---|---|---|"]
md_diff = ["\nPaired bootstrap difference, dis_dino4 minus each detector (Spearman rho, 95% interval):\n",
           "| SNR | DreamSim | DISTS | DINOv2 distance |", "|---|---|---|---|"]
per_snr, md = {}, ["# T5: draw disagreement against trivial failure detectors; conformal over random splits\n",
                   "DiT-B (16-QAM, SNR-agnostic), guidance 1.5, 1,000 class-spread test images per SNR. "
                   "Detectors use only the received signal and the receiver's own outputs. AUROC 0.5 = no "
                   "information. Intervals: 95% bootstrap over images; differences are paired.\n"]
pooled = {"score": {}, "flip": [], "snr": []}
for s in snrs:
    top1 = cons[f"top1_{s}"]
    flip = top1[0] != cons["orig_top1"]
    m = np.load(mdir / f"dit__{s}.npz")
    agree = float((m["in1k_top1"] == top1[0]).mean())
    cls = cons[f"cls_{s}"].astype(np.float32)
    cls /= np.linalg.norm(cls, axis=-1, keepdims=True)
    cos = (cls[0][None] * cls[1:]).sum(-1)  # (3, N)
    sc = {f"dis_dino{k}": 1 - cos[:k - 1].mean(0) for k in (2, 3, 4)}
    sc.update(probs_scores(m["in1k_prob"], "cnx"))
    sc.update(probs_scores(sec[f"vit_prob_{s}"], "vit"))
    sc.update(probs_scores(sec[f"r50_prob_{s}"], "r50"))
    sc["knn_mar"] = knn_margin(cls[0])
    sc["clipiqa"] = -m["clipiqa"].astype(np.float64)
    sc["brisque"] = m["brisque"].astype(np.float64)
    sc["noise"] = cons[f"sig2_{s}"]
    sc["res_sem"] = cons[f"res_sem_{s}"][0]
    targets = {"flip": flip, "sharp_flip": flip & (m["clipiqa"] >= iqa_bar),
               "flip_vit": sec[f"vit_prob_{s}"].astype(np.float32).argmax(1) != vit_orig}
    # cross-fitted combinations of disagreement with one classifier's confidence
    ev = np.arange(len(flip)) % 2 == 0
    for other in ("vit_ent", "r50_ent", "cnx_ent", "knn_mar"):
        X = np.c_[sc["dis_dino4"], sc[other]]
        X = (X - X.mean(0)) / X.std(0)
        c = np.zeros(len(flip))
        for fit, app in ((ev, ~ev), (~ev, ev)):
            c[app] = LogisticRegression().fit(X[fit], flip[fit]).decision_function(X[app])
        sc[f"combo_{other}"] = c
    r = {"flip_rate": {t: float(v.mean()) for t, v in targets.items()}, "draw0_matches_metrics": agree,
         "auroc": {}, "diff_vs_dis_dino4": {}, "aurc": {}, "flip_at_half": {}}
    idx_b = [rng.integers(0, len(flip), len(flip)) for _ in range(BOOT)]
    for t, pos in targets.items():
        r["auroc"][t], r["diff_vs_dis_dino4"][t] = {}, {}
        ref_b = np.array([auroc(sc["dis_dino4"][i], pos[i]) for i in idx_b])
        for k, v in sc.items():
            b = np.array([auroc(v[i], pos[i]) for i in idx_b])
            a = auroc(v, pos)
            r["auroc"][t][k] = [a, *np.nanpercentile(b, [2.5, 97.5]).tolist()]
            d = ref_b - b
            r["diff_vs_dis_dino4"][t][k] = [auroc(sc["dis_dino4"], pos) - a, *np.nanpercentile(d, [2.5, 97.5]).tolist()]
    for k, v in sc.items():
        r["aurc"][k] = aurc(v, flip)
        r["flip_at_half"][k] = float(flip[np.argsort(v, kind="stable")[: len(flip) // 2]].mean())
    r["aurc_oracle"] = aurc(flip.astype(float) + rng.random(len(flip)) * 1e-6, flip)
    # continuous, classifier-free error of draw 0: Spearman of each detector with it, paired bootstrap
    # difference dis_dino4 minus the detector (DINOv2 distance shares dis_dino's embedding space)
    oe = orig_emb / np.linalg.norm(orig_emb, axis=1, keepdims=True)
    errs = {"DreamSim": m["dreamsim"], "DISTS": m["dists"], "DINOv2 distance": 1 - (cls[0] * oe).sum(1)}
    rk = {k: rankdata(v) for k, v in sc.items()}
    r["spearman_error"] = {}
    for en, ev in errs.items():
        re_ = rankdata(ev)
        rho = lambda a, b, i: float(np.corrcoef(a[i], b[i])[0, 1])  # noqa: E731 (Spearman via ranks)
        allidx = np.arange(len(ev))
        ref = np.array([rho(rk["dis_dino4"], re_, i) for i in idx_b[:1000]])
        r["spearman_error"][en] = {}
        for k in CONT:
            b = np.array([rho(rk[k], re_, i) for i in idx_b[:1000]])
            r["spearman_error"][en][k] = {"rho": rho(rk[k], re_, allidx), "diff_vs_dis_dino4":
                                          [rho(rk["dis_dino4"], re_, allidx) - rho(rk[k], re_, allidx),
                                           *np.percentile(ref - b, [2.5, 97.5]).tolist()]}
    md_cont.append(f"| {float(s):+g} dB | " + " | ".join(
        " / ".join(f"{r['spearman_error'][en][k]['rho']:+.2f}" for k in CONT) for en in errs) + " |")
    md_diff.append(f"| {float(s):+g} dB | " + " | ".join(
        "; ".join(f"{k} {r['spearman_error'][en][k]['diff_vs_dis_dino4'][0]:+.2f} "
                  f"[{r['spearman_error'][en][k]['diff_vs_dis_dino4'][1]:+.2f}, {r['spearman_error'][en][k]['diff_vs_dis_dino4'][2]:+.2f}]"
                  for k in CONT if k != "dis_dino4") for en in errs) + " |")
    per_snr[s] = r
    for k, v in sc.items():
        pooled["score"].setdefault(k, []).append(v)
    pooled["flip"].append(flip)
    pooled["snr"].append(np.full(len(flip), float(s)))

    md.append(f"\n## {float(s):+g} dB: flip {100 * flip.mean():.1f}%, sharp flip {100 * targets['sharp_flip'].mean():.1f}%, "
              f"ViT flip {100 * targets['flip_vit'].mean():.1f}% (draw 0 matches the metric files: {agree:.3f})\n")
    md.append("| detector | AUROC flip | dis_dino4 minus it | AUROC sharp flip | AUROC ViT flip | AURC | flips, best half |")
    md.append("|---|---|---|---|---|---|---|")
    for k in sc:
        md.append(f"| {k} | {fmt_ci(r['auroc']['flip'][k])} | {r['diff_vs_dis_dino4']['flip'][k][0]:+.3f} "
                  f"[{r['diff_vs_dis_dino4']['flip'][k][1]:+.3f}, {r['diff_vs_dis_dino4']['flip'][k][2]:+.3f}] | "
                  f"{fmt_ci(r['auroc']['sharp_flip'][k])} | {fmt_ci(r['auroc']['flip_vit'][k])} | "
                  f"{r['aurc'][k]:.3f} | {100 * r['flip_at_half'][k]:.1f}% |")
    md.append(f"\nAURC of a perfect detector: {r['aurc_oracle']:.3f}; of a random one: {flip.mean():.3f}.")

md += md_cont + md_diff
# ---- conformal risk control over random splits ----
P = {k: np.concatenate(v) for k, v in pooled["score"].items()}
PF, PS = np.concatenate(pooled["flip"]), np.concatenate(pooled["snr"])
indep = [k for k in per_snr[snrs[0]]["auroc"]["flip"] if k.startswith(("vit_", "r50_", "knn", "clipiqa", "brisque",
                                                                        "noise", "res_sem"))]
best_base = max(indep, key=lambda k: np.mean([per_snr[s]["auroc"]["flip"][k][0] for s in snrs]))
conf_scores = ["dis_dino4", best_base, "combo_" + best_base if "combo_" + best_base in P else "combo_vit_ent", "cnx_msp"]


def split_study(score, wrong, groups=None):
    n = len(score)
    res = {}
    for a in ALPHAS:
        aw, acc, fa, cond = [], [], [], []
        for _ in range(SPLITS):
            perm = rng.permutation(n)
            cal, te = perm[: n // 2], perm[n // 2:]
            t = crc_threshold(score[cal], wrong[cal], a)
            ok = score[te] <= t
            aw.append((ok & wrong[te]).mean())
            acc.append(ok.mean())
            fa.append(wrong[te][ok].mean() if ok.any() else np.nan)
            if groups is not None:
                cond.append([((ok & wrong[te])[groups[te] == g]).mean() for g in sorted(set(groups))] +
                            [ok[groups[te] == g].mean() for g in sorted(set(groups))])
        aw, acc = np.array(aw), np.array(acc)
        e = {"accepted_and_wrong_mean": float(aw.mean()), "accepted_and_wrong_sd": float(aw.std()),
             "accepted_and_wrong_p95": float(np.percentile(aw, 95)), "share_above_alpha": float((aw > a).mean()),
             "accept_mean": float(acc.mean()), "accept_sd": float(acc.std()),
             "flip_among_accepted": float(np.nanmean(fa))}
        if groups is not None:
            c = np.array(cond).mean(0)
            g = sorted(set(groups))
            e["per_snr_accepted_and_wrong"] = {f"{v:g}": float(c[i]) for i, v in enumerate(g)}
            e["per_snr_accept"] = {f"{v:g}": float(c[len(g) + i]) for i, v in enumerate(g)}
        res[f"{a:g}"] = e
    return res


crc = {"per_snr": {}, "pooled": {}}
md.append(f"\n## Conformal accept rule over {SPLITS} random half/half calibration/test splits\n")
md.append("Accepted-and-wrong = share of test images accepted whose class flipped; the rule bounds its "
          "expectation by alpha. Mean (SD) [95th percentile]; share of splits above alpha.\n")
md.append("| calibration | detector | alpha | accepted-and-wrong | splits above alpha | accepted | flips among accepted |")
md.append("|---|---|---|---|---|---|---|")
for s in snrs:
    crc["per_snr"][s] = {}
    for k in conf_scores:
        i = slice(snrs.index(s) * 1000, (snrs.index(s) + 1) * 1000)
        crc["per_snr"][s][k] = split_study(P[k][i], PF[i])
        for a, e in crc["per_snr"][s][k].items():
            md.append(f"| {float(s):+g} dB | {k} | {a} | {100 * e['accepted_and_wrong_mean']:.2f}% "
                      f"({100 * e['accepted_and_wrong_sd']:.2f}) [{100 * e['accepted_and_wrong_p95']:.2f}] | "
                      f"{100 * e['share_above_alpha']:.0f}% | {100 * e['accept_mean']:.1f}% ({100 * e['accept_sd']:.1f}) | "
                      f"{100 * e['flip_among_accepted']:.1f}% |")
for k in conf_scores:
    crc["pooled"][k] = split_study(P[k], PF, PS)
    for a, e in crc["pooled"][k].items():
        md.append(f"| pooled, all SNRs | {k} | {a} | {100 * e['accepted_and_wrong_mean']:.2f}% "
                  f"({100 * e['accepted_and_wrong_sd']:.2f}) [{100 * e['accepted_and_wrong_p95']:.2f}] | "
                  f"{100 * e['share_above_alpha']:.0f}% | {100 * e['accept_mean']:.1f}% ({100 * e['accept_sd']:.1f}) | "
                  f"{100 * e['flip_among_accepted']:.1f}% |")
md.append("\nPooled rule (one threshold for every SNR), per-SNR accepted-and-wrong / accepted:\n")
for k in conf_scores:
    for a, e in crc["pooled"][k].items():
        md.append(f"- {k}, alpha {a}: " + "; ".join(
            f"{float(g):+g} dB {100 * e['per_snr_accepted_and_wrong'][g]:.2f}% / {100 * e['per_snr_accept'][g]:.1f}%"
            for g in e["per_snr_accepted_and_wrong"]))
pooled_auroc = {k: auroc(v, PF) for k, v in P.items()}
md.append("\nPooled AUROC for flips over all three SNRs (the detector also sees the SNR's effect): " +
          ", ".join(f"{k} {v:.3f}" for k, v in sorted(pooled_auroc.items(), key=lambda kv: -kv[1])))
md.append(f"\nBest independent baseline (mean AUROC over SNRs): {best_base}.")
(out / "t5_report.json").write_text(json.dumps({"per_snr": per_snr, "crc": crc, "pooled_auroc": pooled_auroc,
                                                "best_independent_baseline": best_base}, indent=1))
(out / "t5_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
