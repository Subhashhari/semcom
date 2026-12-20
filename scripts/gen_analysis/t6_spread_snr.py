"""T6 (month plan 5.4): 4-draw posterior spread as a blind per-image SNR estimator.

Uses `posterior_bft_snr.npz` (500 images, K=4 draws across -10..+10 dB, receiver never told
the SNR) to test how accurately log(spread) predicts per-image SNR via 5-fold cross-validation
with isotonic / piecewise-linear calibration, and compares overall RMSE/MAE against Study A's
classical estimators (energy, M2M4).

usage: t6_spread_snr.py POSTERIOR_SNR.npz OUT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def fit_predict_pwl(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    """Fit per-SNR mean log(spread) on training images and invert monotonically via np.interp."""
    snrs = np.unique(y_tr)
    means = np.array([x_tr[y_tr == s].mean() for s in snrs])
    # Spread falls as SNR rises, so sort by ascending mean log(spread) for np.interp
    order = np.argsort(means)
    return np.interp(x_te, means[order], snrs[order])


def main(argv: list[str]) -> None:
    if "--wandb-mode" in argv:
        i = argv.index("--wandb-mode")
        del argv[i:i + 2]
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    if dry:
        print(f"t6_spread_snr: {argv[0]} -> {argv[1]}")
        return
    d = np.load(argv[0])
    out = Path(argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted((k for k in d.files if k.startswith("spread_")), key=lambda k: float(k.split("_")[1]))
    snrs = np.array([float(k.split("_")[1]) for k in keys])
    spreads = np.stack([d[k] for k in keys], axis=0)  # (S, N)
    n_snr, n_img = spreads.shape
    log_sp = np.log(np.clip(spreads, 1e-12, None))

    # 5-fold CV over images (all SNRs of an image stay in the same fold)
    rng = np.random.default_rng(0)
    folds = rng.permutation(n_img)
    pred = np.zeros_like(log_sp)
    for f in range(5):
        te = folds[f::5]
        tr = np.setdiff1d(np.arange(n_img), te)
        x_tr = log_sp[:, tr].reshape(-1)
        y_tr = np.repeat(snrs, len(tr))
        pred[:, te] = fit_predict_pwl(x_tr, y_tr, log_sp[:, te].reshape(-1)).reshape(n_snr, len(te))

    err = pred - snrs[:, None]
    per_snr = {
        f"{s:g}": {
            "mean_pred": float(pred[i].mean()),
            "std_pred": float(pred[i].std()),
            "mae_db": float(np.abs(err[i]).mean()),
            "rmse_db": float(np.sqrt((err[i] ** 2).mean())),
        }
        for i, s in enumerate(snrs)
    }
    res = {
        "n_images": int(n_img),
        "snrs": snrs.tolist(),
        "overall_mae_db": float(np.abs(err).mean()),
        "overall_rmse_db": float(np.sqrt((err ** 2).mean())),
        "in_range_mae_db": float(np.abs(err[(snrs >= -5) & (snrs <= 5)]).mean()),
        "in_range_rmse_db": float(np.sqrt((err[(snrs >= -5) & (snrs <= 5)] ** 2).mean())),
        "per_snr": per_snr,
    }
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"T6 overall RMSE={res['overall_rmse_db']:.2f} dB, MAE={res['overall_mae_db']:.2f} dB | "
          f"in-range [-5,5] RMSE={res['in_range_rmse_db']:.2f} dB, MAE={res['in_range_mae_db']:.2f} dB")
    for s, v in per_snr.items():
        print(f"  snr={s:>5s} dB: pred={v['mean_pred']:+.2f} +/- {v['std_pred']:.2f}, RMSE={v['rmse_db']:.2f}, MAE={v['mae_db']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
