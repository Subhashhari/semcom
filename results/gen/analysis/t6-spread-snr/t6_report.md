# T6: is the draw spread an SNR estimator?

DiT-B (16-QAM, never told the SNR), guidance 1.5, K = 4 draws, 500 class-spread images, AWGN at -10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10 dB. The spread-to-SNR map (isotonic) is fitted on the even images; everything below is on the odd images. A failed estimate (non-positive noise) counts as +40 dB.

Variance of log(spread) explained by the SNR 51%, by the image 44%, residual 5%.

Within one SNR, Spearman correlation of an image's spread with its own draw-0 MSE: -10 dB +0.83, -7.5 dB +0.90, -5 dB +0.95, -2.5 dB +0.97, 0 dB +0.98, 2.5 dB +0.98, 5 dB +0.98, 7.5 dB +0.98, 10 dB +0.98

| estimator | RMSE, -5..+5 dB | within 1 dB | RMSE, -10..+10 dB | within 1 dB |
|---|---|---|---|---|
| spread (K=4) | 3.90 dB | 23% | 4.60 dB | 22% |
| energy | 0.41 dB | 97% | 2.57 dB | 89% |
| decision-directed | 4.21 dB | 0% | 3.58 dB | 0% |
| hybrid | 0.37 dB | 99% | 0.36 dB | 99% |
| M2M4 (uniform kurtosis) | 7.43 dB | 67% | 14.45 dB | 53% |
| M2M4 (kurtosis sent) | 7.43 dB | 65% | 14.46 dB | 50% |

Per SNR, bias / RMSE (dB):

| estimator | -10 | -7.5 | -5 | -2.5 | 0 | 2.5 | 5 | 7.5 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| spread (K=4) | +2.22 / 3.58 | +3.45 / 5.24 | +3.47 / 5.26 | +2.74 / 4.47 | +1.65 / 3.44 | +0.10 / 2.57 | -2.04 / 3.17 | -4.29 / 4.90 | -6.68 / 7.09 |
| energy | +0.01 / 0.08 | -0.01 / 0.09 | +0.01 / 0.10 | +0.01 / 0.15 | +0.02 / 0.24 | +0.03 / 0.42 | +0.08 / 0.77 | +0.38 / 2.67 | +1.74 / 7.18 |
| decision-directed | +2.56 / 2.56 | +3.16 / 3.16 | +3.80 / 3.80 | +4.32 / 4.32 | +4.57 / 4.57 | +4.44 / 4.44 | +3.83 / 3.83 | +2.79 / 2.79 | +1.58 / 1.58 |
| hybrid | +0.20 / 0.22 | +0.27 / 0.28 | +0.36 / 0.37 | +0.39 / 0.41 | +0.33 / 0.38 | +0.19 / 0.32 | +0.02 / 0.33 | -0.08 / 0.40 | -0.07 / 0.44 |
| M2M4 (uniform kurtosis) | +21.34 / 31.46 | +13.61 / 24.70 | +5.81 / 16.47 | -0.43 / 1.52 | -0.24 / 0.87 | -0.24 / 0.77 | -0.39 / 0.97 | -0.52 / 1.27 | -0.79 / 1.78 |
| M2M4 (kurtosis sent) | +21.41 / 31.47 | +13.69 / 24.70 | +5.92 / 16.48 | -0.29 / 1.50 | -0.06 / 0.86 | +0.01 / 0.76 | -0.01 / 0.94 | +0.08 / 1.29 | +0.23 / 1.95 |

Same image at two SNRs 5 dB apart: share of pairs ordered correctly:

| estimator | -10 vs -5 | -7.5 vs -2.5 | -5 vs 0 | -2.5 vs 2.5 | 0 vs 5 | 2.5 vs 7.5 | 5 vs 10 |
|---|---|---|---|---|---|---|---|
| spread (K=4) | 100% | 99% | 96% | 97% | 92% | 83% | 74% |
| energy | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| decision-directed | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| hybrid | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| M2M4 (uniform kurtosis) | 49% | 67% | 86% | 100% | 100% | 100% | 100% |
| M2M4 (kurtosis sent) | 49% | 67% | 86% | 100% | 100% | 100% | 100% |

![estimates](t6_estimates.png)
