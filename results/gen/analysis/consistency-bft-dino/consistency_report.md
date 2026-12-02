# Channel-consistency check (E-A3 part 2)

Failure = ConvNeXt-L top-1 differs from the original's; sharp = CLIP-IQA at least the originals' median. AUROC 0.5 = no information, 1 = perfect flagging; 95% bootstrap intervals.


## -5 dB: draw-0 flip rate 22.3% (draw 0 matches the metric files: 0.991)

| score | AUROC flip | AUROC sharp_flip |
|---|---|---|
| res_sem | 0.658 [0.618, 0.697] | 0.653 [0.598, 0.706] |
| res_det | 0.503 [0.461, 0.547] | 0.426 [0.373, 0.477] |
| res_sum | 0.572 [0.533, 0.617] | 0.504 [0.450, 0.555] |
| dis_dino | 0.754 [0.722, 0.785] | 0.750 [0.709, 0.790] |
| dis_class | 0.917 [0.892, 0.938] | 0.876 [0.848, 0.904] |

Risk-coverage by dis_dino (flip rate when accepting the lowest-scoring share): 50% -> 10.4%, 70% -> 14.0%, 80% -> 16.9%, 90% -> 19.4%, 95% -> 21.1%, 100% -> 22.3%

Best of 4 draws: lowest residual 19.6%, most central (DINOv2) 21.2% flips (draw 0: 22.3%; some draw correct for 89.1% of images)

Conformal accept rule on dis_dino, alpha 0.02: accept 36.0% of the odd images; accepted-and-wrong 1.2% (bound 2%); flip rate among accepted 3.3%

Conformal accept rule on dis_dino, alpha 0.05: accept 55.4% of the odd images; accepted-and-wrong 6.6% (bound 5%); flip rate among accepted 11.9%

## +0 dB: draw-0 flip rate 11.0% (draw 0 matches the metric files: 0.999)

| score | AUROC flip | AUROC sharp_flip |
|---|---|---|
| res_sem | 0.660 [0.605, 0.716] | 0.676 [0.608, 0.742] |
| res_det | 0.529 [0.471, 0.582] | 0.426 [0.356, 0.508] |
| res_sum | 0.599 [0.539, 0.651] | 0.540 [0.468, 0.613] |
| dis_dino | 0.745 [0.697, 0.789] | 0.781 [0.721, 0.830] |
| dis_class | 0.812 [0.765, 0.854] | 0.825 [0.762, 0.884] |

Risk-coverage by dis_dino (flip rate when accepting the lowest-scoring share): 50% -> 3.4%, 70% -> 6.1%, 80% -> 7.8%, 90% -> 9.3%, 95% -> 10.0%, 100% -> 11.0%

Best of 4 draws: lowest residual 10.6%, most central (DINOv2) 10.9% flips (draw 0: 11.0%; some draw correct for 93.2% of images)

Conformal accept rule on dis_dino, alpha 0.02: accept 47.0% of the odd images; accepted-and-wrong 1.2% (bound 2%); flip rate among accepted 2.6%

Conformal accept rule on dis_dino, alpha 0.05: accept 68.0% of the odd images; accepted-and-wrong 2.8% (bound 5%); flip rate among accepted 4.1%

## +5 dB: draw-0 flip rate 8.1% (draw 0 matches the metric files: 0.999)

| score | AUROC flip | AUROC sharp_flip |
|---|---|---|
| res_sem | 0.600 [0.536, 0.661] | 0.613 [0.535, 0.688] |
| res_det | 0.586 [0.526, 0.641] | 0.549 [0.470, 0.622] |
| res_sum | 0.605 [0.549, 0.662] | 0.593 [0.520, 0.662] |
| dis_dino | 0.746 [0.685, 0.802] | 0.799 [0.736, 0.856] |
| dis_class | 0.782 [0.727, 0.837] | 0.820 [0.747, 0.883] |

Risk-coverage by dis_dino (flip rate when accepting the lowest-scoring share): 50% -> 3.4%, 70% -> 4.3%, 80% -> 5.2%, 90% -> 6.2%, 95% -> 7.2%, 100% -> 8.1%

Best of 4 draws: lowest residual 7.6%, most central (DINOv2) 8.4% flips (draw 0: 8.1%; some draw correct for 95.4% of images)

Conformal accept rule on dis_dino, alpha 0.02: accept 42.2% of the odd images; accepted-and-wrong 0.6% (bound 2%); flip rate among accepted 1.4%

Conformal accept rule on dis_dino, alpha 0.05: accept 85.4% of the odd images; accepted-and-wrong 4.4% (bound 5%); flip rate among accepted 5.2%
