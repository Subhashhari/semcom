"""Training queue for the RTX 5060: the runs that must reach convergence and are too long for
one 12-hour Kaggle session. Runs the stages in order, each as scripts/run_gen.py; safe to stop and
start again (finished runs are skipped, unfinished ones resume from checkpoint.pt).

Every run here trains to convergence (--patience: stop after 10 validations, i.e. 20k steps,
without a 0.2% val-loss gain; --steps is only a cap) at a constant learning rate, and is scored on
the same test sets as the Kaggle runs. Outputs go to results/gen/p128-conv/.

  1 cnn16       blind 16-QAM CNN, pixel MSE (the reference's first stage)
  2 cnn16-ft    + 0.1 LPIPS from stage 1's best weights: the converged reference
  3 cnn         blind analog CNN, pixel MSE
  4 cnn-ft      + 0.1 LPIPS: the converged analog reference
  (stages 1-4 and cnn16-cos were dropped on 19 Nov: 128 px is closed; month plan, section 6)
  cnn16-cos     stage 1 with a cosine decay over 60k steps: does it reach the converged quality?
  ref16         CNN + diffusion refiner on the converged reference (option B); only when named:
                the 18 Nov sweep (g-s3) showed a refiner in the SD-VAE latent at 128 px cannot keep
                the CNN's semantics

256 px test (configs/gen/p256.yaml, same bandwidth ratio; only when named):
  dit256        blind 16-QAM DiT-S to convergence, the recipe of the 128 px g-v1 (results/gen/p256-conv)
  cnn256        blind 16-QAM CNN, pixel MSE, 40k steps: the budget of the 128 px reference g-cb2
  cnn256-ft     + 0.1 LPIPS for 10k steps from cnn256 (results/gen/p256-perc)
  dit256-s1     dit256 with seed 1;  dit256-repa  dit256 + REPA (0.5, depth 4); both to convergence
  dump256       reconstructions of the three for the analysis suite (results/gen/dump/p256; then
                scripts/gen_analysis/suite.py scripts/gen_analysis/specs/p256.json on the development PC)
The CNN is trained at the reference's budget, not to convergence: a DiT that loses to it loses to
a converged one too; only a DiT that wins needs the converged CNN (pre-registered 18 Nov):
  cnn256-conv     the cnn256 run continued from its checkpoint to convergence (patience 10, as the DiT)
  cnn256-conv-ft  + 0.1 LPIPS from it, to convergence; both in results/gen/p256-conv
  dump256-conv    reconstructions for scripts/gen_analysis/specs/p256-conv.json

usage (from the repo root, on the 5060 machine):
    python scripts/gen_5060.py cnn16 cnn16-ft  # only these stages
    python scripts/gen_5060.py --check         # environment check only

First time: a PyTorch build with Blackwell (sm_120) support, e.g.
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt diffusers lpips torch-fidelity torchmetrics pyyaml scipy
(without torchmetrics the test sets run but FID is silently left out)
The Imagenette data (about 0.3 GB) downloads on first use; the cache needs about 5 GB.

Bring back: copy results/gen/p128-conv/ (with best.pt, about 0.3 GB per generative run) into the
same path on the development PC."""
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
OUT = "results/gen/p128-conv"
CONV = ["--patience", "10", "--out-dir", OUT, "--wandb-mode", "offline"]
TESTS = [  # the test sets every compared run is scored on (as the Kaggle jobs)
    ["--eval-snrs", "-5", "0", "5", "--evaluate"],
    ["--eval-subset", "spread", "--eval-suffix", "spread", "--eval-snrs", "-5", "0", "5", "--evaluate"],
    ["--eval-subset", "spread", "--eval-suffix", "spread-curve", "--eval-snrs", "-10", "-7.5", "-2.5", "2.5",
     "7.5", "10", "--evaluate"],
]
GEN_STEPS = ["--sample-steps", "10"]  # sampling steps for the generative runs' test sets


def cnn(qam: bool) -> list[list[str]]:
    base = ["--models", "cnn", "--arms", "blind", "--sanity-steps", "0"] + (["--qam", "16"] if qam else [])
    name = "cnn_cbr48_qam16_blind-5to5_s0" if qam else "cnn_cbr48_blind-5to5_s0"
    pixel = base + ["--steps", "300000"] + CONV
    ft = base + ["--init-from", f"{OUT}/{name}", "--cnn-lpips-weight", "0.1", "--tag", "ft",
                 "--steps", "150000"] + CONV
    return [pixel + TESTS[1]], [ft + t for t in TESTS]


CNN16, CNN16_FT = cnn(True)
CNN, CNN_FT = cnn(False)
REF16 = ["--models", "refiner", "--arms", "blind", "--qam", "16",
         "--refine-from", f"{OUT}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0", "--steps", "200000"] + CONV
# Recipe calibration (plan of 19 Nov): the cnn16 run with a cosine decay over 60k steps. If its
# spread test lands within the seed spread of the converged constant-LR cnn16 (~200k steps), the
# SNR-placement study's CNN arms and a converged 256 px CNN can use it at a third of the cost.
CNN16_COS = [["--models", "cnn", "--arms", "blind", "--sanity-steps", "0", "--qam", "16",
              "--lr-schedule", "cosine", "--steps", "60000", "--out-dir", OUT, "--wandb-mode", "offline"]
             + TESTS[1]]
STAGES = {
    "cnn16": CNN16,
    "cnn16-cos": CNN16_COS,
    "cnn16-ft": CNN16_FT,
    "cnn": CNN,
    "cnn-ft": CNN_FT,
    "ref16": [REF16 + GEN_STEPS + t for t in TESTS],
}
P256 = ["--config", "configs/gen/p256.yaml", "--wandb-mode", "offline"]
DIT256 = P256 + ["--models", "dit", "--arms", "blind", "--qam", "16", "--steps", "150000", "--patience", "10",
                 "--out-dir", "results/gen/p256-conv"]
# The 256 px CNN needs about 12 GB at batch 64 (24 GB with LPIPS): each batch of 64 goes through
# in chunks of 32 (8 with LPIPS) whose gradients are added up (grad_accum, CNN only; the gradient
# matches the whole batch's to 0.03%). On the 5060: 1.18 batches/s, 0.59 with LPIPS.
CNN256_BASE = P256 + ["--models", "cnn", "--arms", "blind", "--qam", "16", "--sanity-steps", "0"]
CNN256 = CNN256_BASE + ["--out-dir", "results/gen/p256-perc", "--grad-accum", "2"]
CNN256_FT = CNN256 + ["--init-from", "results/gen/p256-perc/cnn_cbr48_qam16_blind-5to5_s0",
                      "--cnn-lpips-weight", "0.1", "--steps", "10000", "--tag", "ft", "--grad-accum", "8"]
# The pre-registered re-check if the DiT passes (18 Nov): the same CNN trained to convergence by
# the DiT's rule (constant LR, patience 10). The pixel stage continues the 40k-step run from its
# checkpoint (optimiser state and validation history kept), then the LPIPS stage to convergence.
CONV256 = "results/gen/p256-conv"
CONVLONG = "results/gen/p256-conv-long"  # E-B3: the CNN's LPIPS stage continued past its 36k cap
CNN256_SRC = "results/gen/p256-perc/cnn_cbr48_qam16_blind-5to5_s0"
# Capped at 140k steps on 21 Nov, the converged DiT's step count: at 132k the validation loss was
# still falling by about 0.05% per validation, so patience alone would have run on for hours.
CNN256_CONV = CNN256_BASE + ["--out-dir", CONV256, "--grad-accum", "2", "--steps", "140000", "--patience", "10"]
# LPIPS stage capped at 36k on 22 Nov (user): validation loss still fell about 0.15% per validation,
# DINOv2 on validation had flattened (+0.007 over the last 12k), patience would have run 10-20 h more.
CNN256_CONV_FT = CNN256_BASE + ["--out-dir", CONV256, "--init-from", f"{CONV256}/cnn_cbr48_qam16_blind-5to5_s0",
                                "--cnn-lpips-weight", "0.1", "--tag", "ft", "--grad-accum", "8",
                                "--steps", "36000", "--patience", "10"]
REPA = ["--repa-weight", "0.5", "--repa-depth", "4"]
DATA_OUT = "results/gen/p256-data"
DATA_LONG = "results/gen/p256-data-long"  # E-P6: DiT-B pretraining continued to convergence
BX100 = "dit-B-v_cbr48_qam16_blind-5to5_repa0.5_ximagenet100500-500_s0"
BFT = "dit-B-v_cbr48_qam16_blind-5to5_repa0.5_ft_s0"
DATA256 = DIT256 + REPA + GEN_STEPS + ["--out-dir", DATA_OUT, "--extra-train", "data/imagenet100_500",
                                       "--extra-per-class", "500"]


def FT256(size: str) -> list[str]:
    """Fine-tune the extra-data model of this DiT size on Imagenette alone, to convergence."""
    src = f"{DATA_OUT}/dit-{size}-v_cbr48_qam16_blind-5to5_repa0.5_ximagenet100500-500_s0"
    # Checkpointing for DiT-S too (27 Nov): same results, about 17% slower, but a peak of 2.5 GB
    # instead of 5.8 GB, so nothing spills into system RAM and no allocator setting is needed
    # (expandable_segments crashed runs under WSL; a GC threshold cut the speed to a third).
    extra = (["--dit-size", "B"] if size == "B" else []) + ["--grad-checkpoint"]
    return DIT256 + REPA + GEN_STEPS + extra + ["--out-dir", DATA_OUT, "--init-from", src, "--tag", "ft",
                                               "--steps", "60000"]


RUNS256 = ["results/gen/p256-conv/dit-S-v_cbr48_qam16_blind-5to5_s0",
           "results/gen/p256-perc/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0",
           "results/gen/p256-perc/cnn_cbr48_qam16_blind-5to5_s0"]
STAGES.update({
    "dit256": [DIT256 + GEN_STEPS + t for t in TESTS],
    # Paired with dit256 on this GPU (19 Nov): its seed 1 (the 256 px seed spread, for the seed
    # rule and for judging any 256 px variant) and REPA as at 128 px (g-v3: weight 0.5, depth 4).
    "dit256-s1": [DIT256 + ["--seeds", "1"] + GEN_STEPS + t for t in TESTS],
    # Capped at 140k on 24 Nov, the plain DiT's budget (argparse keeps the last --steps).
    "dit256-repa": [DIT256 + ["--repa-weight", "0.5", "--repa-depth", "4"] + GEN_STEPS + ["--steps", "140000"] + t
                    for t in TESTS],
    # Plan of 26 Nov, lever L1: the converged REPA run's weights, then a decay phase (warmup-stable-
    # decay): peak 5e-5, half a cosine to 0 over 30k steps. Does annealing the LR add quality the
    # constant-LR run (plus EMA) left behind? Patience is off: the cosine schedule fixes the length.
    "dit256-repa-anneal": [P256 + ["--models", "dit", "--arms", "blind", "--qam", "16", "--out-dir", CONV256,
                                  "--repa-weight", "0.5", "--repa-depth", "4", "--init-from",
                                  f"{CONV256}/dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0", "--lr", "5e-5",
                                  "--lr-schedule", "cosine", "--steps", "30000", "--tag", "anneal",
                                  "--sanity-steps", "0"] + GEN_STEPS + t for t in TESTS],
    # E-P1 (plan of 26 Nov), the no-training part: the converged REPA receiver re-scored on the spread
    # set with guidance 1.5 / 2.0 (trained with 10% condition dropout) and 20 / 50 sampling steps.
    # The run is finished, so run_gen.py only evaluates (results under new --eval-suffix names).
    "repa-sweep": [DIT256 + ["--repa-weight", "0.5", "--repa-depth", "4"] + GEN_STEPS + ["--steps", "140000"]
                   + ["--eval-subset", "spread", "--eval-snrs", "-5", "0", "5", "--evaluate"] + extra
                   for extra in (["--eval-cfg-scale", "1.5", "--eval-suffix", "spread-cfg1p5"],
                                 ["--eval-cfg-scale", "2.0", "--eval-suffix", "spread-cfg2"],
                                 ["--sample-steps", "20", "--eval-suffix", "spread-s20"],
                                 ["--sample-steps", "50", "--eval-suffix", "spread-s50"])],
    # E-P1, second pass (27 Nov): guidance 1.5 won the first pass (2.0 worse at 0 / +5 dB) and 20 / 50
    # steps were worse than 10, so bracket the guidance scale and try fewer steps.
    "repa-sweep2": [DIT256 + ["--repa-weight", "0.5", "--repa-depth", "4"] + GEN_STEPS + ["--steps", "140000"]
                    + ["--eval-subset", "spread", "--eval-snrs", "-5", "0", "5", "--evaluate"] + extra
                    for extra in (["--eval-cfg-scale", "1.25", "--eval-suffix", "spread-cfg1p25"],
                                  ["--eval-cfg-scale", "1.75", "--eval-suffix", "spread-cfg1p75"],
                                  ["--sample-steps", "5", "--eval-suffix", "spread-s5"],
                                  ["--sample-steps", "5", "--eval-cfg-scale", "1.5", "--eval-suffix",
                                   "spread-s5-cfg1p5"])],
    # The guidance-1.5 receiver on the pre-registered metric list (as repa_final.sh did for guidance
    # 1.0 on 24 Nov): full dump on the same images and seeds, then semantic_metrics.py.
    "repa-cfg15-metrics": [
        ["scripts/gen_analysis/dump.py", "results/gen/dump/p256-repa-cfg15-full", "1000", "-5,0,5",
         f"{CONV256}/dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@1.5", "--base", "configs/gen/p256.yaml",
         "--keep", "1", "--samples", "0"],
        ["scripts/gen_analysis/semantic_metrics.py", "results/gen/dump/p256-repa-cfg15-full",
         "results/gen/analysis/p256-repa-cfg15/metrics",
         "repa15=dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@g1.5", "--snrs", "-5,0,5", "--batch", "16"]],
    # E-B3: the converged CNN's LPIPS stage, capped at 36k on 22 Nov, continued from its checkpoint to
    # the patience rule (cap 150k) in a separate folder, so the 36k result stays as it was.
    "cnn256-conv-ft-long": [["continue", f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0", CONVLONG],
                            *[CNN256_CONV_FT + ["--out-dir", CONVLONG, "--steps", "150000"] + t for t in TESTS]],
    # E-A2: the multi-draw posterior-sampler test on the converged REPA receiver (about 1-2 h).
    "posterior-repa": [["scripts/gen_analysis/posterior.py", f"{CONV256}/dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0",
                        "results/gen/analysis/posterior_repa.npz", "--n", "1000", "--k", "8", "--etas", "0,1"]],
    # E-P5 / E-P7: pretraining on ImageNet-100 (49.5k images after the Imagenette-name filter, from
    # scripts/gen_analysis/imagenet100_subset.py) plus Imagenette, then fine-tuning on Imagenette
    # (the 128 px recipe W1-F1: 100k + 20k steps there). DiT-B needs activation checkpointing on 8 GB.
    "dit256-x100": [DATA256 + ["--steps", "100000"] + TESTS[1]],
    "dit256-x100-ft": [FT256("S") + t for t in TESTS],
    # The finished fine-tune scored at the default sampler (guidance 1.5, E-P1); evaluation only.
    "x100ft-cfg15": [FT256("S") + TESTS[1] + ["--eval-cfg-scale", "1.5", "--eval-suffix", "spread-cfg1p5"]],
    "dit256b-x100": [DATA256 + ["--dit-size", "B", "--grad-checkpoint", "--steps", "80000"] + TESTS[1]],
    "dit256b-x100-ft": [FT256("B") + t for t in TESTS],
    # 1 Dec (gates D and M passed: extra data, DiT-B). The DiT-B fine-tune (best at 8k, converged by
    # patience at 24k: DiT-B overfits Imagenette's 9.5k images quickly) is the best receiver so far:
    # score it at the default sampler and on the pre-registered metric list (guidance 1.0 and 1.5).
    "bft-cfg15": [FT256("B") + TESTS[1] + ["--eval-cfg-scale", "1.5", "--eval-suffix", "spread-cfg1p5"]],
    "bft-metrics": [
        ["scripts/gen_analysis/dump.py", "results/gen/dump/p256-bft-full", "1000", "-5,0,5",
         f"{DATA_OUT}/{BFT}", f"{DATA_OUT}/{BFT}@1.5", "--base", "configs/gen/p256.yaml", "--keep", "1",
         "--samples", "0"],
        ["scripts/gen_analysis/semantic_metrics.py", "results/gen/dump/p256-bft-full",
         "results/gen/analysis/p256-bft/metrics", f"bft={BFT}", f"bft15={BFT}@g1.5", "--snrs", "-5,0,5",
         "--batch", "16"]],
    # E-P6: DiT-B's pretraining was still improving at its 80k cap (validation loss -0.7% over the
    # last 10k), so continue it to the patience rule (cap 200k) in its own folder, then fine-tune
    # briefly on Imagenette (the first fine-tune's best was at 8k).
    "dit256b-x100-long": [["continue", f"{DATA_OUT}/{BX100}", DATA_LONG],
                          DATA256 + ["--dit-size", "B", "--grad-checkpoint", "--steps", "200000",
                                     "--out-dir", DATA_LONG] + TESTS[1]],
    "dit256b-x100-long-ft": [DIT256 + REPA + GEN_STEPS + ["--dit-size", "B", "--grad-checkpoint", "--out-dir",
                                                          DATA_LONG, "--init-from", f"{DATA_LONG}/{BX100}",
                                                          "--tag", "ft", "--steps", "30000"] + t
                             for t in TESTS + [TESTS[1] + ["--eval-cfg-scale", "1.5",
                                                           "--eval-suffix", "spread-cfg1p5"]]],
    # Gate L (1 Dec): of the E-P3 screens only HASTE (REPA off for the last third) beat the 60k
    # baseline, by about +0.13 dB PSNR and -0.007 LPIPS at every SNR; too little for a from-scratch
    # DiT-B. Its cheap form on the final receiver: the same fine-tune with REPA off throughout
    # (--repa-stop 1), paired against dit256b-x100-long-ft on the test sets.
    "dit256b-x100-long-ft-haste": [DIT256 + REPA + GEN_STEPS + ["--dit-size", "B", "--grad-checkpoint", "--out-dir",
                                                                DATA_LONG, "--init-from", f"{DATA_LONG}/{BX100}",
                                                                "--tag", "ft", "--steps", "30000", "--repa-stop", "1"] + t
                                   for t in TESTS + [TESTS[1] + ["--eval-cfg-scale", "1.5",
                                                                 "--eval-suffix", "spread-cfg1p5"]]],
    # E-A2 on the headline DiT-B (2 Dec): the Kaggle run (e-a2-bft) was cancelled at 10 of 12
    # settings and lost its per-image arrays; only the setting the paper pairs with the CNN is redone
    # (guidance 1.0, eta 0, K = 8, with the perception-distortion blends).
    "posterior-bft": [["scripts/gen_analysis/posterior.py", f"{DATA_OUT}/{BFT}", "results/gen/analysis/posterior_bft_g1.npz",
                       "--n", "1000", "--k", "8", "--etas", "0", "--cfgs", "1", "--pd"]],
    # The rest of the pre-registered list (LPIPS-VGG, MS-SSIM, KID, CMMD) for the headline pair, on
    # the full dumps already here (the dev PC's CPU took about 45 min per set and lost runs to reboots).
    "extra-metrics-bft": [
        ["scripts/gen_analysis/extra_metrics.py", "features", "results/gen/analysis/extra-metrics",
         "results/gen/dump/p256-bft-full/_original.npz",
         *[f"{k}__{s}=results/gen/dump/{d}/{r}__{s}.npz" for s in ("-5", "0", "5")
           for k, d, r in (("dit15", "p256-bft-full", f"{BFT}@g1.5"),
                           ("cnn", "p256-conv-full", "cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0"))],
         "--batch", "25"],
        ["scripts/gen_analysis/extra_metrics.py", "report", "results/gen/analysis/extra-metrics", "dit15", "cnn"]],
    # E-A3 part 2 (C4): the channel-consistency check on the headline receiver (guidance 1.5, 4 draws).
    "consistency-bft": [["scripts/gen_analysis/consistency.py", f"{DATA_OUT}/{BFT}",
                         "results/gen/analysis/consistency_bft.npz", "--n", "1000", "--draws", "4", "--cfg", "1.5"]],
    # E-A5 (C1): out of distribution. CLIC 2020 professional-valid (41) and DIV2K-valid (100; Kodak's
    # host refuses scripted downloads), preprocessed as the training
    # data, for the headline DiT-B (1.5), the CNN and the Imagenette-only DiT-S REPA (1.5); then the
    # full metric list. Small sets: per-image metrics only (no set-level FID/KID claims).
    "ood-bft": [["scripts/gen_analysis/ood.py", "fetch"]] + [
        step for ds in ("clic", "div2k") for step in (
            ["scripts/gen_analysis/ood.py", "dump", f"results/gen/dump/ood-{ds}", ds, f"{DATA_OUT}/{BFT}@1.5",
             f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0", f"{CONV256}/dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@1.5"],
            ["scripts/gen_analysis/semantic_metrics.py", f"results/gen/dump/ood-{ds}", f"results/gen/analysis/ood-{ds}/metrics",
             f"dit15={BFT}@g1.5", "cnn=cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0",
             "repa15=dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@g1.5", "--snrs", "-5,0,5", "--batch", "16"],
            ["scripts/gen_analysis/extra_metrics.py", "features", f"results/gen/analysis/ood-{ds}/extra",
             f"results/gen/dump/ood-{ds}/_original.npz",
             *[f"{k}__{s}=results/gen/dump/ood-{ds}/{r}__{s}.npz" for s in ("-5", "0", "5")
               for k, r in (("dit15", f"{BFT}@g1.5"), ("cnn", "cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0"),
                            ("repa15", "dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@g1.5"))]])],
    # E-A6: the runtime table (receiver time per image vs sampling steps, batch 1 and 50, this GPU).
    "runtime": [["scripts/gen_analysis/runtime.py", "results/gen/analysis/runtime_5060.json",
                 f"{DATA_OUT}/{BFT}@1.5", f"{DATA_OUT}/{BFT}", f"{CONV256}/dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@1.5",
                 f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0"]],
    # E-A4 (C5): erase part of one stream at the receiver (zero / noise fill), DiT-B (1.5) vs the CNN.
    "erasure-bft": [["scripts/gen_analysis/erasure.py", "results/gen/analysis/erasure_bft.npz", f"{DATA_OUT}/{BFT}@1.5",
                     f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0", "--n", "500", "--snrs", "0,-5,5"]],
    # E-B5 (3 Dec): DiffCom's receiver on the CNN's channel for 100 Imagenette spread images, moved
    # here from Kaggle (diffcom_rx.py: OpenAI's ImageNet prior, told the SNR; the prior has seen these
    # images, so DIV2K / CLIC on Kaggle are the clean comparison).
    "diffcom-spread": [["scripts/gen_analysis/diffcom_rx.py", f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0",
                        "results/gen/dump/diffcom-spread100", "spread", "--n", "100", "--snrs", "-5,0,5"]],
    # E-B5 metrics (3 Dec): the full per-image list on DiffCom's 100 images, paired with the CNN (the
    # reconstructions DiffCom started from) and DiT-B (1.5) cut from its full dump; then paired tables.
    "diffcom-metrics": [
        ["scripts/gen_analysis/pair_dump.py", "results/gen/dump/diffcom-spread100-paired",
         "results/gen/dump/p256-bft-full/_original.npz", "results/gen/dump/diffcom-spread100/diffcom__0.npz",
         *[f"{k}__{s}=results/gen/dump/{p}__{s}.npz" for s in ("-5", "0", "5")
           for k, p in (("diffcom", "diffcom-spread100/diffcom"), ("cnn", "diffcom-spread100/cnn"),
                        ("dit15", f"p256-bft-full/{BFT}@g1.5"))]],
        ["scripts/gen_analysis/semantic_metrics.py", "results/gen/dump/diffcom-spread100-paired",
         "results/gen/analysis/diffcom-spread100/metrics", "dit15=dit15", "cnn=cnn", "diffcom=diffcom",
         "--snrs", "-5,0,5", "--batch", "16"],
        ["scripts/gen_analysis/extra_metrics.py", "features", "results/gen/analysis/diffcom-spread100/extra",
         "results/gen/dump/diffcom-spread100-paired/_original.npz",
         *[f"{k}__{s}=results/gen/dump/diffcom-spread100-paired/{k}__{s}.npz" for s in ("-5", "0", "5")
           for k in ("dit15", "cnn", "diffcom")]],
        *[["scripts/gen_analysis/ood_report.py", "results/gen/analysis/diffcom-spread100",
           f"results/gen/analysis/diffcom-spread100/report_{a}_vs_{b}.md", a, b]
          for a, b in (("dit15", "diffcom"), ("diffcom", "cnn"))]],
    # E-B5 out of distribution (3 Dec): DiffCom on CLIC (41) and DIV2K-val (100), moved from Kaggle
    # (98 s per image here), then the same per-image list against the CNN and DiT-B (1.5) of ood-bft.
    **{f"diffcom-{ds}": [
        ["scripts/gen_analysis/diffcom_rx.py", f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0",
         f"results/gen/dump/diffcom-{ds}", ds, "--n", "100", "--snrs", "-5,0,5"],
        ["scripts/gen_analysis/pair_dump.py", f"results/gen/dump/diffcom-{ds}-paired",
         f"results/gen/dump/ood-{ds}/_original.npz", f"results/gen/dump/diffcom-{ds}/diffcom__0.npz",
         *[f"{k}__{s}=results/gen/dump/{p}__{s}.npz" for s in ("-5", "0", "5")
           for k, p in (("diffcom", f"diffcom-{ds}/diffcom"), ("cnn", f"diffcom-{ds}/cnn"),
                        ("dit15", f"ood-{ds}/{BFT}@g1.5"))]],
        ["scripts/gen_analysis/semantic_metrics.py", f"results/gen/dump/diffcom-{ds}-paired",
         f"results/gen/analysis/diffcom-{ds}/metrics", "dit15=dit15", "cnn=cnn", "diffcom=diffcom",
         "--snrs", "-5,0,5", "--batch", "16"],
        ["scripts/gen_analysis/extra_metrics.py", "features", f"results/gen/analysis/diffcom-{ds}/extra",
         f"results/gen/dump/diffcom-{ds}-paired/_original.npz",
         *[f"{k}__{s}=results/gen/dump/diffcom-{ds}-paired/{k}__{s}.npz" for s in ("-5", "0", "5")
           for k in ("dit15", "cnn", "diffcom")]],
        *[["scripts/gen_analysis/ood_report.py", f"results/gen/analysis/diffcom-{ds}",
           f"results/gen/analysis/diffcom-{ds}/report_{a}_vs_{b}.md", a, b]
          for a, b in (("dit15", "diffcom"), ("diffcom", "cnn"))]]
       for ds in ("clic", "div2k", "imagenetval100")},
    # Plan 5.4, T1 (4 Dec): DiT-JSCC's test set. DiffPIR's ImageNet-val 100 (DiffCom and DiT-JSCC publish
    # no list; prepared by imagenet_val100.py into data/ood/imagenetval100); DiT-B (1.5), the CNN and the
    # Imagenette-only DiT-S REPA (1.5), then DiffCom and the paired reports, on all 100 and on the
    # images whose files DiT-B never trained on (clean_pos.npz; 13 are in its pretraining subset).
    "t1-imagenetval": [["scripts/gen_analysis/ood.py", "dump", "results/gen/dump/ood-imagenetval100", "imagenetval100",
                        f"{DATA_OUT}/{BFT}@1.5", f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0",
                        f"{CONV256}/dit-S-v_cbr48_qam16_blind-5to5_repa0.5_s0@1.5"]],
    # Plan 5.4 (3 Dec, after the DiT-JSCC finding). T7: the headline DiT-B's quality at 5 / 20 / 50
    # sampling steps (10 is the default and scored already), spread set, guidance 1.5; the times per
    # step count are in runtime_5060.json.
    "bft-steps": [FT256("B") + TESTS[1] + ["--sample-steps", "5", "20", "50", "--eval-cfg-scale", "1.5",
                                           "--eval-suffix", "spread-cfg1p5-steps"]],
    # T2b: the cost of the constellation at DiT-B scale. The headline model fine-tuned on Imagenette
    # with analog symbols (no 16-QAM snap), as long as its own fine-tune took (best 8k, patience at
    # 24k); initialised from the 16-QAM weights, so it is labelled as such in the tables.
    "bft-analog": [[a for a in FT256("B")[:-8] if a not in ("--qam", "16")] + ["--out-dir", DATA_OUT, "--init-from", f"{DATA_OUT}/{BFT}",
                   "--tag", "ft-analog", "--steps", "30000"] + t
                   for t in (TESTS[1] + ["--eval-cfg-scale", "1.5", "--eval-suffix", "spread-cfg1p5"], TESTS[1])],
    # T3: the cost of SNR-agnosticism. A 0 dB specialist fine-tuned from the headline model (DiT-JSCC
    # trains one model per SNR), paired with it at 0 dB.
    "bft-spec0": [FT256("B")[:-8] + ["--out-dir", DATA_OUT, "--init-from", f"{DATA_OUT}/{BFT}", "--snr-range", "0", "0",
                                    "--tag", "ft-spec0", "--steps", "30000"] + t
                  for t in (TESTS[1] + ["--eval-cfg-scale", "1.5", "--eval-suffix", "spread-cfg1p5"], TESTS[1])],
    # C5, second part: the posterior spread from -10 to +10 dB, the receiver never told the SNR.
    "posterior-snr-bft": [["scripts/gen_analysis/posterior.py", f"{DATA_OUT}/{BFT}", "results/gen/analysis/posterior_bft_snr.npz",
                           "--n", "500", "--k", "4", "--snrs", "-10,-7.5,-5,-2.5,0,2.5,5,7.5,10", "--etas", "0",
                           "--cfgs", "1.5"]],
    "cnn256": [CNN256 + ["--steps", "40000"] + TESTS[1]],
    "cnn256-ft": [CNN256_FT + t for t in TESTS],
    # Reconstructions for the analysis suite (scripts/gen_analysis/specs/p256.json): the same 1,000
    # class-spread test images, channel and sampling seeds as the eval-spread scores, on this GPU.
    "dump256": [["scripts/gen_analysis/dump.py", "results/gen/dump/p256", "1000", "-5,0,5", *RUNS256,
                 "--base", "configs/gen/p256.yaml"]],
    "cnn256-conv": [["continue", CNN256_SRC, CONV256], CNN256_CONV + TESTS[1]],
    "cnn256-conv-ft": [CNN256_CONV_FT + t for t in TESTS],
    # A separate folder: the converged CNNs have the same run names as the 40k-step ones.
    "dump256-conv": [["scripts/gen_analysis/dump.py", "results/gen/dump/p256-conv", "1000", "-5,0,5",
                      RUNS256[0], f"{CONV256}/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0",
                      f"{CONV256}/cnn_cbr48_qam16_blind-5to5_s0", "--base", "configs/gen/p256.yaml"]],
})


def continue_run(src: str, out_dir: str) -> None:
    """Copy a finished run into out_dir without its history.json and test results, so run_gen.py
    resumes it from checkpoint.pt (step, optimiser and validation history) under a new step cap."""
    import shutil

    dst = R / out_dir / Path(src).name
    if (dst / "history.json").exists() or (dst / "checkpoint.pt").exists():
        print(f"{dst} already set up; skipped")
        return
    shutil.copytree(R / src, dst, ignore=shutil.ignore_patterns("history.json", "eval*"))
    print(f"copied {src} -> {dst}")


def check() -> None:
    import torch

    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: install a CUDA build of PyTorch (see the docstring)")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list()
    print(f"GPU {name}, compute capability {cap}, memory {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    if f"sm_{cap[0]}{cap[1]}" not in arch:
        raise SystemExit(f"this PyTorch build has no kernels for sm_{cap[0]}{cap[1]} (has {arch}); "
                         "install the cu128 build (see the docstring)")
    x = torch.randn(256, 256, device="cuda")
    assert torch.isfinite(x @ x).all()
    print("environment OK")


# T1, continued: the DiffCom stage for imagenetval100 and the reports on the clean subset.
STAGES["t1-imagenetval"] += STAGES.pop("diffcom-imagenetval100") + [
    ["scripts/gen_analysis/ood_report.py", "results/gen/analysis/diffcom-imagenetval100",
     f"results/gen/analysis/diffcom-imagenetval100/report_{a}_vs_{b}_clean.md", a, b,
     "--subset", "results/gen/analysis/diffcom-imagenetval100/clean_pos.npz"]
    for a, b in (("dit15", "diffcom"), ("diffcom", "cnn"), ("dit15", "cnn"))] + [
    ["scripts/gen_analysis/ood_report.py", "results/gen/analysis/diffcom-imagenetval100",
     "results/gen/analysis/diffcom-imagenetval100/report_dit15_vs_cnn.md", "dit15", "cnn"]]


def main() -> None:
    args = sys.argv[1:]
    check()
    if "--check" in args:
        return
    names = args
    if not names:
        raise SystemExit(f"name the stages to run (month plan, section 6, says which); choose from {list(STAGES)}")
    bad = [n for n in names if n not in STAGES]
    if bad:
        raise SystemExit(f"unknown stages {bad}; choose from {list(STAGES)}")
    for n in names:
        for plan in STAGES[n]:
            t0 = time.time()
            if plan[0] == "continue":
                continue_run(*plan[1:])
                continue
            cmd = plan if plan[0].endswith(".py") else ["scripts/run_gen.py", *plan]  # a script, or a run_gen plan
            print(f"\n=== {n}: {' '.join(cmd)}", flush=True)
            env = None  # the metric packages live outside the training environment (semantic_metrics.py)
            if cmd[0].endswith(("semantic_metrics.py", "extra_metrics.py")):
                env = {**os.environ, "PYTHONPATH": os.path.expanduser("~/evalpkgs"), "PYTHONUNBUFFERED": "1"}
            subprocess.run([sys.executable, *cmd], cwd=R, check=True, env=env)
            print(f"=== {n} step done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    print(f"\nall done: copy {OUT}/ back to the development PC")


if __name__ == "__main__":
    main()

