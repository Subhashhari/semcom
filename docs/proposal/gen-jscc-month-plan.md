# Generative JSCC: status guide and plan to the 11 Dec 2026 experiment freeze

The single place to find where the generative JSCC work stands, what is running, what comes next
and why. It is meant to let anyone (or any later session) pick up the work without the
conversation that produced it.

- **Last rewritten 26 Nov 2026; status updated 1 Dec.** Experiments aim to finish by **11 Dec**; the date is a target, not a cut-off (user, 2 Dec):
  it moves for an experiment that is crucial to the paper's claims, never for a marginal one.
- Section 8 (Log) is the dated record of every result. Add a row there for every finished
  experiment, and update sections 1 and 5.2 when something changes.
- The review of 16 Nov, the status of 20 Nov and the superseded weekly plans are kept unedited
  in [gen-jscc-month-plan-history.md](gen-jscc-month-plan-history.md).
- The literature behind the 26 Nov decisions is in `reports/DiT JSCC path to paper.md` and
  `research_notes/` (local only, not committed).

## 1. Status at a glance (3 Dec)

**Where the work stands.** The headline receiver is final: a blind 16-QAM DiT-B with REPA,
pretrained on an ImageNet-100 subset plus Imagenette and fine-tuned on Imagenette, sampled with
guidance 1.5 (3.1). E-P6 (its pretraining continued to convergence) was better by less than the
replacement rule, so it is a footnote. **C1 is complete:** against the converged CNN (36k LPIPS
stage) at the same 4,096 symbols per 256 px image, it wins every perceptual and realism metric and
every meaning metric but detection (DETR F1 ties) of the pre-registered list (6.2), clear on both halves of the test images, on 708 held-out
test images and out of distribution (DIV2K, CLIC); the CNN keeps PSNR (1.5 to 2.4 dB) and MS-SSIM.
**The external generative baseline (E-B5) is in:** DiffCom's posterior-sampling receiver on the
CNN's own channel; on 100 Imagenette images DiT-B beats it on every perceptual, realism and meaning
metric except some ties (LPIPS-Alex/VGG, DISTS, DreamSim, CLIP-IQA, BRISQUE, ConvNeXt agreement at
every SNR; CLIP similarity at -5 / 0 dB; caption similarity at -5 dB only), ties or wins MS-SSIM, and loses PSNR by 1.1-1.2 dB, at about 500x less
receiver time (log, 3 Dec). DIV2K and CLIC follow on the 5060. C2 (no SNR knowledge needed at either end) is complete; C3
(posterior, under-dispersed sampler), C4 (failure counts, draw-disagreement detector, conformal
accept rule) and C5 (stream erasure, spread vs SNR) have their numbers. The CNN is not trained
further (user, 3 Dec): the paper reports it at 36k.

**The paper's headline (user, 26 Nov) is the perceptual result:** a constellation-constrained
diffusion receiver that beats a learned JSCC on most perceptual and semantic metrics. The SNR study
is the second, supporting result.

**Best receiver: DiT-B, extra data, fine-tuned, guidance 1.5.** Spread set at -5 / 0 / +5 dB: FID
60.4 / 37.6 / 30.2 (CNN 129.2 / 59.3 / 42.9), LPIPS 0.308 / 0.210 / 0.167, DINOv2 0.535 / 0.729 /
0.803, top-1 67.7 / 96.1 / 99.1%, PSNR 16.97 / 19.37 / 20.79 dB (CNN 18.46 / 21.29 / 22.79).

**Running now (3 Dec, 17:00 UTC)**

| Where | What | Plan ID | Expected |
|---|---|---|---|
| RTX 5060, tmux `q2` (`~/queue3.sh`, log `~/queue2.log`) | `diffcom-clic` (41 images x 3 SNRs), then `diffcom-div2k` (100 x 3), each followed by the per-image metric list and paired reports against the CNN and DiT-B (1.5), `results/gen/analysis/diffcom-{clic,div2k}/report_*.md`. Moved from Kaggle: 98 s per image here | E-B5 | CLIC about 3.5 h (3 Dec 20:30 UTC), DIV2K about 8.5 h more (4 Dec 05:00 UTC). The queue is then empty |
| RTX 5060, tmux `wd` (`~/watchdog.sh`) | Relaunches `q2`; kills a stage silent for 90 min; restarts a stage whose speed collapses (GPU memory spilling, 7.2), which does not count towards the 20-failure cap | | |
| Kaggle, reset 5 Dec 00:05 UTC | `e-a7-analog-3` (own), `e-a1-told-2` (subhashhhh); the DiffCom jobs were skipped (run on the 5060); venkat96r and venkatrrr are free | E-A7, E-A1 | 5-6 Dec |
| Development PC | `kaggle_queue.py --watch` (pushes at the reset; dies on a PC reboot and must be restarted); session alert monitor | | |

**Next decisions**

| When | Decision | Input |
|---|---|---|
| 4 Dec morning | E-B5 out of distribution: DiffCom vs DiT-B on DIV2K and CLIC, where the prior has not seen the images; then what the 5060 runs next | `diffcom-clic`, `diffcom-div2k` |
| 6 Dec | E-A7 (cost of the constellation) and E-A1 (told vs blind REPA), paired | `e-a7-analog-3`, `e-a1-told-2` |
| 11 Dec | Target freeze (soft: extended only for crucial experiments) | |

## 2. The system

- **Data:** Imagenette (10 ImageNet classes; 9,469 training images; 3,425 test images, scored on
  the 1,000-image class-spread set), 256 px.
- **Transmitter:**
  - semantic branch: frozen DINOv2 ViT-B/14 patch features (224 px input, 16 x 16 grid) into a
    small conv encoder, 8 channels = 1,024 symbols;
  - detail branch: four stride-2 convolutions on the pixels, 24 channels = 3,072 symbols;
  - each branch is power-normalised, then snapped to 16-QAM by a soft-to-hard quantiser
    (DeepJSCC-Q style; inverse temperature 5, fixed; usage regulariser 0.05);
  - 4,096 symbols per image, bandwidth ratio 1/48; SNR measured against the energy actually sent.
- **Channel:** AWGN, SNR uniform over -5 to 5 dB in training; block Rayleigh (one fade per image,
  equalised with known h) in study A.
- **Receiver:**
  - DiT-S/2 (12 blocks, width 384, 34.9M) in the SD-VAE (ft-EMA) latent, 32 x 32 x 4;
  - semantic symbols are fused into blocks 1-3 and detail symbols into blocks 4-6;
  - v-prediction, 10 DDIM steps, no guidance;
  - **blind**: the SNR slot is a constant.
- **Training:** REPA (block 4 aligned to DINOv2, weight 0.5, training only), AdamW 1e-4, batch 64,
  EMA 0.9999, patience stop (122k steps, 38 GPU-h on the 5060). Rebuild time 0.07 s per image.
- **Baselines:**
  - **CNN:** the repo's deep JSCC with the same symbols, 16-QAM and blindness; 140k pixel-loss steps
    plus 36k LPIPS steps (69 GPU-h);
  - **separation:** AVIF + LDPC + QPSK/16/64-QAM, the best scheme per SNR, plus the 16-QAM
    capacity bound.

## 3. Results so far

### 3.1 Headline: the DiT-B receiver (extra data, guidance 1.5) against the converged CNN (1 Dec)

Ours / CNN, spread set (1,000 images), same images and channel noise for both. LPIPS-VGG,
MS-SSIM, KID and CMMD from the pre-registered list (6.2) are still to compute. Every score below
but PSNR is a clear win for ours (paired bootstrap 95% interval excluding 0 on both halves of the
images); detection and the caption-text score tie. Report:
`results/gen/analysis/p256-bft-cfg15/report` (guidance 1.0: `p256-bft/report`, where DISTS,
ImageNet top-1 agreement and CLIP zero-shot tie).

| Score (better) | -5 dB | 0 dB | +5 dB |
|---|---|---|---|
| FID, 1,000 images (lower) | **60.4** / 129.2 | **37.6** / 59.3 | **30.2** / 42.9 |
| DreamSim (lower) | **0.256** / 0.432 | **0.155** / 0.234 | **0.118** / 0.172 |
| DISTS (lower) | **0.213** / 0.266 | **0.170** / 0.200 | **0.149** / 0.172 |
| LPIPS-Alex (lower) | **0.308** / 0.402 | **0.210** / 0.288 | **0.167** / 0.246 |
| CLIP similarity (higher) | **0.749** / 0.623 | **0.811** / 0.729 | **0.845** / 0.785 |
| Caption similarity (higher) | **0.793** / 0.657 | **0.843** / 0.782 | **0.866** / 0.826 |
| ConvNeXt probability of the right class (higher) | **0.58** / 0.24 | **0.67** / 0.47 | **0.70** / 0.57 |
| PSNR, dB (higher) | 16.97 / **18.46** | 19.37 / **21.29** | 20.80 / **22.79** |

### 3.1b The DiT-S REPA receiver (24 Nov, guidance 1.0) against the converged CNN

The fallback receiver; every analysis exists for it. Spread set (1,000 images), same images and
channel noise for both. "Clear" means a paired bootstrap 95% interval that excludes 0 on both
halves of the images. Report: `results/gen/analysis/p256-repa-final/report`.

| Score (better) | -5 dB | 0 dB | +5 dB | Clear winner |
|---|---|---|---|---|
| CLIP-IQA realism (higher) | **0.80** / 0.32 | **0.82** / 0.43 | **0.83** / 0.46 | ours, all three |
| FID, set level, 1,000 images (lower) | **88.5** / 129.2 | **53.7** / 59.3 | 43.8 / **42.9** | ours at -5 / 0 dB |
| DreamSim (lower) | **0.334** / 0.432 | **0.211** / 0.234 | **0.162** / 0.172 | ours, all three |
| LPIPS-Alex (lower) | **0.363** / 0.402 | **0.258** / 0.288 | **0.207** / 0.246 | ours |
| Caption similarity (higher) | **0.744** / 0.657 | **0.812** / 0.782 | **0.841** / 0.826 | ours, all three |
| CLIP similarity (higher) | **0.705** / 0.623 | **0.766** / 0.729 | **0.801** / 0.785 | ours, all three |
| ConvNeXt probability of the right class, % (higher) | **46** / 23 | **62** / 47 | **66** / 57 | ours, all three |
| DINOv2 similarity (higher; circular for REPA) | **0.431** / 0.297 | **0.635** / 0.604 | **0.728** / 0.720 | ours at -5 / 0; tie at +5 |
| Retrieval top-1 among 1,000, % (higher) | **48.4** / 25.4 | **86.0** / 82.6 | **95.9** / 94.1 | tie at 0 / +5 |
| PSNR, dB (higher) | 16.89 / **18.46** | 19.38 / **21.29** | 20.70 / **22.79** | CNN, all three |

Cells are ours / CNN, with the better value in bold.

**The same receiver with guidance (27 Nov, E-P1; no retraining).** Same images and noise, 10
DDIM steps; guidance 1.0 (above) / 1.25 / 1.5 / 1.75, and the CNN:

| Score | -5 dB | 0 dB | +5 dB | CNN at +5 dB |
|---|---|---|---|---|
| FID | 88.5 / 77.3 / **70.9** / 69.1 | 53.7 / 46.1 / **43.0** / 42.9 | 43.8 / 36.7 / **34.3** / 34.8 | 42.9 |
| LPIPS-Alex | 0.363 / 0.333 / **0.319** / 0.316 | 0.258 / 0.231 / **0.223** / 0.228 | 0.207 / 0.184 / **0.180** / 0.189 | 0.246 |
| DINOv2 | 0.431 / 0.466 / **0.481** / 0.486 | 0.635 / 0.672 / **0.685** / 0.685 | 0.728 / 0.760 / **0.770** / 0.769 | 0.720 |
| Retrieval top-1, % | 48.4 / 57.6 / **60.6** / 61.2 | 86.0 / 91.4 / **92.2** / 91.7 | 95.9 / 96.4 / **97.3** / 97.5 | 94.1 |
| PSNR, dB | 16.89 / 16.93 / **16.74** / 16.46 | 19.38 / 19.36 / **19.06** / 18.69 | 20.70 / 20.66 / **20.34** / 19.96 | 22.79 |

- Guidance 1.25 improves every score at no PSNR cost; 1.5 is the perceptual optimum (1.75 and
  2.0 add nothing and cost PSNR). 20 and 50 steps are worse than 10 on every score; 5 steps gain
  0.5 dB PSNR and lose on every perceptual score.
- The full pre-registered list at guidance 1.5 (`repa-cfg15-metrics`) is queued on the 5060.

**Against us, and to be reported:**
- DISTS favours the CNN at 0 and +5 dB (0.206 vs 0.200 at 0 dB), and so does CLIP's score
  against the original's caption text.
- LPIPS-VGG favoured the CNN for the plain DiT and has not been measured for REPA.
- The object detector and CLIP zero-shot class tie at 0 and +5 dB.

**Weak points a reviewer will attack:**
- REPA was adopted after the pre-registered test B failed (22 Nov).
- The CNN's LPIPS stage was capped at 36k steps while still improving.
- DINOv2 scores are partly circular for REPA.
- One seed; Imagenette only; no out-of-distribution test.
- FID on 1,000 images is biased.

### 3.2 Study A: does the receiver need the SNR? (complete; plain DiT, 16-QAM, 0 to 20 dB, Kaggle)

- **Told minus blind:**
  - AWGN: PSNR -0.13 / -0.11 / -0.06 / -0.04 / -0.02 dB at 0 / 5 / 10 / 15 / 20 dB. Told is
    never better; the largest upper bound is +0.009 dB.
  - Rayleigh: -0.03 to -0.04 dB, top-1 within 1 pt.
- **Estimated SNR:** a told receiver given an energy-based estimate equals the true-SNR one (within
  0.02 dB up to 15 dB). M2M4 costs 0.2 to 0.25 dB (AWGN) and 0.2 to 0.5 dB (Rayleigh).
- **Gain error, worst case over +-1 dB:** blind 0.41 dB, told 0.14 dB (AWGN); blind 0.47 dB,
  told 0.13 dB (Rayleigh). Too much amplitude hurts the blind receiver; too little hurts the told
  one.
- **Verdict (Gate A, 22 Nov):** "the receiver needs no noise-level knowledge, given gain
  tracking"; being told the SNR buys robustness to gain error, not information.
- **Specialists:** a 0 dB specialist beats the blind 0-20 dB model at 0 dB by 0.86 dB and 20.6
  pts top-1 (still 0.81 dB after 50k more steps), so one model for all SNRs costs something at the
  bottom of the range. A 20 dB specialist overfits and loses everywhere.
- **Fading cost** (blind Rayleigh minus blind AWGN, same average SNR):
  - PSNR -1.1 / -1.3 / -0.8 / -0.5 / -0.2 dB;
  - top-1 -14 / -20 / -9 / -4 / -1 pts.

### 3.3 Against separation

- **AWGN, top-1 %** (ours / classical, at -5 / 0 / 5 / 10 dB): 48.4 / 0.1, 86.0 / 47.8,
  95.9 / 86.8, 97.8 / 97.3.
- **AWGN, PSNR:** classical is 3 to 6 dB sharper whenever it decodes, at 0 to 10 dB.
- **Rayleigh, top-1 %** (ours / best practical code / perfect code, at 0 / 5 / 10 / 15 / 20 dB):

  | | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
  |---|---|---|---|---|---|
  | Ours | 43 | 72 | 88 | 94 | 98 |
  | Best practical code | 18 | 38 | 68 | 80 | 87 |
  | Perfect code | 14 | 49 | 72 | 83 | 91 |

  Ours is ahead by 7 to 34 pts. Separation must pick its rate without knowing the fade.
- **Rayleigh, PSNR:** separation wins only from 5 dB up, by 1 to 4 dB.

### 3.4 What limits quality now

**It isn't resolution or the latent space.** The 256 px SD-VAE round trip reaches DINOv2 0.96
and 25.9 dB. The REPA receiver saturates far below that as the channel gets cleaner:

| | +5 dB | +7.5 dB | +10 dB |
|---|---|---|---|
| DINOv2 similarity | 0.728 | 0.750 | 0.763 |
| PSNR (dB) | 20.7 | 21.0 | 21.2 |

**The limit is what 4,096 symbols, a 35M model and 9.5k training images carry.** So data and
model size are the levers (E-P5, E-P7), not 320, 384 or 512 px.

## 4. Paper position and claims

### 4.1 Claims

| # | Claim | Have | Still needed by 11 Dec |
|---|---|---|---|
| C1 (headline) | A constellation-constrained (16-QAM) diffusion receiver beats a converged learned JSCC on most perceptual and semantic metrics, costs little against the same receiver with analog symbols, and degrades gracefully where digital separation falls off a cliff | In-distribution vs the CNN; separation curves | E-A7 (analog cost), E-A5 (Kodak/CLIC), the pre-registered metric list (6.2), better margins at +5 dB (E-P5/E-P7) |
| C2 | It needs no SNR at either end; it needs gain tracking, and being told the SNR buys robustness to gain error, not quality | Complete on the plain DiT | Optional: REPA bridge (E-A1) |
| C3 | Its PSNR loss is the price of realism: it behaves like a posterior sampler, and the receiver alone can move along the perception-distortion curve from one transmitted signal | none | E-A2 |
| C4 | Its failures are rarer than the CNN's but mostly sharp (confident); they can be counted, and disagreement between a few draws from the same signal flags them (with split-conformal acceptance), while a channel-consistency check does not (2 Dec) | Qualitative; draw disagreement fails (AUROC 0.38-0.48, plain DiT) | E-A3 |
| C5 (optional) | Mechanism: the semantic stream carries meaning, the detail stream fidelity; the posterior spread tracks the SNR without being told it | none | E-A4 |

### 4.2 Novelty (re-checked 26 Nov against fetched paper text)

**Still open:**
- No paper combines constellation-constrained (QAM) symbols with a diffusion receiver that
  generates the image and no SNR at either end.
- Every diffusion JSCC paper read sends analog symbols. SemQAM (arXiv 2610.29643) is QAM-native
  but uses a GAN/VQ decoder.
- No paper tests an estimated SNR or a receiver gain error.

**Taken:**
- **One diffusion model over a range of SNRs:** DiffJSCC, FlowSem, OSD-JSCC, all given the SNR.
- **A blind CNN JSCC:** CBJSCC (Sensors 2024, Section 4.4) and SIJSCC compare SNR at both ends,
  at the decoder only and at neither, and conclude it "does not significantly improve the
  performance". Both are analog, AWGN-only, PSNR-only, and feed the true SNR; they are probably
  two versions of one work.
- **Specialist vs wide-range training for a CNN:** CBJSCC Section 4.5. Any "cost of universality"
  claim must be limited to generative receivers.

**The architecture** is a scaled-down DiT-JSCC (arXiv 2601.03112). DiT-JSCC:
- trains one model per SNR;
- tests on 100 ImageNet-val images;
- reports no PSNR table, no Kodak/CLIC, no multi-draw or uncertainty analysis, and no latency.

C3 to C5 and the Kodak/CLIC test are where this work can say more.

**Not yet read:** CD3M, DCDDM, PODD, DiffMoECom, the DeepJSCC-Q journal version, IEEE-only
ICC/GLOBECOM 2026 papers. Re-check before writing.

**Wording:**
- Do not say "first SNR-adaptive diffusion JSCC", "SNR-independent JSCC" or "digitally
  deployable" (there are no bits or channel code).
- Say "constellation-constrained".
- "Needs no SNR" means no noise-level knowledge, with gain tracking assumed.

The 16 Nov literature table with every paper's strengths and gaps is section 3 of the history file.

## 5. Plan to 11 Dec

### 5.1 Decisions of 26 Nov and why

| Question | Decision | Why |
|---|---|---|
| 512 px, or 320 / 384 px | **No** | The 128 to 256 px jump came from the SD-VAE ceiling (0.81 to 0.96 DINOv2) and 4x the symbols. At 256 px the ceiling no longer binds (3.4). A larger size only adds symbols at a fixed bandwidth ratio and needs every baseline retrained (CNN about 110 h at 320 px, 4 x 69 h at 512 px); Imagenette's source images are 320 px |
| Large pretrained generators (SD, DiT-XL, FLUX) | **No** (limitation) | They put DiffJSCC, OSD-JSCC and JSCGC ahead, but do not fit 8 GB or two weeks |
| Newer diffusion recipes | **Cheap ones, screened** (E-P3) | Flow matching with logit-normal timesteps (SiT-S beats DiT-S, FID 57.6 vs 68.4 at 400k, arXiv 2401.08740), iREPA (arXiv 2512.10794), HASTE (REPA off late, arXiv 2505.16792), RoPE + qk-norm, EDM augmentation. Rejected on evidence: Muon, x0 target, min-SNR, REPA-E, new autoencoders |
| More training at a lower LR | **Testing** (E-P2) | Cheap; weak evidence for small models (a late LR drop helped DiT-XL only; cosine decay did not help at 128 px) |
| More data | **Main bet** (E-P5) | ImageNet-100 pretraining was the largest 128 px gain (top-1 +5 / +14 pts, FID -12 / -21) and is untried at 256 px. Its DINOv2 cache (about 39 GB per 100k images) rules out Kaggle |
| Larger DiT | **DiT-B with the extra data** (E-P7) | DiT-B gave nothing on 9.5k images at 128 px (overfitting); with 5x the data it may. Needs activation checkpointing on 8 GB (added 26 Nov). DiT-L (458M) is not feasible |
| Better baselines (SwinJSCC, adversarial CNN) | **Dropped** (user) | Effort goes into the DiT's quality and the analyses. The CNN's LPIPS stage is not trained past 36k (E-B3 dropped, user, 3 Dec); the external generative baseline is DiffCom's receiver (E-B5) |

### 5.2 Experiment register

Status: done, running, queued, to code (needs code before it can run), optional, dropped.

**Performance (P).** Each lever is compared, paired, with the right reference: the REPA receiver
for inference-time levers, and a REPA run at the same step budget for training levers.

| ID | What | Machine, cost | Status |
|---|---|---|---|
| E-P1 | No-training sweep on the REPA receiver: (a) noise-free ceiling; (b) DDIM steps 10 / 20 / 50 and eta 0 / 0.5 / 1; (c) guidance 1.0 / 1.5 / 2.0 (trained with 10% condition dropout); (d) ft-MSE VAE decoder swap; (e) mean of K draws (with E-A2) | 5060, about 6 h | (b) and (c) done 27 Nov: **guidance 1.5, 10 steps** (3.1); eta via E-A2; (a), (d) optional |
| E-P2 | LR anneal: REPA weights, 30k steps, peak 5e-5, cosine to 0 (`dit256-repa-anneal`) | 5060, about 4 h + tests | **Done 27 Nov: no gain** (every test score within 0.01 of the REPA receiver; validation loss rose slightly). Closed; E-P6 skips the anneal |
| E-P3 | Recipe screen, from scratch, 60k steps, REPA on, each against the 60k baseline: baseline; REPA weight 1.0; logit-normal timesteps with flow matching; iREPA projector; HASTE (REPA off from 40k); RoPE + qk-norm; EDM augmentation | Kaggle, about 9 h each | Done 1 Dec, **gate L: no lever worth a from-scratch DiT-B** (HASTE +0.11 to +0.15 dB, -0.005 to -0.007 LPIPS; the rest worse or mixed; log 1 Dec). The HASTE fine-tune was cancelled 2 Dec. Flow matching and EDM augmentation dropped |
| E-P4 | Start the reverse process from an MSE estimate (the existing regression head, `--reg-weight`; the sampler already takes `x_start` / `start`); sweep the start step as a fidelity knob | 5060 or Kaggle, about 5 h + sweep | Optional; low prior (128 px SDEdit from the CNN failed, g-s3) |
| E-P5 | More data: ImageNet-100 subset (49,500 images, 99 classes, after the Imagenette-name filter; `data/imagenet100_500` on the 5060, from `scripts/gen_analysis/imagenet100_subset.py`) + Imagenette, DiT-S + REPA, 100k steps; then Imagenette fine-tuning to convergence (cap 60k) (`dit256-x100`, `dit256-x100-ft`) | 5060, about 19 h | Done: **gate D passed** (paired gains over the REPA receiver, log 30 Nov; FID at guidance 1.0 86.8 / 54.5 / 41.4 vs REPA 88.5 / 53.7 / 43.8; at 1.5 69.0 / 41.9 / 32.2) |
| E-P6 | Final receiver: kept levers (gate L), data (gate D), size (gate M), to convergence, then E-P2's anneal if it helped | 5060, about 25 h (DiT-B continued) + 6 h fine-tune | Done 2 Dec: pretraining converged at 152k; its fine-tune minus the current DiT-B: LPIPS -0.003 to -0.005, FID about 1 lower, PSNR and top-1 not different. Below the replacement rule: a footnote; the headline stays the current DiT-B |
| E-P7 | DiT-B (width 768, about 130M) with the extra data and activation checkpointing, 80k cap; then fine-tuning (`dit256b-x100`, `dit256b-x100-ft`) | 5060, about 40 h (estimate) | Done: **gate M passed** (ahead of E-P5 on validation; the fine-tune, best at 8k and converged by patience at 24k, is the best receiver, 3.1). Pretraining was not converged at 80k, hence E-P6 |

**Analyses (A).** Each is run first on the 24 Nov REPA receiver, so every figure exists even if
no lever pays off; re-run on E-P6.

| ID | What | Cost | Claim | Status |
|---|---|---|---|---|
| E-A1 | Study A bridge on REPA: told REPA (-5 to 5 dB, AWGN) to convergence; blind vs told, estimated SNR, gain error | Kaggle, 2 sessions | C2 | Session 1 done; `e-a1-told-2` (subhashhhh) at the 5 Dec reset |
| E-A2 | Posterior-sampler test (`scripts/gen_analysis/posterior.py`, `posterior-repa`): K = 8 draws at -5 / 0 / +5 dB, eta 0 and 1. A posterior sampler's k-draw mean gains 10 log10(2k / (k + 1)) dB over one draw, and spread / error = 1 (Blau & Michaeli 2019; Yan et al. 2021). Then: the mean vs the CNN on PSNR; the perception-distortion curve from one signal (mean/draw blend, eta, steps) | 5060, about 1-2 h | C3 | Done 27 Nov: one draw 16.89 / 19.38 / 20.70 dB (eta 0); the mean of 8 gains +1.43 / +1.39 / +1.42 dB (ideal +2.50) and spread / MMSE = 0.50 (eta 0) or 0.36-0.41 (eta 1, whose single draws are 0.23-0.38 dB better): an under-dispersed sampler. Perception-distortion curve from one signal still to plot. **On DiT-B (2 Dec, `posterior-bft`):** 8-draw mean at guidance 1.0 vs the CNN: PSNR +0.11 / -0.23 / -0.24 dB, LPIPS -0.021 / -0.010 / -0.021; spread / MMSE 0.50-0.52 (log 2 Dec) |
| E-A3 | Failure analysis: classifier flips, DETR object additions and drops, and caption contradictions per SNR for DiT, CNN and separation, split into sharp-wrong vs blurry-wrong. Detectors: semantic-space draw disagreement, re-encoding residual per stream (re-transmit the reconstruction, compare with the received symbols), best-of-N. AUROC, risk-coverage curves, split-conformal accept rule | About 6 h GPU | C4 | Done 2 Dec (`failures.py`, `consistency.py`, `consistency_report.py`): flips 22.4 / 10.9 / 8.1% vs the CNN's 53.6 / 20.6 / 12.0%, 54-57% of DiT's flips sharp; draw disagreement (DINOv2) AUROC 0.75, residual at most 0.66; conformal rule at alpha 0.02 accepts 36-47% (log 2 Dec) |
| E-A4 | Mechanism: inference-time erasure of 0 to 100% of the semantic or detail symbols; posterior spread vs SNR (pixel, LPIPS, label entropy) | About 4 h | C5 | Done 3 Dec (`erasure.py`, `erasure-bft`; `posterior-snr-bft`): log 3 Dec |
| E-A5 | Out of distribution and robustness: Kodak (24 images, centre crop to 256 px) and CLIC2020 / DIV2K-val crops, per-image metrics (no FID on Kodak); SNR outside training (existing -10 to +10 dB curve); phase offset/noise, impulsive noise, Rician K | About 6 h + loader | C1 | Done 2 Dec on DIV2K-val (100) and CLIC 2020 professional-valid (41) (`ood.py`, `ood_report.py`); Kodak's host refuses downloads. Channel impairments: journal version |
| E-A6 | Compute vs quality (steps 1-50 and draws vs wall-clock on the 5060); KID and CMMD with bootstrap intervals; FID on all 3,425 test images; Kendall tau between metrics | About 3 h | C1 | Done: KID, CMMD (2 Dec, `extra_metrics.py`); runtime (`runtime.py`, 213 ms per image at 10 steps, batch 1, vs the CNN's 5 ms); held-out 708 images. FID on all 3,425 not run (the held-out job scored 1,000) |
| E-A7 | Cost of the constellation: the REPA receiver with analog symbols, to convergence, paired with 16-QAM REPA on the full metric list | Kaggle, 3 sessions | C1 | Sessions 1-2 done (122k, validation flat); `e-a7-analog-3` at the 5 Dec reset, then paired |

**Baselines (B).**

| ID | What | Status |
|---|---|---|
| E-B1 | SwinJSCC in our setting | Dropped 26 Nov (user) |
| E-B2 | Data-matched CNN, if gate D keeps the extra data (same pretraining and fine-tuning, CNN convergence rule; 5060, up to about 70 h) | Not run (2 Dec): the Imagenette-only DiT-S already beats the CNN on held-out and out-of-distribution images; the paper states the CNN saw Imagenette only |
| E-B3 | The CNN's LPIPS stage continued from 36k to the patience rule (`cnn256-conv-ft-long`, `results/gen/p256-conv-long`) | **Dropped 3 Dec (user: no point).** Reached 48.7k on Kaggle (validation loss -0.1% per 2k, validation DINOv2 flat at 0.70); the 29 Nov out-of-memory was `validate()` without `no_grad` (fixed, cbc8416). The paper reports the CNN at 36k |
| E-B4 | Adversarial (GAN-JSCC style) CNN | Dropped 26 Nov (user) |
| E-B5 | External generative receiver: DiffCom's HiFi posterior sampling (OpenAI ImageNet-256 prior via guided-diffusion, MIT, 22e0df8; `diffcom_rx.py`) on the CNN's own 16-QAM channel, told the SNR; 100 Imagenette spread images, DIV2K-val (100), CLIC (41) | Imagenette done 3 Dec on the 5060 with the full per-image list (log 3 Dec); CLIC and DIV2K running on the 5060 (`diffcom-clic`, `diffcom-div2k`; the Kaggle jobs skipped) |

### 5.3 Schedule

| Dates | RTX 5060 | Kaggle | Development PC |
|---|---|---|---|
| 26 Nov (Thu) | E-P2 anneal, E-P1 sweep, probes, E-A2 | `e-a7-analog`, `e-p3-base`, `e-p3-repa1` (session 1) | E-P3 lever code |
| 27 Nov (Fri) | E-P5 pretraining | (this week's quota is spent) | E-A3/E-A5 code, Kodak/CLIC loader |
| 28 Nov (Sat) | E-P5 fine-tuning; **gate D**; E-P7 starts | Reset 00:00 UTC: the `-2` sessions and `a256-tx-2` push at 00:05; then E-P3 levers (venkat96r, venkatrrr, subhashhhh) | E-A3/E-A4 on the REPA receiver |
| 29 Nov to 1 Dec | E-P7 (DiT-B); **gates D and M passed**; headline metrics; E-P6 starts 30 Nov | E-P3 screens; `e-a7-analog-2`, `a256-tx-2`, `e-a1-told` | Headline reports |
| 1 Dec | E-P6 (8 h lost to a GPU-memory slowdown, resumed at 90k) | Screens end; **gate L** | E-A3 to E-A6 code |
| 2 Dec | E-P6 done (footnote); E-A2 on DiT-B; KID/CMMD; C4; out of distribution | Held-out, E-A2 (partly lost to quota), DiffCom smoke test | Analysis code |
| 3 Dec | E-A4 erasure; DiffCom on Imagenette (98 s per image); spread vs SNR; DiffCom metrics; DiffCom on CLIC, then DIV2K. E-B3 dropped | (quota spent until 5 Dec) | Reports |
| 4 Dec | DiffCom on DIV2K to about 05:00 UTC; then free | | E-B5 out of distribution paired; figures and tables |
| 5-6 Dec | | Reset 5 Dec: `e-a7-analog-3`, `e-a1-told-2` | E-A7, E-A1 paired |
| 7-10 Dec | | | Figures, tables, draft |
| 11 Dec (Fri) | **Target freeze** (soft) | | Results frozen for the draft, unless a crucial experiment needs longer |

**Fallback:** if E-P6 is not converged or not better by 8 Dec, the paper reports the current DiT-B
fine-tune (3.1), which already beats every earlier receiver. The performance levers are a
bonus; C1 to C4 do not depend on them.

### 5.4 Experiment order after the DiT-JSCC finding (3 Dec)

DiT-JSCC (Tan et al., IEEE TCCN 2026, arXiv 2601.03112) already has the dual-stream DINOv2 + pixel
design, a conditional DiT on SD-VAE latents, the 4,096-symbol budget, DiffCom and CNN baselines and
the branch ablation; it sends analog symbols, trains one model per SNR and samples 50 steps (5.3 s).
Its code is inference-only, with no weights, so it cannot be re-run. What remains ours: 16-QAM, one
SNR-agnostic model, 10 steps (0.2 s), study A, and the reliability analysis (C3-C5). The order below
(from `reports/DiT JSCC submission readiness and gaps.md`, re-sorted) puts first what places us
against DiT-JSCC and explains the gap, then the efficiency and reliability rows, then the rest.
IDs T1-T14 as in that report.

**Block 1: the comparison with DiT-JSCC (before 11 Dec, ICMLCN must-haves)**

| Order | ID | Experiment | Why first | Where, cost | Needs |
|---|---|---|---|---|---|
| 1 | T1 | DiT-B (1.5), the CNN and DiffCom on DiffCom's 100 ImageNet-val images, -5 / 0 / +5 dB AWGN; DiT-JSCC's Table I metrics (LPIPS, DISTS, CLIP, DreamSim, DINOv2, FID-100) with its published rows beside ours | The only number on a test set DiT-JSCC uses; also unseen by DiffCom's prior | 5060: DiT-B and CNN under 1 h; DiffCom about 8.2 h overnight | DiffCom's image list and the 100 ImageNet-val images; a loader; DiT-JSCC's metric definitions (its DINOv2 0.958 at 0 dB suggests a different definition from ours) |
| 2 | T2 | E-A7 analog twin (REPA DiT-S), paired with 16-QAM; rule written now (below) | Cost of the constellation, the first question a DiT-JSCC reader asks | Kaggle, in flight (`e-a7-analog-3`, 5 Dec); pairing 2 h | Rule below |
| 3 | T2b | Analog DiT-B: the headline model fine-tuned with the 16-QAM snap removed, for a DiT-B-scale analog row in T1 (labelled as initialised from 16-QAM) | E-A7 is DiT-S; T1's decomposition needs the cost at DiT-B scale | 5060, hours | A `--no-qam` fine-tune flag |
| 4 | T3 | 0 dB specialist: the headline DiT-B fine-tuned at 0 dB only, paired with the SNR-agnostic model at 0 dB | Prices SNR-agnosticism against DiT-JSCC's per-SNR models (on DiT-S a 0 dB specialist was +0.86 dB, +20.6 pts top-1) | 5060 after T2b, or a free Kaggle account (venkat96r, venkatrrr) from the 5 Dec reset | A fixed-SNR fine-tune plan |
| 5 | T7 | Steps and latency: DiT-B at 5 / 10 / 20 / 50 steps, quality and ms, beside the CNN (5 ms), DiffCom (98 s) and DiT-JSCC (5,301 ms at 50 steps, quoted) | The efficiency claim and the latency attack | 5060, 1-2 h | `runtime.py` plus quality at each step count |
| 6 | T10 | FID, KID, CMMD for DiffCom's images (Imagenette, CLIC, DIV2K, ImageNet-val) | Realism column of the DiffCom rows | Minutes | `extra_metrics.py report` |

**Block 2: hardening the reliability claims (C3-C5; before 11 Dec)**

| Order | ID | Experiment | Why | Where, cost |
|---|---|---|---|---|
| 7 | T5 | Detector baselines for C4 (a non-ConvNeXt classifier's max-softmax and entropy on one reconstruction, DINOv2 k-NN margin) against draw disagreement; 100+ random calibration/test splits for the conformal rule (mean and spread of coverage and accepted-and-wrong), risk-coverage curve | "Does disagreement beat a trivial detector?"; the alpha 0.05 overshoot at -5 dB on one split | Existing draws; under 1 h GPU, the rest CPU |
| 8 | T6 | Draw spread as an SNR estimator: per-image SNR from the 4-draw spread, against the energy and M2M4 estimators of study A | Turns "spread tracks SNR" into a measured, novel result tying C2 and C5 together | About 1 h (re-draw if per-image spreads were not saved) |
| 9 | T9 | Perception-distortion at guidance 1.5, paired with the CNN (only 1.0 is paired) | C3 at the headline setting | 5060, 2-3 h |
| 10 | T8 | Separation (AVIF + LDPC + QAM) re-paired against DiT-B (the paired file uses DiT-S) | C1's separation clause for the headline model | About 1 h, mostly CPU |
| 11 | T14 | Held-out 2,425 images and FID on all 3,425 (fix `--eval-images 0` not reaching `evaluate_run`) | Selection on the test set; FID bias at N = 1,000 | 5060 or Kaggle, a few hours |

**Block 3: after the freeze (EUSIPCO, PIMRC, GLOBECOM, or a second round)**

| Order | ID | Experiment | Where, cost |
|---|---|---|---|
| 12 | T13 | Small 2AFC human study (HiFiC protocol; about 10 raters x 20 images; DiT-B vs CNN vs DiffCom; Elo with bootstrap). No GPU, but raters must be found early: start organising in Block 1 | One to two days of organising |
| 13 | T11 | Rayleigh on DiT-B (fine-tune on block Rayleigh with known h), matching DiT-JSCC Table II | 5060, hours plus evaluation |
| 14 | T12 | Modulation order: QPSK / 16 / 64-QAM fine-tunes, gap to analog as the order grows (DeepJSCC-Q style) | Hours per order |
| 15 | | Kodak via a mirror plus DiffCom on it (about 3 h); second bandwidth ratio (days); second DiT-B fine-tune seed; SwinJSCC in 16-QAM | Journal version |

**Not run:** a from-scratch DiT-B (gate L), any retraining of DiT-JSCC (no weights or training code, 469M parameters), further CNN training (user, 3 Dec; the report's T4, scoring the 48.7k checkpoint, about 1 h, is also left out unless the user asks: the +5 dB LPIPS-VGG margin is only 0.0066), a semantic/detail split sweep (DiT-JSCC Fig. 7).

**Rules written before the results (proposed 3 Dec):**
- E-A7: if 16-QAM minus analog is within 0.5 dB PSNR and 0.02 LPIPS at 0 dB (intervals), C1 says "small cost"; otherwise C1 reports the measured cost.
- E-A1: if told minus blind on REPA has intervals containing or below zero at every SNR, C2 transfers to the REPA receiver; otherwise C2 stays scoped to the plain DiT.
- T1: report the gap to DiT-JSCC's published rows as measured, decomposed into the 16-QAM cost (T2, T2b), the SNR-agnostic cost (T3) and the remainder (scale, steps, training data).

## 6. Rules

### 6.1 Comparisons

- Every compared run is scored on the spread set (1,000 images, `--eval-subset spread
  --eval-suffix spread`) at the default sampler fixed by E-P1, and compared with
  `scripts/gen_analysis/paired.py`.
- Compare only runs scored on the same device type: CPU and GPU draw different noise.
- A difference is "clear" only if its paired 95% interval excludes 0 on both halves of the images.
- Decide only on test sets. Validation metrics (32 images every 2k steps) track one run and are
  not comparable across loss stages or recipes. The LPIPS stage tripled the 128 px CNN's
  validation DINOv2, and REPA's validation loss is above the plain DiT's although its test results
  are better.
- Screens at 60k steps compare only against the 60k baseline, never against converged runs.
- **Validation may stop a run early, never rank close runs (27 Nov).** Every validation pass
  scores the same 32 images with fixed seeds, so two runs on the same data pair at equal steps
  (`scripts/gen_analysis/val_compare.py REF NEW`, logs or `kaggle:<job>`). Between consecutive
  validations the paired DINOv2 gap moves by about 0.03 (REPA 1.0 vs 0.5, 2k to 34k), so:
  - stop a run that is behind its reference on every DINOv2 and PSNR score, by more than 0.02
    DINOv2 / 0.2 dB, over the last 3 validations (E-P7 against E-P5 at 30k is the main use: it
    can save about 35 h);
  - otherwise train to the planned budget and decide on the test set;
  - validation loss does not order recipes with different auxiliary losses, and with
    logit-normal training it is still taken at uniform timesteps (comparable across densities).
- One seed per configuration (user, 22 Nov). A gain within the 128 px seed spread (about 0.01 dB
  PSNR, 0.01 DINOv2) is not a gain.
- Report every metric family, win or lose. DINOv2 is flagged as partly circular for REPA models;
  non-DINOv2 meaning scores carry the claim.

### 6.2 Pre-registered metric list for C1 (fixed 26 Nov, before any new result)

- **Perceptual (full reference):** LPIPS-Alex, LPIPS-VGG, DISTS, DreamSim.
- **Realism:**
  - per image, no reference: CLIP-IQA, BRISQUE;
  - set level: FID, KID and CMMD, with bootstrap intervals.
- **Meaning:** CLIP similarity, caption similarity (BLIP-large captions, CLIP text cosine),
  ConvNeXt agreement, DETR F1, CLIP zero-shot. DINOv2 is reported but flagged.
- **Pixel:** PSNR, MS-SSIM.

"Better on most perceptual metrics" is claimed only if ours wins (paired, both halves) a majority
of the perceptual plus realism metrics at each of -5, 0 and +5 dB against the CNN. Losses go in
the same table.

### 6.3 Practice

- Extra training images go through `--extra-train`, which skips any file whose name matches an
  Imagenette image. Imagenette's validation split, the source of the test images, is 3,791 of
  3,925 ImageNet training images under their ImageNet names. One ImageNet-100 class is an
  Imagenette class and is dropped entirely by this filter.
- **Kaggle job hygiene:**
  - Check a job name against `results/gen/kaggle_jobs.json` before pushing.
  - Fetch only run folders (`kaggle_jobs.py fetch <job> --only <regex>`).
  - A job queued for more than about 20 minutes while others start is stuck: delete it and push
    again.
  - Kaggle jobs clone the pushed HEAD, and `kaggle_jobs.py push` refuses uncommitted tracked
    changes: commit and push first, with the user's go-ahead.
- **The repository is public.**
  - Never commit Kaggle tokens.
  - `results/gen/kaggle_jobs.json` is the committed copy of `.kaggle_jobs/*/job.json` without token
    paths; add jobs to it when their results are logged.
  - `ppts/`, `research_notes/` and `reports/` stay local.
- Record each finished experiment in section 8 with its job name, the paired result and the
  decision it feeds.
- **Known test failure (pre-existing at b1e6cda):**
  `test_overfit_check_passes_a_working_model_and_catches_a_detached_one` no longer raises for a
  detached encoder. It concerns the pre-flight sanity check only.

## 7. Compute and tooling

| Machine | Budget | Use |
|---|---|---|
| RTX 5060 (`ssh gpu-box`) | Unmetered, one run at a time; 8 GB | Long runs, 256 px, anything needing the extra-data cache |
| Kaggle T4, 4 accounts (own, subhashhhh, venkat96r, venkatrrr) | 30 h each per week, reset Saturdays 00:00 UTC; 12 h sessions; at most 2 sessions per account | Screens, controls, evaluation-only jobs |
| Development PC | CPU-only PyTorch; about 19 GB free disk (C: filled up once on 26 Nov) | Code, analysis, separation baseline, decks |

**RTX 5060:**
- It is a Windows gaming PC with Ubuntu under WSL2.
- **Keep the display on the motherboard HDMI.** Close games, Epic and GPU-accelerated browsers
  before long runs: on 26 Nov a game on the 5060 cut training from 2.4 to 0.9 it/s and probably
  killed one run.
- REPA DiT-S peaks at about 7.5 GB, and host RAM pressure has crashed runs before.
- Queues: `scripts/gen_5060.py <stages>` (each stage resumes from `checkpoint.pt`; finished runs
  are skipped and only evaluated). The current wrappers are `~/run_queue_5060.sh` (tmux `gen`,
  retries 5 times) and `~/queue2.sh` (tmux `q2`, reads `~/queue2_stages.txt`).
- Code reaches the box by sftp; the code there was synced to the repository on 26 Nov (old copy
  backed up in `~/semcom_code_backup_20261126.tgz`). `nvidia-smi` hangs under WSL; use
  `/mnt/c/Windows/System32/nvidia-smi.exe`.

**Kaggle:**
- `scripts/kaggle_jobs.py push <job> --runner gen --plan "..."` (`--token-file` for the teammate
  accounts).
- A run longer than one session is chained: the second job uses `--input-job` / `resume_of` on the
  same account, after the first ends cleanly (a killed session cannot be attached). `--max-hours`
  starts when training starts; setup takes about 35 min.
- `scripts/kaggle_queue.py` pushes queued jobs unattended from `.kaggle_jobs/queue.json`.
- Check quota with `python -m kaggle quota` (with `KAGGLE_API_TOKEN` set from the teammate token
  file).

**Measured speeds:**

| Run | Speed |
|---|---|
| DiT-S 256 px, T4 | 2.2 to 2.4 it/s (Rayleigh 1.86); converged run about 17 to 19 h over two sessions |
| DiT-S 256 px, 5060, plain | 3.1 to 3.4 it/s |
| DiT-S 256 px, 5060, REPA | 2.1 to 2.6 it/s |
| CNN 256 px, 5060 | 0.97 it/s pixel loss, 0.59 it/s with LPIPS (gradient accumulation) |
| DiT-B 256 px, 5060 | Does not fit 8 GB without checkpointing; with it 4.7 GB, 1.52 it/s synthetic (DiT-S: 5.8 GB, 3.99 it/s synthetic, 2.3 real), so about 0.9 it/s expected |
| DiT-S + ImageNet-100 subset, 5060 | 1.3 it/s with memory-mapped reads, 1.65 with read-around off; pread from 27 Nov (7.3) |

**Failure handling (27 Nov, user: every run must be rerun if it errors):**
- 5060: `~/queue3.sh` (tmux `q2`) retries a failed stage after 2 min, up to 5 failures (failures
  counted in `~/queue2_failures.txt`); `~/watchdog.sh` (tmux `wd`, log `~/watchdog.log`) relaunches
  `q2` if it dies and kills a stage whose log is silent for 90 min. Every stage resumes from its
  checkpoint. Never `pkill -f` a pattern that the ssh command line itself contains (it kills that
  shell); anchor it (`pkill -f "^/home/hari/ml/bin/python scripts/run_gen.py"`).
- Kaggle: `scripts/kaggle_queue.py --watch` follows each job for 13 h after its push and re-pushes
  one that ends in error or is cancelled as `<name>-r1`, then `-r2` (same plans and inputs; queued
  jobs that waited on it wait on the retry).

**RTX 5060 slowdowns, 26-27 Nov, and their fixes:**
- Speed halving after each validation (2.4, 1.2, 0.6 it/s): validation peaks at 7.47 GB on the
  8 GB card and the Windows driver moved the overflow into system RAM. First fix:
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; removed 27 Nov, because under WSL it crashed
  runs with "device not ready" every 1-2.5 h. The DiT stages use activation checkpointing
  (`--grad-checkpoint`) instead, with the default allocator.
- 1 Dec: Windows apps on the box that use the 5060 (the Epic Games Launcher and its overlay, the
  NVIDIA overlay) push the DiT-B run (peak 7.1 GB) into system memory: 0.04 it/s at 42 W instead
  of 1.3 it/s at 140 W. Close them (the user had them killed on 1 Dec, all but Chrome). The
  watchdog now restarts a stage from its checkpoint when the last two STEP speeds fall below 50%
  of the run segment's best (40% until 1 Dec 07:00 UTC), or no STEP line arrives for 20 best step times; these restarts
  (`~/slow_kills.txt`, up to 40 per stage) do not count towards the queue's 20-failure cap.
  Windows-side GPU use: `/mnt/c/Windows/System32/nvidia-smi.exe` from WSL.
- The 58 GB ImageNet-100 cache read 1.3 GB/s from disk (WSL read-ahead 8 MB) and trained at
  1.3 it/s; read-around off (`madvise`) gave 1.65 it/s; one `pread` per item
  (`semcom.gen.data.Rows`) from 27 Nov. The WSL VM has 7.5 GB of RAM (half the PC's 15.2 GB) and
  2 GB of swap; raising it in `.wslconfig` needs a WSL restart and the user's go-ahead.

**Caches:**
- 256 px Imagenette: 11.8 GB, rebuilt each Kaggle session in `/kaggle/working` (19.5 GB free).
- ImageNet-100 subset at 256 px: about 23 GB of DINOv2 features (59k images). It is built on the 5060 at the
  first E-P5 run.

## 8. Log

| Date | ID | Job | Result |
|---|---|---|---|
| 16 Nov | (pre-plan) | g-x1, g-x2 | 59k images from other classes: helps at +5 dB (+0.3 dB PSNR), hurts at -5 and 0 dB (FID +18 to +28) |
| 16 Nov | (pre-plan) | g-c1 | Class preservation on GPU, 300 images: DiT-S 61%, guidance 1.5 60%, DiT-B 59% at 0 dB |
| 16 Nov | W1-C2 (analog blind) | g-cb1 (subhashhhh; moved from own after 30 min queued) | Launched: analog CNN, blind -5 to 5 dB, pixel 40k then +0.1 LPIPS 10k (`p128-perc/cnn_cbr48_blind-5to5_lpips0.1_ft_s0`); first-1,000, spread and spread-curve evals |
| 16 Nov | W1-C1 (s0) | g-cb2 (venkat96r) | Launched: as g-cb1 with 16-QAM (`p128-perc/cnn_cbr48_qam16_blind-5to5_lpips0.1_ft_s0`) |
| 16 Nov | W1-D1 | g-hi1 (own) | Launched: `dit-S-v_cbr48_spec30_s0` evaluated at 30/15/5/0 dB (spread); the analog and 16-QAM blind models evaluated at 15 and 30 dB (`eval-spread-high.json`) |
| 16 Nov | W1-F1 | g-ft1 (venkat96r) | Launched: 59k-image model fine-tuned 20k steps on Imagenette (`p128-ft/dit-S-v_cbr48_blind-5to5_ft-imagenette_s0`) |
| 17 Nov | W1-F1 | g-ft1 | **Lever kept (Gate 1).** 59k model + 20k steps on Imagenette vs the 9.5k blind model, paired, spread set: LPIPS -0.011 / -0.021 / -0.022 at -5 / 0 / 5 dB (all significant); top-1 +4.8 and +13.8 pts at 0 and 5 dB; DINOv2 0.111 / 0.231 / 0.355 (was 0.095 / 0.189 / 0.284); FID 175 / 121 / 92 (was 187 / 142 / 112). Not just more steps: 120k steps on Imagenette alone gains at most 0.08 dB and 0-1 pt top-1. At +5 dB it now matches the perceptual CNN on top-1 (43% vs 44%) with far better LPIPS (0.188 vs 0.303) and FID (92 vs 115); at 0 dB still well behind on semantics (DINOv2 0.23 vs 0.38) |
| 17 Nov | W1-D1 | g-hi1 | Rate ceiling: spec30 at 30 dB reaches PSNR 21.1, DINOv2 0.393, top-1 51%, LPIPS 0.158, FID 93 (best checkpoint at 14k steps; val loss rises after 18k, so it overfits). The noise-free DiT is level with the perceptual CNN at 0-10 dB on DINOv2 (0.38) and far from the VAE (0.81): the transmitter/generator caps semantics, and noise explains the drop below +10 dB |
| 17 Nov | W1-D1 | g-hi1 | Blind (trained -5 to 5 dB) tested at 15 / 30 dB: analog DINOv2 0.362 / 0.378, PSNR 20.2 / 20.3, near the 30 dB specialist without being told the SNR. 16-QAM blind: DINOv2 0.280 / 0.288, PSNR 19.2 / 19.3, so at high SNR the constellation costs about 1 dB PSNR and 0.09 DINOv2 against analog |
| 17 Nov | W1-C1 (s0) | g-cb2 | **Failed before training**: overfit sanity check, 16-QAM blind CNN loss fell only to 0.91 of its start in 150 steps (bar 0.90; the 16-QAM 0 dB CNN reached 0.50, the analog 0 dB CNN 0.83). CPU probe (8 images): plateau near 150 steps, then 0.71 at 200 and 0.65 at 300, still falling, so slow, not broken. Relaunched at 7ed59f3 with `--sanity-steps 300` |
| 17 Nov | W1-C2 (analog blind) | g-cb1 | **The DiT's low-SNR advantage was the confound.** The perceptual CNN trained blind over -5 to 5 dB beats the best DiT (59k + ft) on PSNR, DINOv2 similarity and retrieval at every SNR from -10 to +10 dB (0 dB: 20.2 vs 18.1 dB, DINOv2 0.36 vs 0.23, top-1 34% vs 19%; +10 dB: 22.6 vs 20.3 dB, 0.55 vs 0.42, 73% vs 56%) and on FID from -5 dB up (ties at 10 dB: 81 vs 82). The DiT keeps only LPIPS from 0 dB up (0.250 vs 0.277 at 0 dB, 0.165 vs 0.232 at +10 dB); LPIPS ties at -5 dB and the CNN wins below. The blind CNN also beats the 0 dB-only CNN off 0 dB by a wide margin, so graceful degradation is a property of range training, not of diffusion |
| 17 Nov | W1-C1 (s0) | g-cb2 | Also stalls on the GPU with 300 check steps (0.91). Relaunched at 739b9de with `--sanity-steps 0` (skips only the overfit check). Val loss (mean over -5/0/5 dB) 0.0176 / 0.0161 at 2k / 4k steps vs 0.0156 / 0.0141 for the analog blind CNN: learns normally, about 12% above analog. The one-batch check is too strict for the 16-QAM blind CNN, not a pipeline fault |
| 17 Nov | W1-R2 (LR decay), 16-QAM | g-a1 (subhashhhh) | Launched at f73bf2f: blind 16-QAM DiT-S, cosine LR to 0 at 40k (`p128-w1/dit-S-v_cbr48_qam16_blind-5to5_cos_s0`). Kernel name reuses g-a1 (the 8 Nov g-a1 ran on the own account; its record stays in `results/gen/kaggle_jobs.json`) |
| 17 Nov | W1-R3, 16-QAM | g-a2 (subhashhhh) | Launched: as g-a1 plus the regression loss, weight 1 (`..._cos_reg1_s0`) |
| 17 Nov | W1-R1, 16-QAM | g-a3 (venkat96r) | Launched: as g-a1 plus REPA, weight 0.5, depth 4 (`..._cos_repa0.5_s0`) |
| 17 Nov | W1-C1 (s0) | g-cb2 | **16-QAM repeats the analog result.** Blind 16-QAM perceptual CNN vs the blind 16-QAM DiT (spread set): PSNR 19.5 vs 17.3 dB, DINOv2 0.29 vs 0.16, top-1 22% vs 10%, FID 118 vs 151 at 0 dB; ahead on PSNR, DINOv2 and top-1 at every SNR from -10 to +10 dB and on FID from -5 dB up. The DiT keeps a smaller LPIPS lead from 0 dB up (0.295 vs 0.306 at 0 dB, 0.221 vs 0.257 at +10 dB). 16-QAM costs the CNN about 0.7 dB PSNR and 0.07 DINOv2 against analog at 0 dB |
| 17 Nov | W1 option B | g-b1r (own) | Launched at f73bf2f: refiner on the g-cb2 CNN (frozen), DiT-S, cosine LR, 40k steps (`p128-ref/ref-S-v_cbr48_qam16_blind-5to5_cos_s0`). Analysis spec: `scripts/gen_analysis/specs/w1-16qam.json` |
| 17 Nov | W1 A/B | g-a1..3, g-b1r | All four pass the start-up checks. The regression loss gives the transmitter about 80x the gradient (overfit check encoder_grad 0.33 vs 0.004 for g-a1), the direct signal the critique said was missing. The refiner trains at 1.3 it/s (VAE encoding of the CNN output every step) against 7.6 for the DiT: about 8.4 h for 40k steps. A lighter learned encoder would cut this if the refiner is kept |
| 17 Nov | W1-R2/R3/R1, 16-QAM | g-a1, g-a2, g-a3 | **Option A fails the rule; none of the three closes the gap.** Paired, spread set, 10 steps. Cosine decay (g-a1) is worse than the constant-LR baseline (LPIPS +0.01, top-1 -3 pts at 0/5 dB): the baseline's val loss still falls at 40k (0.327 -> 0.325) while the cosine run flattens at 0.333, so the DiT is undertrained and decay cuts learning short. Against g-a1: the regression loss (g-a2) adds PSNR (+0.21 / +0.13 / +0.05 dB at -5/0/5) but not semantics (top-1 -2.5 pts at 5 dB); REPA (g-a3) adds semantics (top-1 +1.6 / +2.7 / +3.7 pts, DINOv2 0.174 vs 0.137 at 0 dB) at -0.17 to -0.23 dB PSNR. The gap to the blind 16-QAM CNN at 0 dB is DINOv2 0.13 and top-1 12 pts; REPA's gain is about a third of the DINOv2 gap at best. Next for A, if any: REPA with constant LR and longer training |
| 17 Nov | policy | - | **Train to convergence wherever a comparison depends on it** (user, 17 Nov). Before this, runs stopped at a 40k-step budget with the best-val checkpoint: fair at equal budget but not converged (16-QAM DiT val loss -0.9%, analog pixel CNN -2.1% over the last quarter). New: `--patience 10` stops after 10 validations (20k steps) without a 0.2% val-loss gain, `--steps` is only a cap, constant LR. The long CNN and refiner runs go to the RTX 5060 (`scripts/gen_5060.py`, output `results/gen/p128-conv/`); DiT runs that fit one session go to Kaggle |
| 17 Nov | convergence | g-v1 (venkat96r), g-v2 (subhashhhh) | Launched at 8eb9570: blind 16-QAM DiT-S to convergence, constant LR, cap 150k, patience 10 (`p128-conv/dit-S-v_cbr48_qam16_blind-5to5_s0`); g-v2 the same with REPA 0.5 (`..._repa0.5_s0`). RTX 5060 queue (`scripts/gen_5060.py`): converged 16-QAM CNN (pixel, then LPIPS), refiner on it, converged analog CNN |
| 17 Nov | analysis | g-d6 (own) | **First image-level report**, `results/gen/analysis/w1-16qam/report.md` (dump: `results/gen/dump/w1-16qam`, not committed). Class kept at 0 dB: CNN 78%, DiT 59%, A1 52%, A2 47%, A3 61%; churches 62% vs 26%. What the two receivers do: the CNN keeps 20% of the originals' high-frequency power (blur plus its checkerboard texture) but keeps the object; the DiT keeps about 100% (natural sharpness) but invents it: two decodes of the same received symbols differ by 19-21 dB PSNR, about as much as a decode differs from the original (17-19 dB), and faces, hands and fine structure change from draw to draw while layout and colour stay. Even at +10 dB the spread is 11 grey levels. So the channel carries layout and colour; the DiT makes up the rest, which is why its semantics lag |
| 17 Nov | convergence | g-v1, g-v2 | **The DiT-CNN gap survives convergence.** Blind 16-QAM DiT trained to convergence: stopped at 62k, best val at 48k (0.3255 vs 0.3248 at 40k), then rises (overfits on 9.5k images). Paired against the 40k run: LPIPS -0.007 / -0.004 / -0.003 at -5/0/5 dB, top-1 +1.6 / -0.3 / +3.3 pts; DINOv2 0.178 vs 0.163 at 0 dB. With REPA: best at 34k (converges sooner, then overfits), DINOv2 0.201 and top-1 12% at 0 dB, PSNR -0.22 dB. The (not yet converged) blind 16-QAM CNN has DINOv2 0.292 and top-1 22% at 0 dB: converging closes about a tenth (DiT) to a quarter (REPA) of the semantic gap. More steps on Imagenette cannot close it; the limit is data and what the receiver invents |
| 17 Nov | RTX 5060 | gpu-box | Reachable over Tailscale (`ssh hari@gpu-box`, no password): Ubuntu 24.04 under WSL2, RTX 5060 8 GB (sm_120), 7 GB RAM, 948 GB disk; venv `~/ml` (torch 2.14.1+cu130), repo at `~/semcom`. `nvidia-smi` hangs under WSL; use torch for GPU checks. The convergence queue (`scripts/gen_5060.py`, all stages) runs in tmux session `gen`, log `~/gen_5060.log` |
| 18 Nov | W1 option B | g-b1r | **Refiner as trained (sampling from pure noise) is worse than its own CNN input**: 0 dB PSNR 17.9 vs 19.5 dB, DINOv2 0.12 vs 0.29, FID 173 vs 118; val PSNR@0 rose only 16.5 -> 16.9 dB over 40k steps, cond_gain flat at 0.22 from 2k. Not a data bug: its frozen CNN is identical to the g-cb2 weights (19.2 dB on a CPU check) and the VAE latent it conditions on decodes to 19.1 dB. A fresh sample from this DiT's prior (9.5k images) redraws the content with the DiT's own artefacts. Next: SDEdit-style decoding from the CNN's latent noised to a fraction `start` of the schedule (`--eval-start`), a dial from the CNN (0) to a full sample (1); evaluation only |
| 18 Nov | W1 option B | g-s3 | **Option B as built (a refiner in the SD-VAE latent at 128 px) cannot pass the rule.** SDEdit start 0 / 0.2 / 0.4 / 0.6 / 0.8, 0 dB: DINOv2 0.228 / 0.134 / 0.117 / 0.116 / 0.120 (CNN 0.292), top-1 13 / 5 / 4 / 5 / 5% (CNN 22%), FID 119 / 157 / 167 / 171 / 172 (CNN 118). Start 0 is only the VAE round trip of the CNN's output; paired against the CNN it gains LPIPS (-0.029 at 0 dB, -0.031 at +5) but loses top-1 (-8.4 pts at 0 dB) and DINOv2 (0.29 -> 0.23): **the SD-VAE at 128 px is itself a semantic bottleneck** (also on clean images: VAE ceiling DINOv2 0.81). Any noise above that (start 0.2 is already alpha_bar ~0.66) hands the image to this DiT's weak prior and semantics collapse. Implications: a latent-diffusion receiver at 128 px cannot beat the CNN on semantics; the options are 256 px (VAE at its native resolution), a pixel-space generator, or Gate 1's fallback (the SNR-placement study) |
| 18 Nov | seeds | g-v3 (own), g-v4 (subhashhhh), g-cb3 (venkat96r) | Launched at 9e91d29, seed 1 replications of the results the decisions rest on: 16-QAM DiT to convergence (g-v1), with REPA (g-v2), and the two-stage blind 16-QAM perceptual CNN (g-cb2). The RTX 5060 queue now skips the refiner (stages cnn16, cnn16-ft, cnn, cnn-ft) |
| 18 Nov | 256 px check | CPU (`scripts/gen_analysis/vae_resolution.py`) | **The SD-VAE bottleneck is mostly a 128 px problem.** 200 class-spread test images: clean round trip DINOv2 0.81 / PSNR 23.6 dB at 128 px vs 0.96 / 25.9 dB at 256 px. On the blind 16-QAM CNN's 0 dB outputs (upsampled for 256 px), the round trip costs DINOv2 -0.060 at 128 px but -0.017 at 256 px; class kept falls 8 / 7 pts at both (80 -> 72%, 79 -> 72%), so the class-level loss does not shrink. An 8-image first look had suggested equal losses at both sizes: too few images. Reading: 256 px removes most of the VAE's semantic cost, but not the weak-prior problem (data); a 256 px generative receiver is worth one converged test, not yet a commitment |
| 18 Nov | Gate 1 | (decision) | Revised plan agreed (section 6): stop developing the DiT at 128 px; track A, the SNR-placement study, on Kaggle from the 21 Nov reset; track B, one converged 256 px test, on the RTX 5060; seed replications continue |
| 18 Nov | 256 px test | RTX 5060 (`gen_5060.py dit256 cnn256 cnn256-ft`, then the 128 px stages) | Launched at 3091c72. The 128 px 16-QAM CNN (`p128-conv/cnn_cbr48_qam16_blind-5to5_s0`) paused at step 198k, still improving (best.pt updated at 198k; the Kaggle reference stopped at about 39k by its time limit). 256 px cache: 11.8 GB; the VAE pass now runs in sub-batches (it ran out of memory on the 8 GB GPU) |
| 18 Nov | A (code) | none | For the SNR-placement study: the CNN takes an SNR-aware transmitter (`--encoder-snr`, the encoder's AF modules); evaluation can feed the receiver an estimated SNR, a biased one or a gain error (`--eval-rx est-<cue> / offset<dB> / gain<dB>`; a blind receiver sees only the gain error, tested) |
| 18 Nov | seeds | g-v3, g-v4 | **Both DiT results replicate.** Seed 1 of the converged blind 16-QAM DiT matches seed 0 (spread set, 0 dB: DINOv2 0.179 vs 0.178, top-1 10.5% vs 9.7%, FID 141.5 vs 140.6, LPIPS 0.290 vs 0.291). REPA on seed 1, paired against seed 1 without it: top-1 +3.0 / +2.1 / +1.3 pts at -5 / 0 / +5 dB (the last not significant), top-5 +8.9 / +7.4 / +6.8 (all significant), FID 127.9 vs 141.5 at 0 dB and 113.9 vs 120.8 at +5 dB; LPIPS +0.010 / +0.014 and PSNR -0.2 / -0.26 dB worse at 0 / +5 dB. Seed 0 showed the same pattern (FID -7.6 / -5.6). REPA passes the 17 Nov rule on both seeds through FID, with no clear loss on DINOv2 or top-1: kept as a DiT lever. It does not close the gap to the CNN (0 dB DINOv2 0.215 vs 0.292, top-1 12.6% vs 22%) |
| 18 Nov | seeds | g-cb3 | **The CNN control replicates.** Seed 1 of the two-stage blind 16-QAM CNN (40k pixel + 10k LPIPS 0.1) vs seed 0, spread set: DINOv2 0.132 / 0.300 / 0.411 vs 0.132 / 0.292 / 0.398 at -5 / 0 / +5 dB; top-1 2.9 / 21.6 / 43.0% vs 3.3 / 21.5 / 42.4%; FID 178 / 119 / 95 vs 180 / 118 / 98. Paired (s1 - s0): top-1 within 1 pt, none significant; top-5 +0.5 / +2.7 / +3.4 (only +5 dB significant); PSNR +0.04 to +0.09 dB and LPIPS +0.002 to +0.004 (significant but tiny). Seed 0's numbers stand as the 128 px CNN reference; the DiT-vs-CNN gaps logged above are well outside the seed spread |
| 19 Nov | B (256 px) | RTX 5060 | **The 256 px DiT converged** (rule fired at 140k; last 0.2% gain at 120k; 14.7 h at 3.1-3.4 it/s once the screen moved to the iGPU). Spread set, 10 steps, -5 / 0 / +5 dB: PSNR 17.0 / 19.7 / 21.0, LPIPS 0.371 / 0.249 / 0.196, DINOv2 0.30 / 0.56 / 0.70, top-1 27 / 81 / 95%, FID 120 / 70 / 51; class kept 78 / 93 / 97% (dump, `results/gen/analysis/p256/report.md`). The 128 px DiT at 0 dB had DINOv2 0.18, top-1 10%, FID 141, but resolution changes the metrics' footing too, so only the 256 px CNN decides. Images: sharp, scene, colour and object kept at 0 dB; it invents text, faces and fine structure (two draws of one received signal differ by 14 / 9.5 / 8.3 grey levels). Training stable (loss jitter 0.8%), validation DINOv2 still +0.009 per 10k steps at the stop. The first-1,000 test set has no FID: the 5060's venv lacked torchmetrics (installed before the spread sets ran) |
| 19 Nov | B (256 px) | RTX 5060 | The 256 px CNN does not fit the 8 GB card at batch 64 (about 12 GB; 24 GB with LPIPS) and crawled at 0.009 it/s for 3 h. Relaunched at 60451b6 with `--grad-accum 2` (8 for the LPIPS stage; CNN only, no batch norm, gradient within 0.03% of the whole batch's): 0.97 it/s. Validation at 12k: PSNR 18.7 / 20.9 / 22.2 dB, DINOv2 0.09 / 0.31 / 0.44 (DiT at the end: 16.5 / 19.2 / 20.6 dB, 0.38 / 0.66 / 0.77); the verdict waits for the LPIPS stage |
| 19 Nov | convergence | RTX 5060 | The 128 px blind 16-QAM pixel CNN at 198k (constant LR, one validation from the patience limit): 40k -> 198k gains PSNR +0.32 / +0.39 / +0.38 dB and validation DINOv2 0.14 -> 0.20 at 0 dB, 0.21 -> 0.30 at +5 dB. The 40k-step budget leaves the CNN well short on semantics |
| 19 Nov | plan | (decision) | Plan for 20 to 29 Nov written into section 6: 128 px stages `cnn16-ft`, `cnn`, `cnn-ft` dropped; C1 (cosine-60k CNN against the converged one) decides whether converged CNNs are affordable; track A as A-D / A-C / A-S / A-P / A-E on 16-QAM over 0 to 20 dB, AWGN and Rayleigh; track B branches on Friday's verdict; quota corrected to 90 h a week |
| 19 Nov | plan | (decision) | All DiT runs at 256 px from now, started without waiting for CNN results (user): A's DiT arms on Kaggle (`a256-ab`, `a256-at` first, on a 4th account, venkatrrr: 120 h a week), seed 1 and REPA of the 256 px DiT on the 5060 after the dump; the 5060's 256 px CNN restarted at 16k after slowing to 0.25 it/s (cause unknown; 1.10 it/s after the restart) |
| 19 Nov | A (256 px) | a256-ab, a256-at (venkatrrr), a256-smoke (subhashhhh), a-smoke (own) | Launched at 268779d. a256-ab / a256-at: A's AWGN blind and told DiT-S at 256 px over 0 to 20 dB, first sessions (`--max-hours 10.5`, `results/gen/p256-a`). a256-smoke: 300-step checks at 256 px of told, SNR-aware transmitter, Rayleigh, `est-energy`, `gain2` and REPA, and the T4's 256 px speed. a-smoke: the same checks at 128 px (code paths only). **a-smoke passed** (COMPLETE, 28 min): every DiT and CNN arm trained, and every evaluation wrote its file (`est-energy`, `est-m2m4`, `gain2`, `offset-5`; Rayleigh, SNR-aware transmitter, specialist) |
| 19 Nov | B (256 px) | RTX 5060 | **Validation DINOv2 is not comparable across loss stages.** At 128 px the LPIPS stage took the CNN's validation DINOv2 at 0 dB from 0.13 to 0.44 in 10k steps, past the converged 128 px DiT's 0.24 at its best step. So the 256 px CNN's pixel stage (0.33 at 20k, against the DiT's 0.44 at 20k and 0.66 at 140k) says nothing about the verdict; it waits for the LPIPS stage and the test set |
| 19 Nov | review | (decision) | Every result re-read; each remaining task given a decision (section 6, "Plan from 19 Nov evening"). Dropped: `cnn16` and C1, A's CNN arms and every other 128 px run. Kept: B and its converged re-check (stages `cnn256-conv`, `cnn256-conv-ft`, `dump256-conv`, spec `p256-conv.json`: the CNN continued from its checkpoint by the DiT's own rule, constant LR and patience 10), and A at 256 px with the B recipe frozen. Optional: REPA and ImageNet-100 pretraining at 256 px. The job registry (`results/gen/kaggle_jobs.json`) gains the 21 jobs since 15 Nov |
| 20 Nov | A (code) | none | **Rayleigh fading corrected** (`GenConfig.fading`, default `block`). Two problems in every Rayleigh run so far: (1) the DiT's semantic and detail streams each drew their own fade, two independent fades per image (a diversity the one-stream CNN did not get); (2) a told receiver was given the average SNR, although it equalises with h and so knows the image's effective SNR, SNR + 10 log10 \|h\|^2. Now one fade per image for every symbol, and told receivers (DiT and CNN) get the effective SNR, clipped to [-20, 40] dB; `receiver_view` offsets and gain errors start from it; transmitters still know only the average. AWGN draws are unchanged (tested). The 128 px Rayleigh runs (g-r1, g-r2, 15 Nov: told = blind, SNR-aware transmitter +0.26 dB at -5 dB) used the old model; their configs now say `fading: legacy`, and their told-vs-blind result is a weak test. Rayleigh smoke at 256 px (`r256-smoke`, own account) first; `scripts/kaggle_queue.py` then pushes the Rayleigh runs (own, subhashhhh) at the 21 Nov reset only if it completes, with the AWGN second sessions and spec0. **`r256-smoke` passed** (COMPLETE at 062019d, 58 min): blind, told and SNR-aware-transmitter DiTs train under block fading, and the `est-energy`, `offset+3` and `gain1` evaluations each change the told receiver's output |
| 20 Nov | A (Kaggle) | `a256-rb-0`, `a256-rt-0`, `a256-p0-0` | Short first sessions on the week's leftover quota (own 3.0 h, subhashhhh 2.1 h, venkat96r 2.6 h left): Rayleigh blind, Rayleigh told and spec0 with `--max-hours` 2.0 / 1.1 / 1.6, pushed 21:14 UTC 19 Nov; the 21 Nov sessions now resume them. `a256-ab-2` moved forward to start when `a256-ab` stops, with `--max-hours 6` (venkatrrr has about 7.6 h left after its two running sessions); `a256-ab-3` added after the reset |
| 20 Nov | B | `cnn256`, `cnn256-ft`, `dump256` (5060) | **B passes** (spec `p256.json`, rule of 17 Nov). The 256 px CNN: pixel stage 40k steps (6.4 h), LPIPS 0.1 stage 10k steps (4.7 h). Spread set, DiT minus CNN, paired, 95% intervals: LPIPS -0.076 / -0.083 / -0.087 and DINOv2 +0.086 / +0.028 [+0.017, +0.038] / +0.031 [+0.023, +0.039] at -5 / 0 / +5 dB; top-1 +11.0 / +9.4 / +5.6 pts; FID 120 vs 174, 70 vs 82, 51 vs 56; PSNR -1.20 / -1.23 / -1.49 dB; class kept equal at 0 and +5 dB (93%, 97%), 78% vs 68% at -5 dB. The DiT wins on both LPIPS and DINOv2 on 55% / 61% of images at 0 / +5 dB. Its high-frequency power is 0.98 of the originals' at 0 dB (CNN 0.18): it restores texture where the CNN blurs. The pixel-only CNN (cnnpx) is far behind on every semantic measure (DINOv2 0.28 at 0 dB). *Seed rule:* 128 px seed spreads (CNN DINOv2 0.008 / 0.013 at 0 / +5 dB, LPIPS 0.004, top-1 1 pt) against the shift that would flip the verdict (an LPIPS gain lost: 0.08, 20x; a clear DINOv2 loss: 0.038 / 0.039, 4.8x / 3.0x; top-1: 13x): every margin is at least 3x, so one seed stands for 24 Nov; the thinnest is DINOv2 at +5 dB, and the 256 px spread is measured by `dit256-s1` later. *Extension rule:* not needed. Next, as pre-registered: the converged CNN (`cnn256-conv` from the 40k checkpoint, constant LR, patience 10, then the LPIPS stage), started 20 Nov 08:00 IST (resumed at step 40,100, 0.92 it/s); `dit256-s1` waits for it. The `~/after_dump.sh` hand-off stalled for 35 min (its `pgrep -f gen_5060.py` matched the tmux server's command line) and was launched by hand |
| 20 Nov | A (Kaggle) | `a256-ab`, `a256-at`, `a256-at-2`, `a256-p20-0` | **AWGN blind converged in one session:** `a256-ab` stopped on patience at 76k steps (best validation loss at 66k; 9.7 h) and ran its spread test (0 / 5 / 10 / 15 / 20 dB: DINOv2 0.40 / 0.66 / 0.75 / 0.78 / 0.79, top-1 57 / 92 / 97 / 98 / 99%, PSNR 18.8 / 20.8 / 21.8 / 22.2 / 22.3 dB), so `a256-ab-2` was skipped. `a256-at` (told) stopped on `--max-hours` at step 67,008; its second session `a256-at-2` was moved forward onto venkatrrr's 8.0 h left this week (`--max-hours 4.5`, `a256-at-3` after the reset if needed), with a short first session of the 20 dB specialist (`a256-p20-0`, 1.3 h; `a256-p20`, `a256-p20-2` after the reset). The short sessions on own / subhashhhh / venkat96r completed (`a256-rb-0` stopped at step 12,309: Rayleigh trains at 1.86 it/s against 2.38 for AWGN) |
| 20 Nov | A (Kaggle) | `a256-at-2`, `a256-ae-awgn` | **AWGN blind against told at 256 px, first look (means only, 1,000 spread images, one seed each):** `a256-at-2` converged at 76k steps (best at 64k), the same stop as blind. Blind / told at 0 / 5 / 10 / 15 / 20 dB: PSNR 18.79 / 18.66, 20.84 / 20.73, 21.80 / 21.75, 22.23 / 22.19, 22.34 / 22.32 dB; DINOv2 0.404 / 0.402, 0.658 / 0.647, 0.753 / 0.747, 0.785 / 0.777, 0.791 / 0.787; top-1 56.9 / 54.0, 91.9 / 91.4, 97.4 / 97.4, 98.2 / 97.6, 98.8 / 98.4%; FID 108 / 109, 61 / 63, 45 / 46, 39 / 41, 39 / 39. Telling the receiver the SNR buys nothing. Paired, told minus blind (`results/gen/analysis/paired_p256a_told_vs_blind_awgn.json`): PSNR -0.125 [-0.152, -0.099] / -0.109 [-0.135, -0.084] / -0.055 [-0.081, -0.029] / -0.044 [-0.066, -0.019] / -0.019 [-0.047, +0.009] dB at 0 / 5 / 10 / 15 / 20 dB; LPIPS +0.001 to +0.002 (significant, tiny); top-1 -2.9 [-6.0, 0.0] at 0 dB and within 1 pt elsewhere; top-5 not significant. The told model is slightly but significantly worse at 0 to 15 dB. That is more than the 128 px seed spread of the means (about 0.01 dB), so it may be real (an SNR input the receiver can read off the signal anyway, at the cost of capacity) or a larger seed spread at 256 px; seed 1 of blind and told would settle it but is not needed for the claim, which needs only that told is not better. Short sessions: `a256-rt-0` stopped at 8,492 steps, `a256-p0-0` at 13,274, `a256-p20-0` at 10,271. `a256-ae-awgn` (venkatrrr, 3.7 h left) evaluates the told model with `est-energy`, `est-m2m4`, `offset2`, `offset5`, `gain2` and the blind one with `gain2`; `gain1` and the Rayleigh set follow next week |
| 20 Nov | A (Kaggle) | `a256-ae-awgn` | **AWGN mismatch evaluations** (paired on the 1,000 spread images, 0 / 5 / 10 / 15 / 20 dB; JSONs `results/gen/analysis/paired_p256a_*`). *Against the blind receiver:* told + `est-energy` -0.11 / -0.11 / -0.06 / -0.06 / -0.11 dB; told + `est-m2m4` -0.08 / -0.30 / -0.28 / -0.29 / -0.27 dB (top-1 -1.4 to -3.0 pts from 5 dB up); told + `offset2` -0.00 / -0.02 / -0.01 / -0.03 / -0.08 dB (equal to blind up to 10 dB); told + `offset5` -0.16 / -0.02 / +0.02 / -0.02 / -0.16 dB. *Against the told receiver with the true SNR:* `est-energy` +0.01 / -0.00 / -0.00 / -0.01 / -0.09 dB, so the energy estimate is as good as the truth up to 15 dB; `offset2` +0.12 / +0.09 / +0.05 / +0.02 / -0.06 dB: told 2 dB more than the truth, the told model does better at 0 to 15 dB, by about its deficit to blind. This suggests (inference) that the told deficit comes from how it uses its SNR input, not from lost capacity. *Gain error of 2 dB* (received amplitude x 10^(2/20)): blind loses -0.43 / -0.63 / -0.83 / -0.91 / -0.95 dB and top-1 -10.7 / -7.6 / -4.7 / -3.1 / -2.7 pts; told loses -0.10 to -0.36 dB against its own true-SNR result. Told minus blind, both with the error: PSNR +0.21 / +0.32 / +0.47 / +0.50 / +0.55 dB, LPIPS -0.033 to -0.044, top-1 +10.1 / +7.8 / +4.8 / +2.8 / +2.2 pts, all clear of 0. **The blind receiver reads the SNR from the received amplitude, so a gain error misleads it; a told receiver keeps the true SNR.** "Needs no SNR" therefore assumes an accurate receive gain; `gain1` (after the reset) and the Rayleigh set (where equalisation sets the gain) size how accurate |
| 20 Nov | B (re-check) | `cnn256-conv` (5060) | A power cut at home: the run was stopped by hand at step 66.5k (checkpoint of 66k kept, with a backup copy) and resumed from 66k at 12:06 UTC. The box itself stayed up. Cost: about 500 steps |
| 21 Nov | A (Kaggle) | `a256-rb`, `a256-rt`, `a256-p20`, `a256-p0`, `a256-tx`, `a256-ae-awgn2` | Pushed by the queue at the 00:05 UTC reset, all at `1d2c63c`; the first four resume their short sessions of 19-20 Nov. `a256-at-3` skipped (`a256-at-2` converged). The queue runner had died unseen on 20 Nov (empty error log, no job affected) and was restarted at 13:03 UTC |
| 21 Nov | A (Kaggle) | `a256-ae-awgn2` | **Gain sweep, AWGN** (paired, 1,000 spread images, 0 / 5 / 10 / 15 / 20 dB; JSONs `results/gen/analysis/paired_p256a_gainsweep_{blind,told}_vs_true_awgn.json` and `paired_p256a_gain{-2,-1,0p5,1}_told_vs_blind_awgn.json`). PSNR change against the model's own true-gain result. *Blind:* -2 dB +0.00 / -0.37 / -0.57 / -0.65 / -0.66; -1 dB +0.09 / +0.05 / -0.05 / -0.09 / -0.09; +0.5 dB -0.09 / -0.14 / -0.16 / -0.16 / -0.16; +1 dB -0.19 / -0.29 / -0.38 / -0.40 / -0.41; +2 dB -0.43 / -0.63 / -0.83 / -0.91 / -0.95. *Told:* -2 dB -0.23 / -0.31 / -0.40 / -0.45 / -0.48; -1 dB -0.07 / -0.08 / -0.10 / -0.11 / -0.12; +0.5 dB about 0 (-0.02 at worst); +1 dB -0.01 / -0.04 / -0.08 / -0.09 / -0.10; +2 dB -0.10 / -0.20 / -0.30 / -0.36 / -0.38 (LPIPS better than at the true gain). All intervals about +-0.03. *Told minus blind under the same error:* -2 dB -0.36 / -0.05 / +0.12 / +0.16 / +0.17; -1 dB -0.29 / -0.25 / -0.11 / -0.07 / -0.05; +0.5 dB -0.04 / +0.02 / +0.09 / +0.09 / +0.12; +1 dB +0.05 / +0.14 / +0.25 / +0.26 / +0.29; +2 dB +0.21 to +0.55. Top-1 at 0 dB, told minus blind: -11 pts at -2 dB, -10 at -1 dB, +5 at +1 dB, +10 at +2 dB. **Reading:** the receivers fail in opposite directions, so yesterday's "told is the robust one" (from +2 dB alone) was one-sided. Too high an amplitude makes the blind receiver read the noise as weaker than it is; too low makes the told receiver's true SNR disagree with the symbols it sees (inference, not tested). In the worst case over +-1 dB, told loses 0.14 dB and blind 0.41 dB. By the Gate A rule the AWGN result already points to "no noise-level knowledge, gain tracking assumed"; Rayleigh, where the gain varies per image, decides it |
| 21 Nov | A (Kaggle) | `a256-p20` | **The 20 dB specialist loses to the blind 0-20 dB model even at 20 dB.** `spec20` (trained only at 20 dB) converged in-session: best validation loss at 36k, then the validation loss rose (0.2139 at 34k to 0.2176 at 54k) until patience stopped it at 56k (5.9 h), so `a256-p20-2` was skipped. It overfits: the blind model's validation loss kept falling to 66k. Evaluated at its best checkpoint, spec20 minus blind, paired on the 1,000 spread images, 0 / 5 / 10 / 15 / 20 dB: PSNR -1.30 / -0.66 / -0.35 / -0.28 / **-0.24 [-0.26, -0.21]** dB; LPIPS +0.060 / +0.009 / +0.005 / +0.007 / +0.008; top-1 -37.7 / -12.9 / -2.8 / -1.3 / -1.2 pts (JSON `paired_p256a_spec20_vs_blind_awgn.json`). One seed, but the 20 dB margin is over 20 times the 128 px seed spread. Reading: training over the SNR range acts as a regulariser that a single-SNR model lacks on this data, so the specialist is no upper bound here (inference). For the paper this strengthens "one blind model for all SNRs"; it also means the specialist comparison should say that the specialist overfits, and `spec0` (venkat96r, running) is the case where a specialist is likeliest to win |
| 21 Nov | B (re-check) | `cnn256-conv` (5060) | **Capped at 140k steps** (the converged DiT's count) instead of waiting for patience: at 132k the validation loss was still falling by about 0.05% per validation (0.008468 at 126k, 0.008445 at 132k), enough to keep resetting the 0.2% rule for hours, while validation PSNR (+0.03 dB per 4k) and DINOv2 (flat, 0.456-0.463 at 0 dB since 118k) had stopped mattering for the verdict. Restarted from its 134k checkpoint. So the CNN pixel stage gets the same step count as the DiT, not convergence by the rule; the write-up says so. The LPIPS stage that follows keeps the patience rule. Also on 21 Nov: the box slept on battery for about 2.5 h after another power cut and resumed by itself |
| 21 Nov | A (Kaggle) | `a256-rt-2`, `a256-rb-2`, `a256-ae-ray-told` | **Rayleigh told converged** in its second session: patience stop at 102k steps, best at 86k (later than AWGN's 64-66k). Spread test, 0 / 5 / 10 / 15 / 20 dB: PSNR 17.62 / 19.55 / 20.96 / 21.67 / 22.13 dB, LPIPS 0.342 / 0.254 / 0.197 / 0.172 / 0.157, DINOv2 0.35 / 0.53 / 0.66 / 0.74 / 0.77, top-1 44 / 72 / 87 / 93 / 97%. `a256-rb-2` sat in Kaggle's queue for 4.2 h (the other accounts' second sessions started at once); re-pushed at 16:27 UTC as version 2 (commit `171d612`, no change to the training code) and it started at once. The Rayleigh told mismatch evaluations (`a256-ae-ray-told`, subhashhhh: est-energy, est-m2m4, offset 2 / 5, gain -2 / -1 / +0.5 / +1 / +2) pushed at the same time; the blind gain evaluations follow when `a256-rb-2` finishes |
| 21 Nov | B (re-check) | `cnn256-conv` (5060) | **Pixel stage done at the 140k cap** (validation loss 0.008427). Spread test against the 40k pixel stage used in B, at -5 / 0 / +5 dB: PSNR 19.24 to 19.59, 21.78 to 22.24, 23.11 to 23.54 dB; LPIPS 0.548 to 0.505, 0.447 to 0.411, 0.402 to 0.371; DINOv2 0.101 to 0.138, 0.277 to 0.335, 0.431 to 0.475; top-1 5.7 to 9.2, 29.6 to 41.5, 57.6 to 67.3%; FID 279 to 243, 184 to 157, 142 to 122. Longer training helps every metric, but the pixel stage stays far behind B's LPIPS-tuned CNN on the perceptual ones (LPIPS 0.332 and DINOv2 0.533 at 0 dB), so the verdict rests on the LPIPS stage now running (`cnn256-conv-ft`, patience 10, 0.66 it/s). If that stage gains as much as the pixel stage did (DINOv2 +0.04 to +0.06), the DiT's DINOv2 lead at 0 and +5 dB (+0.028, +0.031) would go; its LPIPS lead (0.08) would shrink but likely hold. `a256-ae-ray-told` re-pushed after 40 min queued (version 2, `4c682b2`); started at once |
| 22 Nov | paper | (decision) | **Target: a letter-length paper** (characterisation of a constellation-constrained diffusion JSCC without SNR: blind vs told, estimated SNR, gain errors, specialists, against a CNN JSCC and separate coding). Added: (1) a **separate source-channel coding baseline** (`semcom/gen/separation.py`, `scripts/gen_separation.py`): AVIF (libavif 1.3, AV1 intra, speed 4; payload bytes counted, the ~275-byte container fixed) fitted to the bits that M-QAM (4/16/64) with a rate 1/2-5/6 LDPC code (n = 2048 regular (3, dc) PEG, normalised min-sum, 50 iterations) carries in the same 4,096 channel uses, plus a capacity-achieving 16-QAM code as an upper bound; lost images shown as a flat training-mean image; AWGN and block Rayleigh with receiver CSI; the same 1,000 spread images and metrics (checked equal to `Metrics.per_image` to 1e-6 and to torchmetrics FID to 1e-4). Decoder check: QPSK rate 1/2 reaches BLER 1e-2 about 1.7 dB from the QPSK limit, normal for a regular code of this length. (2) Second seeds of the AWGN pair (`a256-ab-s1` on venkatrrr, `a256-at-s1` on subhashhhh after its evaluations, 9 h cap for the quota). (3) `a256-ae-ray-blind` (own, after `a256-rb-2`): the blind Rayleigh gain errors. Planning slip: venkat96r's quota (0.8 h left at 19:00 UTC) ends before `a256-p0-2`'s 10.5 h cap; unless spec0 converges or reaches 150k steps first, that session is cut and resumes from `a256-p0` after the 28 Nov reset |
| 22 Nov | paper | (decision) | **Second seeds dropped** (user): the headline claims rest on paired intervals and margins far above any plausible seed spread, and single-seed results are the norm for JSCC letters. `a256-at-s1` removed from the queue before it started; `a256-ab-s1` (venkatrrr) was already running and was stopped by deleting its notebook (the Kaggle CLI has no cancel); venkatrrr keeps about 16 h of GPU quota until 28 Nov |
| 22 Nov | A (Rayleigh) | `a256-rb` + `a256-rb-2` (own) | **Rayleigh blind converged at 100k** (best 96k). Spread test 0 / 5 / 10 / 15 / 20 dB: PSNR 17.65 / 19.59 / 21.01 / 21.69 / 22.14 dB, top-1 43 / 72 / 88 / 94 / 98%. **Told minus blind, paired:** PSNR -0.034 / -0.038 / -0.043 / -0.016 / -0.015 dB (told never better; first three intervals exclude 0), LPIPS +0.000 to +0.003, top-1 within +-1 pt (all intervals include 0). Same as AWGN: under block fading the receiver needs no SNR (`paired_p256a_told_vs_blind_rayleigh.json`) |
| 22 Nov | A (Rayleigh) | `a256-ae-ray-told` (subhashhhh) | **Rayleigh told, gain errors** (PSNR change against the true gain, 0..20 dB): +2 dB -0.13..-0.43, +1 dB -0.04..-0.13, +0.5 dB -0.01..-0.04, -1 dB -0.03..-0.11, -2 dB -0.15..-0.52. Unlike AWGN, both directions hurt about equally; the worst case over +-1 dB is 0.13 dB. The blind counterpart (`a256-ae-ray-blind`, own account) is running (`paired_p256a_gainsweep_told_vs_true_rayleigh.json`) |
| 22 Nov | A (specialists) | `a256-p0` + `a256-p0-2` (venkat96r) | **spec0 converged at 134k** (best 130k), before the quota ran out. Spec0 minus blind 0-20, paired, AWGN: at 0 dB PSNR **+0.86 dB**, LPIPS -0.024, top-1 **+20.6 pts** (77.5% against 57%); away from 0 dB it loses (5 dB -0.41, 10 dB -1.19, 20 dB -1.69 dB PSNR). So the wide-range model gives up a lot at the bottom of its range, and the told receiver does not win it back (told = blind), so the gap is not about SNR information at the receiver. spec20 lost to blind even at 20 dB (overfit), so the cost of universality sits at low SNR. The SNR-aware transmitter (`a256-tx`, `a256-tx-2` from 28 Nov) is the test of whether SNR at the transmitter recovers it (`paired_p256a_spec0_vs_blind_awgn.json`) |
| 22 Nov | baseline | (this PC) | Channel step crashed at 64-QAM (n = 2048 is not a multiple of 6 bits); fixed in 39f51dd by placing each codeword at a random bit offset in a whole-symbol frame. QPSK and 16-QAM finished: the gap to the limit at BLER 1e-2 is 1.4-1.8 dB (QPSK) and 1.5-2.4 dB (16-QAM). The source step and the queue runner were both killed at 01:40 UTC by a console close event (no reboot or sleep); both relaunched at below-normal priority |
| 22 Nov | A (specialists) | (analysis) | **Is spec0's 0 dB lead partly undertraining?** In the blind 0-20 run, after about 58k steps the 0 dB validation loss kept falling (0.2973 at 54k to 0.2946 at 76k, PSNR@0 18.14 to 18.33) while the 10 and 20 dB losses rose (high-SNR overfit, as in spec20). The average stalled and patience stopped the run at 76k with 0 dB still improving; told shows the same pattern. Spec0's 0 dB loss is 0.2750, so most of the gap is unlikely to close, but the size of the cost of universality needs a run that keeps training. **Pushed `a256-ab-x`** (venkatrrr, input `a256-ab`): blind 0-20 from its 66k best weights, 50k more steps, no patience, evaluated on the final weights (`--eval-checkpoint final`, added to run_gen) |
| 22 Nov | A (Rayleigh) | `a256-ae-ray-told` (rest) | Estimated SNR under block fading, against blind: energy estimate = told (-0.03..-0.05 dB, top-1 within 1 pt); the M2M4 estimator is worse (-0.20..-0.50 dB, -1 to -2 pts), because its moments assume a Gaussian channel. A wrong SNR: +2 dB -> +0.06 dB at 0 dB, about 0 elsewhere; +5 dB -> -0.15 dB at 0 dB, about 0 from 10 dB. **Fading cost** (blind Rayleigh minus blind AWGN, same average SNR): PSNR -1.14 / -1.25 / -0.80 / -0.54 / -0.20 dB, top-1 -14 / -20 / -9 / -4 / -1 pts. Figure `p256a_snr_placement_{psnr,top1}.png` (AWGN and Rayleigh panels; the transmitter arm fills in after `a256-tx-2`) |
| 22 Nov | A (Rayleigh) | `a256-ae-ray-blind` (own) | **Rayleigh blind, gain errors** (PSNR change against its own true-gain result, 0 / 5 / 10 / 15 / 20 dB): +2 dB -0.54 / -0.74 / -0.94 / -1.04 / -1.12; +1 dB -0.24 to -0.47; +0.5 dB -0.11 to -0.19; -1 dB +0.12 to -0.09; -2 dB +0.01 to -1.11. **Told minus blind under the same error:** +1 dB +0.17 to +0.32 dB (top-1 +0.4 to +3.9 pts), +2 dB +0.37 to +0.68 dB (+3.5 to +7.1 pts), -1 dB -0.18 to -0.03 dB, -2 dB -0.19 to +0.58 dB. Worst case over +-1 dB: blind 0.47 dB, told 0.13 dB (`paired_p256a_gainsweep_blind_vs_true_rayleigh.json`, `paired_p256a_gain{2,1,0p5,-1,-2}_told_vs_blind_rayleigh.json`) |
| 22 Nov | **Gate A** | (decision) | **Decided early: every input is in** (the SNR-aware transmitter is a separate question). Rule 1: blind is within 0.1 dB of told with the true gain on both channels (AWGN -0.13 to -0.02 dB, Rayleigh -0.04 to -0.02 dB, told never better; energy-estimated SNR = told). Rule 2: a 1 dB gain error costs the blind receiver up to 0.41 dB (AWGN) and 0.47 dB (Rayleigh), more than SNR knowledge ever gains (0). **Claim: "the receiver needs no noise-level knowledge, given gain tracking".** Corollary for the paper: what a told receiver buys is robustness to gain error, not SNR information (worst case over +-1 dB: told 0.14 / 0.13 dB against blind 0.41 / 0.47 dB) |
| 22 Nov | baseline | (this PC) | **Separation baseline done** (`results/gen/separation`, figure `p256_separation_curves.png`, paired `paired_p256*_separation_vs_*.json`). AVIF + LDPC (n = 2048, PEG (3, dc), min-sum) + QPSK/16/64-QAM on the same 4096 symbols and 1000 images; best scheme per SNR by PSNR (a genie envelope); plus AVIF at the exact 16-QAM capacity. Low-rate QPSK codes (1/8 to 2/5) were added after the first pass failed below 2 dB; regular codes are poor at low rates (gap to the limit 2.3 to 4.5 dB, against 1.4 to 3.0 dB at rate 1/2 and above), so the practical curve is pessimistic below 0 dB and the capacity curve bounds it. **AWGN:** separation wins PSNR everywhere it decodes (practical +2.5 to +7.8 dB over the DiTs; the JSCC is capped by the SD-VAE at 24.7 dB, AVIF reaches 30 dB at 2.5 KB); the DiT wins LPIPS at every SNR (ideal separation +0.29 / +0.20 / +0.11 at -5 / 0 / 5 dB against the -5..5 DiT, +0.03 at 20 dB against the 0..20 DiT); on top-1 the low-SNR DiT beats even ideal separation at -5 and 0 dB (-9.4, -9.5 pts) and practical separation by 27 to 33 pts; from 10 dB top-1 ties (within 1 pt). **Block Rayleigh, no CSI at the transmitter:** the DiT beats separation, ideal included, on LPIPS (0.14 to 0.39) and top-1 (7 to 34 pts) at every SNR; separation wins PSNR only from 5 dB up (+1 to +4 dB). The story for the paper: the diffusion JSCC trades PSNR (VAE-bound) for perceptual quality and graceful degradation, and under fading or below 5 dB it carries more meaning per symbol than any separate design with this codec |
| 22 Nov | **B (re-check)** | `cnn256-conv-ft` (5060) | **B fails the converged re-check.** LPIPS stage capped at 36k (user; validation loss still falling about 0.15% per validation). Spread set, converged CNN minus DiT (-5..5), paired 95% intervals, at -5 / 0 / +5 dB: LPIPS +0.031 / +0.039 / +0.050 (DiT better), DINOv2 -0.008 [-0.019, +0.004] / +0.043 [+0.033, +0.052] / +0.017 [+0.009, +0.024] (CNN better at 0 and +5), top-1 -1.8 / +1.7 / -1.3 pts (all intervals include 0), PSNR +1.42 / +1.57 / +1.77 dB, FID 129.2 vs 120.4 / 59.3 vs 70.2 / 42.9 vs 50.5. Against the 40k+10k CNN of 20 Nov the CNN gained DINOv2 +0.08 / +0.07 / +0.05 and top-1 +9 / +11 / +4 pts. By the rule of 17 Nov (LPIPS gain, no clear DINOv2 or top-1 loss) B fails at 0 and +5 dB. What survives: the DiT's LPIPS lead (0.03 to 0.05) and, at -5 dB, a semantic tie with better LPIPS and FID. Next: `dit256-repa` (REPA 0.5, depth 4) on the 5060 after `dump256-conv`, the first rescue lever in the plan; `dit256-s1` stays dropped (seeds dropped). `paired_p256conv_cnn_vs_dit_spread.json` |
| 22 Nov | B (exploratory) | (protocol, written before any result) | **What does the DiT do better than the converged CNN? Exploratory, after B failed.** The pre-registered verdict (fail) stands and stays the headline. To avoid metric shopping, the full list is fixed here and every metric is reported, win or lose. Systems: DiT-S (-5..5) and the converged CNN (140k + 36k), spread set, 1000 images, -5 / 0 / +5 dB, reconstructions regenerated with the evaluation's seeds (`dump.py --keep 1`). **Full-reference, per image:** DreamSim (human-aligned similarity), DISTS (structure and texture, tolerant to texture resampling), CLIP ViT-L/14 image similarity and retrieval rank among the 1000 originals, ImageNet-1k label agreement with the original (ConvNeXt-L top-1 match, top-5 overlap, Jensen-Shannon divergence of the class distributions), CLIP zero-shot ImageNet-1k agreement, BLIP-large captions of original and reconstruction (CLIP text similarity of the two captions, and CLIP score of the reconstruction against the original's caption relative to the original's own), DETR object detection agreement (label-set F1, and box-matched F1 at IoU 0.5). **No-reference:** CLIP-IQA and BRISQUE. **Distribution:** precision, recall, density and coverage (k = 5) on DINOv2 embeddings. **Content analysis:** the per-image DiT-minus-CNN differences against the original's edge density, high-frequency energy, colourfulness and class. **Rule:** the images are split by position into an exploration half (even) and a confirmation half (odd). A metric counts as a DiT advantage only if the paired 95% interval favours the DiT on both halves at 0 and +5 dB; anything else is reported as exploratory |
| 22 Nov | B (exploratory) | `semantic_metrics.py` (5060), `semantic_report.py` | **What the DiT does better than the converged CNN** (protocol above; report `results/gen/analysis/p256-semantic/report.md`). Confirmed DiT advantages (both halves, 0 and +5 dB): **no-reference quality** (CLIP-IQA 0.83 vs 0.43 at 0 dB, DiT higher on 98% of images; BRISQUE 21.6 vs 25.4), **human-aligned similarity** (LPIPS -0.039 / -0.050; DreamSim -0.005 / -0.006, and -0.041 at -5 dB), and the classifier's probability of the original's ImageNet class (+0.08 / +0.06), which is largely a confidence effect (the CNN's blurred outputs give flatter distributions: entropy 3.35 vs 2.53 at 0 dB). Confirmed CNN advantages: PSNR, DISTS (+0.007), DINOv2 cosine, CLIP zero-shot ImageNet agreement (48.5% vs 39.4% at 0 dB), CLIP score against the original's caption. Mixed or tied at 0 / +5 dB: CLIP image cosine (DiT +0.018 / +0.006), CLIP retrieval, ImageNet top-1 agreement, top-5 overlap, caption similarity, object detection F1. **At -5 dB (outside the rule, both halves):** the DiT wins most semantic measures, including CLIP cosine +0.058, CLIP retrieval 4.7% vs 1.1%, ImageNet top-5 overlap +0.048, caption similarity +0.050 and detected-object F1 +0.043. **The pattern:** the two receivers fail differently. The CNN fails softly (BLIP calls 34% of its -5 dB outputs blurry and 26% paintings, against 2% and 9% for the DiT), so its outputs keep the gist but lose detail and photographic realism. The DiT fails confidently: a realistic image whose object can be substituted (chainsaw to umbrella, gas pumps to coolers, a cassette player to a CD player). By content, the DiT gains most on simple, low-texture scenes (parachute, golf ball, tench) and loses most on complex, many-part objects (chain saw, cassette player, French horn, gas pump; DINOv2 gain falls with edge density, r = -0.14 at 0 dB), while its LPIPS gain grows with edge density (r = +0.26 / +0.43 at 0 / +5 dB): it renders texture convincingly but not always the right object. Claim this supports: at equal semantic fidelity at moderate SNR, the diffusion receiver delivers realistic, sharp images and holds semantics better near the bottom of its SNR range; it does not carry more meaning per symbol |
| 23 Nov | A (specialists) | `a256-ab-x` (venkatrrr) | **The cost of universality is real.** Blind 0-20 continued 50k steps from its 66k weights, no patience, final weights: the 0 dB validation loss plateaus at 0.2937 after about 30k more steps (spec0: 0.2750). Against the original blind 0-20 it gains everywhere (PSNR +0.05 / +0.12 / +0.13 / +0.10 / +0.09 dB, top-1 +6.7 / +2.5 / +0.3 / +0.6 / +0.0 pts at 0..20 dB), so patience on the average loss stopped every study A run a little early; the blind-vs-told comparisons used the same rule for both arms, so the relative claims stand. **Spec0 minus the continued generalist at 0 dB: PSNR +0.81 dB, top-1 +13.9 pts** (from +0.86 dB and +20.6 pts): about a third of the top-1 gap was undertraining, almost none of the PSNR gap. `paired_p256a_spec0_vs_x50k_awgn.json` |
| 23 Nov | B (rescue) | `dit256-repa` (5060) | Running since 22 Nov 10:06 UTC (paused 11:26 to 11:59 for the metric analysis). Validation at 32k against the plain DiT at 32k: DINOv2 -5 / 0 / +5 dB 0.390 / 0.542 / 0.668 against 0.171 / 0.498 / 0.639, PSNR@0 -0.13 dB; at -5 dB it already matches the plain DiT's final value. Caution for the verdict: REPA aligns the DiT with DINOv2 features, so DINOv2-based metrics are partly circular; judge it on the non-DINO semantic metrics of `semantic_metrics.py` (CLIP zero-shot, captions, ImageNet-1k agreement) as well. About 44 h to 140k steps (Wed 25 Nov) |
| 23 Nov | B (exploratory) | (protocol, before computing) | **Can the diffusion receiver flag its own errors?** The DiT fails confidently (substituted objects). From the same received symbols it can draw several reconstructions; their disagreement needs no original. `uncertainty.py`: DiT-S (-5..5), spread set, -5 / 0 / +5 dB, the evaluation's draw plus 4 more. Uncertainty = 1 - mean pairwise cosine between the draws' embeddings, in CLIP space and in DINOv2 space. Errors of the evaluation draw: DINOv2 k-NN class differs from the label; DINOv2 retrieval misses its original; DINOv2 similarity to the original. Reported: AUROC of the uncertainty for each error, cross-space (CLIP uncertainty against DINOv2 errors) as the main number so the two are not measured with the same network; error rate after flagging the most uncertain 10 / 20 %; and whether picking the medoid of the 5 draws improves semantics over the evaluation draw. Also LPIPS-VGG, the CNN's own fine-tuning loss, for both systems, as a check on the DiT's LPIPS-Alex lead |
| 23 Nov | B (exploratory) | `uncertainty.py` (5060) | **Negative on both counts.** (1) **LPIPS-VGG** (the CNN's fine-tuning loss) favours the CNN at every SNR: DiT minus CNN +0.013 / +0.024 / +0.023 (worse), the DiT better on only 34 / 17 / 16% of images. So the DiT's LPIPS lead holds only on the AlexNet variant, which neither system trained on; with DISTS also favouring the CNN, perceptual similarity is mixed (DiT: LPIPS-Alex, DreamSim; CNN: LPIPS-VGG, DISTS), not a DiT win. (2) **Self-flagging:** the pre-specified main test, CLIP-space draw disagreement against DINOv2 errors, has no signal (AUROC 0.38 / 0.40 / 0.48 for class flips at -5 / 0 / +5 dB, below 0.5); flagging the most uncertain images does not lower the error rate, and picking the medoid draw does not help. Disagreement measured with the same network is predictive (DINOv2 draws: AUROC 0.71 / 0.79 / 0.83; draws voting on the k-NN class: 0.87 / 0.88 / 0.82), but that is partly mechanical (if the draws' classes disagree, some draw is wrong) and needs the classifier at the receiver. Robust DiT advantages that remain: realism (sharpness 1.0 vs 0.18 of the originals, CLIP-IQA, BRISQUE), held-out human-aligned DreamSim (small at 0 / +5 dB, large at -5 dB), and semantics at -5 dB. Report `results/gen/analysis/p256-semantic/uncertainty.md` |
| 23 Nov | B (rescue, interim) | `dit256-repa` 96k `best.pt` (5060) | **Interim: REPA turns test B's 0 dB semantic loss into a tie and wins every non-DINOv2 semantic metric.** Copy of `best.pt` at 96k (`results/gen/p256-repa96k`), spread set, 10 steps; converged CNN and plain DiT (140k) as in the re-check. Test set, -5 / 0 / +5 dB: DINOv2 0.403 / 0.610 / 0.714 (plain DiT 0.305 / 0.561 / 0.703, CNN 0.297 / 0.604 / 0.720); top-1 43.9 / 82.6 / 94.1 % (DiT 27.2 / 80.9 / 95.4, CNN 25.4 / 82.6 / 94.1); FID 96.8 / 60.5 / 45.7 (DiT 120.4 / 70.2 / 50.5, CNN 129.2 / 59.3 / 42.9); PSNR 16.89 / 19.34 / 20.70 (-0.16 / -0.39 / -0.32 dB against the plain DiT, about 2 dB below the CNN); LPIPS 0.364 / 0.259 / 0.209 (plain DiT better at 0 / +5 dB). Paired REPA minus CNN under the 22 Nov exploratory protocol (`results/gen/analysis/p256-repa96k/report`; the merged metrics folder files REPA under the `dit` key): DINOv2 cosine moves from CNN advantage to a tie (0 dB +0.006 [-0.004, +0.016]; +5 dB -0.006 [-0.014, +0.002]); new confirmed REPA advantages on non-DINOv2 semantics: CLIP L/14 cosine (+0.029 / +0.010 at 0 / +5 dB), ImageNet-1k top-5 overlap and JS divergence (ConvNeXt-L), caption similarity; kept: LPIPS-Alex, DreamSim, probability of the original class, CLIP-IQA, BRISQUE. The CNN keeps PSNR (gap widens to 1.95 / 2.09 dB), DISTS, CLIP score against the original's caption, and CLIP zero-shot at +5 dB (-0.059 [-0.091, -0.028]); ties: retrieval, ImageNet top-1, detection F1. The FID and non-DINOv2 gains mean REPA's effect is not only alignment to the judge. Not final: 96k of a 150k run, still improving. Training crashed twice with CUDA "unknown error" (17:06 and 17:50 UTC, WSL2; no driver reset in the Windows log; Chrome at the box console was rendering on the same GPU); now in a relaunch loop (`~/repa_semantic2.sh`). |
| 24 Nov | B (rescue, final) | `dit256-repa` (5060) | **Final: REPA wins or ties every meaning metric against the converged CNN, and now also FID.** Converged by the patience rule at 122k (val loss still creeping down by < 0.2% per 10 validations; best = last). 4 CUDA crashes from host RAM pressure, relaunch loop. Test set (spread, 10 steps), REPA / CNN at -5 / 0 / +5 dB: DINOv2 0.431/0.297, 0.635/0.604, 0.728/0.720; retrieval top-1 48.4/25.4, 86.0/82.6, 95.9/94.1%; FID 88.5/129.2, 53.7/59.3, 43.8/42.9; PSNR 16.89/18.46, 19.38/21.29, 20.70/22.79 dB (-1.6 to -2.1 dB, ~0.35 dB below the plain DiT). Paired report (`results/gen/analysis/p256-repa-final/report`, both-halves rule): REPA advantage confirmed on CLIP-IQA, BRISQUE, DreamSim, LPIPS-Alex, CLIP cosine, ImageNet top-5 / JS / p(orig class), caption similarity; CNN advantage on PSNR, DISTS and the CLIP score against the original's caption; DINOv2, CLIP zero-shot, top-1 agreement, detections tie at 0/+5 and favour REPA at -5. Distribution: REPA has higher precision and recall (DINOv2 and CLIP features) at every SNR. Per-image meaning score (z-mean of CLIP, caption, DreamSim, ImageNet JS; not DINOv2): REPA better on 89 / 73 / 66% of images. Worst classes for REPA: gas pump, chain saw, cassette player (confident substitutions); best: tench, parachute, springer. Not redone with REPA: LPIPS-VGG, self-flagging. Deck: `SemCom_Progress_v12_final.pptx` (REPA the only generative receiver; examples by `pick_examples.py`) |
| 26 Nov | plan | (decision) | **Plan from 26 Nov to the 11 Dec freeze written** (top of this document), after the progress meeting and a literature review (`reports/DiT JSCC path to paper.md`, local). Decisions: no 512 px (the 256 px SD-VAE ceiling, DINOv2 0.96 / 25.9 dB, is far above the receiver's 0.728 / 20.7 dB at +5 dB, and neither a 512 px DiT nor a 512 px CNN baseline converges before 11 Dec); more data (ImageNet-100 pretraining, E-P5) is the main performance bet; recipe levers screened at 60k steps on Kaggle (E-P3); analyses for claims C3 to C5 run first on the 24 Nov REPA model. The 5060's code was synced to the repository (backup `~/semcom_code_backup_20261126.tgz` on the box); `run_gen.py` gained `--lr` |
| 26 Nov | E-P2 | `dit256-repa-anneal` (5060) | Started 09:16 UTC: the converged REPA weights, 30k steps, peak LR 5e-5, cosine to 0, then the three test sets. 2.1 it/s, about 4 h of training |
| 26 Nov | E-P2 | `dit256-repa-anneal` (5060) | **Stopped at step 4,800 (about 10:00 UTC), no error in the log** (tmux server gone, box not rebooted). Checkpoint at about 4k steps kept; resume with `python scripts/gen_5060.py dit256-repa-anneal`. **User: the 5060 stays paused until they give the go-ahead.** |
| 26 Nov | E-A7, E-P3 | `e-a7-analog` (own), `e-p3-base` (venkatrrr), `e-p3-repa1` (subhashhhh), at 6a7098b | Pushed to use this week's remaining quota (own 10.2 h, venkatrrr 7.4 h, subhashhhh 6.2 h; venkat96r 0): the analog REPA receiver to convergence (session 1, `--max-hours 8.5`, `results/gen/p256-analog`); the 60k-step 16-QAM REPA screen baseline and its REPA-weight-1.0 variant (`--tag s60k`, `results/gen/p256-screen`, max-hours 5.8 and 4.8). Second sessions `-2` queued in `.kaggle_jobs/queue.json` for 28 Nov 00:05 UTC on the same accounts |
| 26 Nov | (infra) | `dit256-repa-anneal` (5060) | Training slowed in steps after validations (2.4, 1.2, 0.6 it/s): validation peaks at 7.47 GB and the Windows driver spilled GPU memory into system RAM. Fixed with `expandable_segments` and a restart from the 26k checkpoint (2.3 it/s after the 28k validation). A game on the Windows side made it worse earlier |
| 26 Nov | E-P2 | `dit256-repa-anneal` (5060) | **No gain; closed.** Spread set, anneal vs REPA receiver at -5 / 0 / +5 dB: FID 89.3 / 53.9 / 43.9 vs 88.5 / 53.7 / 43.8; LPIPS 0.366 / 0.259 / 0.208 vs 0.363 / 0.258 / 0.207; DINOv2 0.430 / 0.636 / 0.728 vs 0.431 / 0.635 / 0.728; PSNR 16.85 / 19.38 / 20.71 vs 16.89 / 19.38 / 20.70. Validation loss rose from 0.2985 to 0.3007. The receiver was converged; E-P6 needs no anneal |
| 26-27 Nov | E-P1 | `repa-sweep`, `repa-sweep2` (5060) | **Guidance 1.5, 10 steps is the default.** Full table in 3.1. Guidance 1.25 improves every score at equal PSNR; 1.5 is the perceptual optimum (FID 70.9 / 43.0 / 34.3 vs 88.5 / 53.7 / 43.8, CNN 129.2 / 59.3 / 42.9) for -0.15 to -0.36 dB; 1.75 and 2.0 add nothing. 20 and 50 steps are worse than 10 on every score; 5 steps gain 0.5 dB PSNR and lose every perceptual score |
| 26 Nov | E-A2 | `posterior-repa` (5060) | **Under-dispersed sampler.** 1,000 images, 8 draws. Eta 0: one draw 16.89 / 19.38 / 20.70 dB, mean of 2 / 4 / 8 draws +0.74 / +1.18 / +1.42 dB (ideal +1.25 / +2.04 / +2.50), spread / MMSE 0.50. Eta 1: one draw 17.27 / 19.66 / 20.93 dB, mean of 8 +1.07 to +1.17 dB, spread / MMSE 0.36-0.41. Feeds C3: the receiver trades distortion for realism like a posterior sampler, but its draws vary half as much as an exact one's (`results/gen/analysis/posterior_repa.npz` on the 5060) |
| 26 Nov | E-P7 | memory probe (5060) | DiT-S batch 64 REPA: 5.78 GB, 3.99 it/s (checkpointing: 2.54 GB, 3.30 it/s). DiT-B: driver error without checkpointing (does not fit), 4.71 GB and 1.52 it/s with it. DiT-B stages queued after E-P5 with the 80k cap |
| 26 Nov | C1 | `repa-cfg15-metrics` (5060) | Dump at guidance 1.5 done; the metric pass failed 3 times with `CUDA driver error: device not ready` while host RAM was exhausted. Re-queued after `dit256-x100` at batch 16 |
| 26-27 Nov | E-P5 | `dit256-x100` (5060) | Started 22:00 UTC at 1.3 it/s: the 58 GB cache read 1.3 GB/s from disk (8 MB read-around per item). `madvise(MADV_RANDOM)`: 60 MB/s, 1.65 it/s (restart at 2k). One `pread` per item (`Rows`, identical rows on the real cache, about 1.8 ms per item): restart at 4k |
| 27 Nov | E-P3 | code | iREPA (conv projector, spatially normalised target, gamma 0.7, arXiv 2512.10794 Algorithm 1), HASTE (`--repa-stop`), RoPE + qk-norm, logit-normal timesteps; validation always at uniform timesteps. Unit tests for each lever, the defaults (old runs unchanged) and an end-to-end run with all of them. Four screens and their `-2` sessions queued for 28 Nov 00:05 UTC |
| 27 Nov | E-P3 | `val_compare.py` on `e-p3-base` vs `e-p3-repa1` (session 1) | REPA weight 1.0 vs 0.5 at 30-34k: DINOv2 -0.017 / +0.012 / +0.010, PSNR -0.09 / -0.01 / -0.04 dB: within validation noise (the paired gap moves about 0.03 between validations). Decided on the test set after session 2 |
| 27 Nov | (infra) | Kaggle | E-P3/E-A7 `-2` sessions also score the test set at guidance 1.5 (an evaluation-only plan, `--max-hours 0.05`). `kaggle_queue.py --watch` re-pushes sessions that error |
| 27 Nov | (infra) | `dit256-x100` (5060) | **Crashed 4 more times with `CUDA driver error: device not ready`** (at 34k, 48k, 66k, 94k, every 1-2.5 h), each resumed from its checkpoint; the queue gave up after its 5th failure at 07:18 UTC with the pretraining at about 94k of 100k. The error appeared only after `expandable_segments` was turned on (26 Nov), so that setting is the likely cause under WSL. Fix: no allocator setting, activation checkpointing for DiT-S too (peak 5.7 GB with validation, 3.1 it/s instead of 3.8-4.0, same results), retry cap 20, give-ups logged in `~/queue2_gaveup.txt`. A garbage-collection threshold (tried for 10 min) cut the speed to 1.26 it/s |
| 27 Nov | E-P5 | `dit256-x100-ft` (5060) | Started 07:23 UTC from the pretraining's best.pt (step 92k, not the planned 100k; the loss had flattened, constant LR). Validation at 34k vs the converged Imagenette-only REPA receiver's last (122k): DINOv2 0.567 / 0.731 / 0.810 vs 0.545 / 0.706 / 0.793, PSNR 16.54 / 19.09 / 20.53 vs 16.49 / 18.87 / 20.15 dB: ahead on all six, gate D to be decided on the test set. The pretraining itself (mixed data) trailed REPA on validation DINOv2 at equal steps (-0.14 / -0.04 / -0.03 at 88-92k) and led on PSNR |
| 27 Nov | C1 | `repa-cfg15-metrics` (5060) | Done 07:23 UTC (resumed after the failed attempts): `results/gen/analysis/p256-repa-cfg15/metrics` on the 5060; paired report against the CNN to make |
| 27 Nov | (infra) | development PC | **The PC rebooted at 14:35 IST, killing the Kaggle queue runner** (and the session watching the runs). Restarted at 15:26 IST with `--watch`; all 12 jobs for the 28 Nov reset were still queued. A session monitor now alerts on 5060 failures, a missing queue, an unreachable box, a dead runner or a Kaggle error |
| 27 Nov | E-P5, gate D | `dit256-x100-ft` (5060) | **Gate D passes: the extra data helps.** Fine-tuning reached the 60k cap (validation loss flat, 0.28524 to 0.28523 over the last 2k). Spread set, guidance 1.0, extra-data model vs the REPA receiver at -5 / 0 / +5 dB: FID 86.8 / 54.5 / 41.4 vs 88.5 / 53.7 / 43.8; LPIPS 0.361 / 0.249 / 0.196 vs 0.363 / 0.258 / 0.207; DINOv2 0.436 / 0.655 / 0.749 vs 0.431 / 0.635 / 0.728; top-1 50.2 / 89.6 / 96.9 vs 48.4 / 86.0 / 95.9%; PSNR 16.92 / 19.56 / 20.94 vs 16.89 / 19.38 / 20.70 dB. Paired (`paired_spread_x100ft_vs_repa.json`): clear gains in PSNR at 0 / +5 dB (+0.18, +0.24), LPIPS at all three, top-1 and top-5 at 0 dB; nothing clearly worse. The gain is largest at 0 / +5 dB, where the lead over the CNN was thinnest. E-P6 uses the extra data; guided scoring (`x100ft-cfg15`) queued after the DiT-B pretraining |
| 27-28 Nov | E-P7, gate M | `dit256b-x100`, `dit256b-x100-ft` (5060) | **Gate M: DiT-B.** Validation at 26-30k: DiT-B ahead of DiT-S on the same data on every score (DINOv2 +0.15 / +0.17 / +0.14, PSNR +0.31 / +0.31 / +0.24 dB). Pretraining hit the 80k cap still improving (validation loss 0.2908 to 0.2888 over the last 10k). Fine-tune: best at 8k, converged by patience at 24k (validation loss rises after 8k: DiT-B overfits Imagenette's 9.5k images). Spread set, guidance 1.0, DiT-B vs DiT-S (both extra data + fine-tune) at -5 / 0 / +5 dB: FID 77.4 / 47.7 / 38.0 vs 86.8 / 54.5 / 41.4; LPIPS 0.353 / 0.245 / 0.192 vs 0.361 / 0.249 / 0.196; DINOv2 0.475 / 0.682 / 0.772 vs 0.436 / 0.655 / 0.749; top-1 56.6 / 92.9 / 98.3 vs 50.2 / 89.6 / 96.9%; PSNR 17.10 / 19.66 / 21.13 vs 16.92 / 19.56 / 20.94 dB. DiT-S extra-data fine-tune at guidance 1.5: FID 69.0 / 41.9 / 32.2, DINOv2 0.488 / 0.703 / 0.789, PSNR 16.79 / 19.25 / 20.57 |
| 28 Nov | (infra) | Kaggle | **All 12 pushes failed** (`uncommitted changes to tracked files`): plan and stage edits were left uncommitted while waiting for a go-ahead, and `kaggle_jobs.py push` refuses a dirty tree. The week's quota (120 h) went unused until 1 Dec. Rule: never leave tracked changes uncommitted while the runner has jobs due |
| 29 Nov | E-B3 | `cnn256-conv-ft-long` (5060) | Gave up after 20 failures: `CUDA error: out of memory` at its first validation after resuming at 36k, every time. Not re-queued (baseline, lowest priority); the CNN's LPIPS stage stays at 36k |
| 29 Nov-1 Dec | (infra) | 5060 | Queue finished 29 Nov 18:13 UTC; the box was then idle, and down with the rest of the systems until 30 Nov 20:23 UTC |
| 1 Dec | E-P6 | plan | Final receiver = DiT-B + extra data: `bft-cfg15` and `bft-metrics` (the current DiT-B fine-tune at guidance 1.5, full metric list at 1.0 and 1.5), then `dit256b-x100-long` (pretraining continued from 80k to the patience rule, cap 200k, `results/gen/p256-data-long`) and `dit256b-x100-long-ft` (cap 30k). Recipe levers enter only if gate L shows a clear gain worth a from-scratch DiT-B run |
| 1 Dec | C1 | `bft-cfg15`, `bft-metrics` (5060), reports `results/gen/analysis/p256-bft{,-cfg15}/report`, `p256-repa-cfg15/report` | **Headline: the DiT-B extra-data receiver at guidance 1.5 beats the converged CNN on every pre-registered perceptual, realism and meaning metric, confirmed on both halves; only PSNR goes to the CNN; detection and the caption-text score tie.** At -5 / 0 / +5 dB, ours / CNN: LPIPS 0.308 / 0.402, 0.210 / 0.288, 0.167 / 0.246; DISTS 0.213 / 0.266, 0.170 / 0.200, 0.149 / 0.172; DreamSim 0.256 / 0.432, 0.155 / 0.234, 0.118 / 0.172; CLIP cosine 0.749 / 0.623, 0.811 / 0.729, 0.845 / 0.785; p(original class) 0.58 / 0.24, 0.67 / 0.47, 0.70 / 0.57; caption similarity 0.793 / 0.657, 0.843 / 0.782, 0.866 / 0.826; FID 60.4 / 129.2, 37.6 / 59.3, 30.2 / 42.9; PSNR 16.97 / 18.46, 19.37 / 21.29, 20.80 / 22.79 dB. At guidance 1.0 the same model ties DISTS, ImageNet top-1 agreement and CLIP zero-shot. DiT-S REPA at guidance 1.5: every metric but PSNR, detection, zero-shot and the caption-text score (ties). The metric runs at batch 16 match the CNN's batch-32 originals within numerical noise (CLIP-IQA 0.001, BRISQUE 0.008, 2 of 1,000 top-5 sets) |
| 3 Dec | Plan 5.4 (T1, T2b, T3, T7, T10) | `bft-steps`, `bft-analog`, `bft-spec0` queued on the 5060 after `diffcom-div2k` | **T10 (set-level realism on DiffCom's 100 Imagenette images, `results/gen/analysis/diffcom-spread100/extra/report_*.md`; 100 images, so indicative):** DiT-B (1.5) minus DiffCom: KID x1000 10.6 / -0.5 / -2.9 vs 56.6 / 7.8 / 0.7 (clear for DiT-B at every SNR), CMMD x1000 0.89 / 0.50 / 0.36 vs 1.42 / 0.59 / 0.31 (clear at -5 dB, ties above), FID 128 / 85 / 64 vs 224 / 118 / 86. DiffCom minus the CNN: CMMD clear for DiffCom at every SNR (1.42 / 0.59 / 0.31 vs 2.87 / 1.82 / 1.42), KID ties. **T1 test set:** DiffCom states only "100 hold-out validation images" and DiT-JSCC "the same 100 images"; neither publishes the list, and DiffCom's code repository holds only a licence. The closest standard list is DiffPIR's `testsets/imagenet_val_100` (the codebase HiFi-DiffCom builds on): ILSVRC2012_val_00000001 ... 00004159. **13 of those 100 are in DiT-B's pretraining data** (the ImageNet-100 Kaggle mirror merges ImageNet's val images into its classes; our subset holds 1,881 of them), so T1 scores DiT-B on the other 87 and reports the 100 only with that flagged. The images themselves: the official ImageNet val set is needed (the Kaggle mirror sautkin/imagenet1kvalid renames files; ImageNet-100 covers 100 of 1,000 classes); Kaggle's ImageNet competition files need its rules accepted on the website (user). **Stages (plan 5.4):** `bft-steps` (T7: 5 / 20 / 50 steps at guidance 1.5, spread set), `bft-analog` (T2b: the headline DiT-B fine-tuned with analog symbols from its 16-QAM weights, cap 30k, patience 10; run `dit-B-v_cbr48_blind-5to5_repa0.5_ft-analog_s0`), `bft-spec0` (T3: fine-tuned at 0 dB only; `dit-B-v_cbr48_qam16_blind0to0_repa0.5_ft-spec0_s0`); each fine-tune is scored at guidance 1.5 and 1.0 |
| 3 Dec | E-B5 | `diffcom-metrics`, then `diffcom-clic`, `diffcom-div2k` (5060) | **DiffCom, full per-image list on its 100 Imagenette images (`results/gen/analysis/diffcom-spread100/report_*.md`, `pair_dump.py` cuts the CNN and DiT-B to the same images; clear = intervals on all, even and odd images exclude 0).** DiT-B (1.5) minus DiffCom at -5 / 0 / +5 dB, all clear for DiT-B: LPIPS-Alex -0.107 / -0.090 / -0.079, LPIPS-VGG -0.093 / -0.081 / -0.076, DISTS -0.067 / -0.045 / -0.036, DreamSim -0.155 / -0.056 / -0.029, CLIP-IQA +0.29 / +0.21 / +0.19, BRISQUE -7.6 / -7.3 / -6.8, ConvNeXt agreement 83 / 91 / 96% vs 38 / 78 / 78%; CLIP similarity +0.060 / +0.030 (tie at +5 dB), caption similarity +0.115 at -5 dB (ties above); MS-SSIM tie / tie / DiT-B +0.012; PSNR DiffCom by 1.16 / 1.24 / 1.09 dB. DiffCom minus the CNN: DiffCom wins CLIP similarity (+0.06), CLIP-IQA (+0.19 to +0.22) and DreamSim at 0 / +5 dB; the CNN wins PSNR (0.30 / 0.59 / 0.75 dB), MS-SSIM, LPIPS-VGG (by 0.06-0.07), DISTS and ConvNeXt agreement (49 / 86 / 92% vs 38 / 78 / 78%); LPIPS-Alex ties. So DiffCom's ImageNet prior makes the CNN's output look realistic but moves it away from the original's class, and DiT-B beats both on every perceptual and meaning metric. Caveat: Imagenette test images are ImageNet training images, which the prior has seen; DIV2K and CLIC, now running on the 5060 (Kaggle jobs skipped), are the clean comparison. Fix on the way: `ood_report.py` had never been copied to the box (first attempt failed at the report step; the retry finished) |
| 3 Dec | C5 (E-A4), E-B3, E-B5 | `erasure-bft`, `posterior-snr-bft`, `diffcom-metrics` (5060) | **Stream erasure (`results/gen/analysis/erasure_bft.npz`, 500 spread images, DiT-B at guidance 1.5; zero fill, noise fill alike):** erasing half the semantic stream at 0 dB costs 0.5 dB PSNR and +0.04 LPIPS but drops DINOv2 0.73 to 0.49 and class agreement 89 to 74%; half the detail stream costs 1.9 dB and +0.15 LPIPS but DINOv2 only to 0.59 and class to 78%. All of the semantic stream: PSNR 17.2 dB (-2.2), DINOv2 0.15, class 23%; all of the detail stream: PSNR 11.6 dB, LPIPS 0.98, DINOv2 0.04 (the generator has nothing to build on). The same pattern at -5 and +5 dB; at +5 dB the detail stream alone keeps 60% of classes. The semantic stream carries meaning at little pixel cost, the detail stream pixels and part of the meaning. The CNN, erasing a random fraction of all its symbols: 25% costs 2.0 dB and class 79 to 59%, 50% leaves 2% of classes. **Spread vs SNR (`results/gen/analysis/posterior_bft_snr.npz`, 500 images, K = 4, guidance 1.5, the receiver never told the SNR):** per-pixel spread between draws 0.0202 / 0.0104 / 0.0071 / 0.0051 / 0.0038 / 0.0031 / 0.0027 / 0.0025 / 0.0024 from -10 to +10 dB, falling with the draw error (0.052 to 0.0078) and flattening above +5 dB as the error does; spread / MMSE estimate 0.54 to 0.42. The blind receiver's uncertainty tracks the channel. **Decisions (user):** the CNN is not trained to convergence (stopped at 48.8k on the 5060, minutes after it resumed; the paper reports 36k); the full metric list on DiffCom's 100 images (`pair_dump.py`, stage `diffcom-metrics`) |
| 3 Dec | E-B5 (top reviewer attack), C5 | `diffcom-spread` (5060), `posterior-snr-bft` (5060, running) | **DiffCom on 100 Imagenette images (OpenAI 256 px ImageNet prior, HiFi posterior sampling, zeta = gamma = 0.25, our CNN as the operator, adaptive start 256/252/245 steps), paired with the CNN and DiT-B (guidance 1.5) on the same images and channel noise (the CNN reconstructions match the evaluation dump to 1 grey level).** LPIPS-Alex DiffCom / CNN / DiT-B: 0.418 / 0.405 / 0.311 (-5 dB), 0.297 / 0.292 / 0.207 (0 dB), 0.245 / 0.253 / 0.166 (+5 dB); DiT-B minus DiffCom -0.107 [-0.120, -0.095], -0.090 [-0.101, -0.079], -0.079 [-0.090, -0.068]. PSNR DiffCom / CNN / DiT-B: 18.18 / 18.48 / 17.03, 20.77 / 21.36 / 19.52, 22.10 / 22.86 / 21.02. So DiffCom ties the CNN on LPIPS (DiffCom minus CNN +0.013 [+0.001, +0.025], +0.005 [-0.008, +0.018], -0.008 [-0.021, +0.006]) at 0.3-0.75 dB lower PSNR, and DiT-B beats it clearly on LPIPS at a 1.1-1.2 dB PSNR cost, at 0.2 s against 98 s per image. To do: DISTS, DreamSim, CLIP metrics and FID on these 100 (semantic_metrics + extra_metrics). **Speed fix (0f093bd):** without activation checkpointing the guided-diffusion UNet filled the 5060's 8 GB and spilled (74-1,070 s per image, 63 W); PyTorch's non-reentrant checkpointing gives 98 s at 6.8 GB, 132 W. Windows apps holding VRAM (Epic launcher and overlay, WhatsApp, about 100 MB) were stopped at the user's request. **Spread vs SNR (first five SNRs, guidance 1.5, never told the SNR):** spread / MMSE estimate 0.54, 0.48, 0.48, 0.47, 0.44 from -10 to 0 dB; one draw 12.6 to 19.4 dB |
| 3 Dec | decisions (5060 use, user: use it as much as possible for the experiments the paper needs) | `erasure-bft`, `diffcom-spread`, `posterior-snr-bft`, `cnn256-conv-ft-long` (5060); Kaggle at the 5 Dec reset: `e-b5-dc-div2k-a` (venkat96r), `e-b5-dc-div2k-b` (venkatrrr), `e-a7-analog-3` then `e-b5-dc-clic` (own), `e-a1-told-2` (subhashhhh) | The 5060 sat idle from 2 Dec 17:20 to 23:52 UTC (my gap). Queue, in order of what closes claims and reviewer attacks: (1) E-A4 stream erasure (C5; first numbers, 0 dB: erasing all semantic symbols drops DINOv2 0.73 to 0.15 and class agreement 89 to 23% while PSNR falls only 19.4 to 17.2 dB); (2) DiffCom on 100 Imagenette images, moved from Kaggle (top reviewer attack, done two days sooner); (3) the posterior spread from -10 to +10 dB, no SNR told (C5); (4) the CNN's LPIPS stage to the patience rule, from 48.7k. **Bug behind the CNN's out-of-memory (E-B3, 29 Nov) and likely the DiT-B slowdowns:** `validate()` ran without `torch.no_grad()`, so validating the raw weights built an autograd graph for a whole batch; fixed (cbc8416), values unchanged. **E-B3 on Kaggle:** `e-b3-cnn-long` reached 48.7k (validation loss -0.1% per 2k, validation DINOv2 flat at 0.70); `e-b3-cnn-long-2b` was wasted (the attached 36k weights overwrote the 48.7k checkpoint of the input job, so it redid 36k to 44k); the run continues on the 5060 from 48.7k, where the fix makes it fit |
| 2 Dec | E-A5 (C1 out of distribution), E-B5 | `ood-bft` (5060), `e-b5-diffcom-smoke2` (venkatrrr) | **Out of distribution (`results/gen/analysis/ood-{div2k,clic}/report_*.md`; Kodak's host refuses scripted downloads, so CLIC 2020 professional-valid, 41 images, and DIV2K-valid, 100, preprocessed as the training data):** DiT-B (1.5) minus the CNN on DIV2K wins LPIPS-Alex (+0.08 to +0.10), LPIPS-VGG (+0.018 to +0.027), DISTS, DreamSim (+0.08 to +0.15), CLIP similarity (+0.09 to +0.11), caption similarity, CLIP-IQA and (0 / +5 dB) BRISQUE, all clear on both halves; ConvNeXt agreement higher at -5 dB, tied above; the CNN keeps PSNR (by 2.1 / 2.3 / 2.4 dB, a little more than in distribution) and MS-SSIM. CLIC: the same, with ties on BRISQUE at -5 dB and caption similarity at +5 dB. The Imagenette-only DiT-S REPA receiver also beats the CNN on every perceptual, realism and meaning metric out of distribution except ties on LPIPS-VGG and some ConvNeXt agreement. C1 holds beyond Imagenette. **External generative baseline (E-B5, user 2 Dec, option 2):** DiffCom's HiFi posterior-sampling receiver (OpenAI's ImageNet-256 prior via guided-diffusion, MIT, 22e0df8; `scripts/gen_analysis/diffcom_rx.py`) on the CNN's own 16-QAM channel, told the true SNR. Smoke test, 2 images at 0 dB: 19.41 / 18.39 dB vs the CNN's 20.20 / 18.97, LPIPS 0.311 / 0.417 vs 0.359 / 0.391, 138 s per image on a T4. Full runs (100 Imagenette spread images, 100 DIV2K, 41 CLIC, -5 / 0 / +5 dB, about 32 T4-hours) are queued for the 5 Dec reset. Caveat for the Imagenette numbers: its test images are ImageNet training images, so the prior has seen them; DIV2K and CLIC are not in ImageNet |
| 2 Dec | C1 (6.2 complete), C4 part 2 | `extra-metrics-bft`, `consistency-bft` (5060) | **The pre-registered list is complete (`results/gen/analysis/extra-metrics-gpu`).** DiT-B (1.5) vs the CNN, all clear on both halves: LPIPS-VGG (the CNN's own training loss) 0.406 / 0.317 / 0.273 vs 0.443 / 0.331 / 0.279 (ours); KID x1000 14.4 / 4.4 / 2.7 vs 54.2 / 13.4 / 7.0 (ours); CMMD x1000 1.03 / 0.61 / 0.45 vs 3.00 / 1.85 / 1.41 (ours); MS-SSIM 0.654 / 0.785 / 0.842 vs 0.678 / 0.816 / 0.869 (CNN, a pixel metric like PSNR). The recomputed FID matches the evaluation's within 0.2. So ours wins every perceptual and realism metric, the CNN both pixel metrics; detection and the caption-text score tie. **C4 part 2 reverses the plan's hypothesis (`results/gen/analysis/consistency-bft{,-dino}`, 4 draws, guidance 1.5):** the re-encoding residual flags ConvNeXt class flips only weakly (AUROC 0.57-0.66 for the semantic stream, the detail stream at chance), while disagreement between draws flags them: DINOv2 0.75 / 0.75 / 0.75 (sharp flips 0.75 / 0.78 / 0.80), ConvNeXt-class disagreement 0.92 / 0.81 / 0.78 (partly circular: the same classifier defines a flip). Accepting the half with the least DINOv2 disagreement cuts flips 22.3 to 10.4% (-5 dB), 11.0 to 3.4% (0 dB), 8.1 to 3.4% (+5 dB). Split-conformal risk control on it (calibrated on even images, tested on odd): alpha 0.02 accepts 36 / 47 / 42% with 1.2 / 1.2 / 0.6% accepted-and-wrong and 3.3 / 2.6 / 1.4% flips among the accepted; alpha 0.05 accepts 55 / 68 / 85% (6.6% accepted-and-wrong at -5 dB on this split, above the 5% bound, which holds in expectation). Best of 4 draws (lowest residual or most central) barely helps (22.3 to 19.6% at best). The earlier failure of draw disagreement (AUROC 0.38-0.48, 23 Nov) was on the plain DiT-S with CLIP-space disagreement against DINOv2 errors; C4 is restated: the receiver can flag its confident failures from its own draws, not from channel consistency |
| 2 Dec | C3, C4, E-P6 | `posterior-bft` (5060), `failures.py`, `dit256b-x100-long-ft` | **C3 (E-A2 on DiT-B, guidance 1.0, eta 0, K = 8, paired with the CNN, `results/gen/analysis/pd-bft-g1-vs-cnn`):** from one received signal the receiver moves from one draw to the 8-draw mean. At -5 dB the mean beats the CNN on PSNR (+0.11 dB, interval +0.05 to +0.18; not clear on one half) and LPIPS (-0.021, clear), FID 88 vs 129; at 0 / +5 dB the PSNR gap shrinks from 1.6 to 0.23 / 0.24 dB (clear) while LPIPS stays better (-0.010 / -0.021, clear). Mean gain +1.47 / +1.39 / about +1.4 dB vs the ideal +2.50; spread / MMSE 0.50-0.52: under-dispersed. **C4 part 1 (`results/gen/analysis/failures-bft15-vs-cnn`, guidance 1.5):** ConvNeXt class flips 22.4 / 10.9 / 8.1% vs the CNN's 53.6 / 20.6 / 12.0% (clear); of the DiT's flips 56 / 54 / 57% are sharp (CLIP-IQA at least the originals' median) vs 0 / 0 / 2% of the CNN's; sharp-but-wrong images 12.6 / 5.9 / 4.6% vs about 0; DETR object drops -15 / -9 / -6.5 pts vs the CNN, additions tie. **E-P6:** the fine-tune of the pretraining continued to convergence (152k) minus the current DiT-B, guidance 1.5: LPIPS -0.003 to -0.005, PSNR -0.05 to +0.03 dB, top-1 not different, FID 58.7 / 37.0 / 28.9 vs 60.4 / 37.6 / 30.2. Below the replacement rule: the headline stays the current DiT-B; E-P6 is a footnote |
| 2 Dec | decisions (2) | (user: 11 Dec is a target, extend for crucial experiments) | Re-sorted by what the paper needs, not by the date. **Back in, because they close a claim or the top reviewer attacks:** (a) a generative JSCC baseline beyond our own analog arm (the first attack in the 1 Dec assessment): feasibility of DiffJSCC (public code, oracle SNR) or a DiT-JSCC-style analog receiver checked first; (b) C4 in full: failure counts, then the re-encoding consistency detector and split-conformal acceptance; (c) the CNN's LPIPS stage to convergence if its 56k test scores move against 36k (else the 56k result is reported). **Still out, on evidence not time:** HASTE fine-tune, data-matched CNN, second seeds, channel impairments. E-A4 (erasure, C5) after the crucial list |
| 2 Dec | decisions | (review of the state, user: decide, no redundant runs) | **Held-out check (E-A6, `e-a6-heldout`, T4):** the job scored the first 1,000 test images, not all 3,425 (`--eval-images 0` does not reach `evaluate_run`); 708 of them are outside the spread set. On those 708, DiT-B (1.5) minus the CNN: LPIPS -0.091 / -0.079 / -0.080, DINOv2 +0.265 / +0.146 / +0.100, retrieval top-1 67 / 97 / 99% vs 17 / 78 / 94%, PSNR -1.62 / -1.97 / -2.05 dB (all intervals exclude 0); the Imagenette-only DiT-S REPA receiver: LPIPS -0.064 to -0.078, DINOv2 +0.06 to +0.21, PSNR -1.9 to -2.5 dB. Selection on the test set does not explain the headline; no full 3,425 rerun. **E-A2 on DiT-B (`e-a2-bft`, cancelled at 10 of 12 settings, quota):** 8-draw mean gains +1.41 to +1.45 dB at guidance 1.0 and +1.09 to +1.27 dB at 1.5 (ideal +2.50); spread / MMSE 0.50-0.52 and 0.39-0.46: guidance narrows the sampler. From one signal (guidance 1.0, 8-draw mean): PSNR 18.52 / 21.07 / 22.53 dB, LPIPS 0.380 / 0.277 / 0.225, FID 88 / 58 / 47 against the CNN's 18.46 / 21.29 / 22.79, 0.402 / 0.288 / 0.246, 129 / 59 / 43 (not yet paired; summaries in `results/gen/analysis/posterior_bft_summary.txt`). **Decisions:** (1) the headline receiver is the current DiT-B fine-tune; E-P6's fine-tune replaces it only if it is clearly better (paired, both halves) on most perceptual and meaning scores, else it is reported as a note; (2) the HASTE fine-tune is cancelled (+0.13 dB, -0.007 LPIPS on the screens is below what changes the paper, and a third candidate means re-running every analysis); (3) E-B2 (data-matched CNN) is not run: the Imagenette-only DiT-S already beats the CNN on the held-out images, and E-B3 covers the CNN's under-training; (4) no full E-A2 rerun: one targeted run (guidance 1.0, eta 0, K = 8, 3 SNRs, per-image) on the final receiver for paired intervals at the P-D points; (5) E-A4 (erasure) and the channel impairments go to the journal version; (6) next work: the four metrics, E-A3 failure counts from the existing full dumps (CPU), Kodak / DIV2K out-of-distribution test, runtime table, E-A7 analog third session (122k, validation flat), E-B3 second session, E-A1 second session (5 Dec) |
| 1 Dec | E-B3, E-A6, E-A2 | `e-b3-cnn-long` (venkat96r, `-2` queued), `e-a6-heldout` (venkatrrr), `e-a2-bft` (own) | Moved to Kaggle (user: use the accounts for analysis or 5060 runs). **E-B3:** the CNN's LPIPS stage continued from 36k to the patience rule (cap 150k) on a 16 GB T4, where the 5060's out-of-memory at validation does not arise. **Held-out re-score:** DiT-B fine-tune (guidance 1.5 and 1.0), the CNN, and the Imagenette-only DiT-S REPA receiver (1.5) on all 3,425 test images on one T4: the 2,425 images never used for a decision answer selection-on-test, and FID on all 3,425 for E-A6. **E-A2 on DiT-B:** K = 8 draws, eta 0 and 1, guidance 1.0 and 1.5, plus the perception-distortion curve from one signal (blends of one draw and the 8-draw mean). The queue runner now re-attaches an `--input-run` job's weights on a retry |
| 1 Dec | E-P3, **gate L** | `e-p3-base(-2)`, `e-p3-repa1(-2)`, `e-p3-haste`, `e-p3-irepa`, `e-p3-ln` (Kaggle); `e-p3-rope-2` still running (session 1 hit the 10 h cap at 54.9k) | Each minus the 60k baseline, paired, spread set, guidance 1.0 / 1.5 (`results/gen/analysis/paired_spread{,_cfg15}_screens_vs_base.json`). **HASTE (REPA off from 40k):** PSNR +0.11 / +0.15 / +0.11 dB and LPIPS -0.005 / -0.007 / -0.006 at -5 / 0 / +5 dB (guidance 1.0; 1.5 alike), all clear; top-1 -2.7 / +2.0 / +2.0 pts (only +5 dB clear), top-5 at -5 dB -3.3 pts at guidance 1.5 (clear); FID 109.5 / 67.1 / 52.0 vs 112.4 / 67.4 / 54.4 (1.0), 92.5 / 53.5 / 40.1 vs 90.9 / 54.1 / 42.1 (1.5). **REPA 1.0:** worse PSNR (-0.05 to -0.08 dB) and LPIPS (+0.003). **iREPA:** top-1 +4.2 pts at -5 dB (clear at 1.0, not at 1.5) but PSNR -0.06 to -0.08 dB and LPIPS +0.003 at 0 / +5 dB. **Logit-normal timesteps:** LPIPS +0.003 to +0.005, PSNR -0.12 dB at +5 dB, top-1 down. **Decision:** no lever is worth a from-scratch DiT-B (about 30 h); RoPE + qk-norm would also need one, so its result (due about 09:00 UTC) is logged but cannot change this. HASTE's cheap form is queued on the 5060: `dit256b-x100-long-ft-haste`, the E-P6 fine-tune with REPA off throughout, paired against `dit256b-x100-long-ft`; the final receiver is chosen on the test sets and confirmed on the 2,425 held-out test images |
| 1 Dec | E-P6, rule 7 | `dit256b-x100-long` (5060) | **Second slowdown:** the Epic Games Launcher restarted itself on the box at 06:55 UTC (Game Bar also running) and the run fell to 0.56 it/s at 40-80 W, just above the watchdog's 40% bar. All apps but Chrome killed again (user), the run restarted from 92k at 07:03 UTC: 1.32 it/s at 141-145 W. The slow bar is now 50% of the segment's best. Epic keeps relaunching; its start-up entry on the box should be disabled |
| 1 Dec | A (C2) | `a256-tx` + `a256-tx-2` (venkat96r) | **An SNR-aware transmitter buys nothing.** The 16-QAM DiT whose encoders are told the SNR (blind receiver, 0 to 20 dB, AWGN) converged at 70k (best 60k). Minus the blind 0-20 receiver, paired, spread set: PSNR +0.04 dB at 0 dB (interval +0.00 to +0.08), -0.15 / -0.11 / -0.10 / -0.08 dB at 5 / 10 / 15 / 20 dB; LPIPS within 0.002; top-1 within 1.2 pts (no clear difference), top-5 -3.0 pts at 0 dB. With the told receiver, SNR knowledge at neither end helps: C2 now covers both ends (`results/gen/analysis/paired_spread_txsnr_vs_blind0to20.json`) |
| 1 Dec | C1, 6.2 | (check) | **Correction:** the 1 Dec headline row says "every pre-registered metric"; `semantic_metrics.py` does not compute LPIPS-VGG, MS-SSIM, KID or CMMD, four of the 6.2 list. The claim stands only for the metrics computed; the four are added to the analysis suite before any claim is written |
| 1 Dec | E-P6, rule 7 | `dit256b-x100-long` (5060), E-P3 screens (Kaggle) | **Slowdown:** from 84k the DiT-B run fell to 0.43, then 0.11 and 0.04 it/s (from 1.3); the Epic Games Launcher and its overlay on the box held GPU memory, so the run spilled into system memory (GPU at 42 W of 145). Killed the user apps on the box except Chrome (user's request), resumed from 90k at 1.33 it/s (141 W); about 8 h lost. The box watchdog now restarts a stage whose last two STEP speeds are under 50% (first 40%) of the segment's best, or with no STEP line for 20 best step times; these restarts (up to 40 per stage) do not count towards the 20-failure cap. **Screen watcher limit:** Kaggle serves no log for a running notebook, so screen_watch can judge a screen only after a session ends; the single-session screens cannot be stopped early. `e-p3-haste` finished 60k in one session; on validation it is ahead of the baseline on all six scores over 56-60k (DINOv2 +0.015 / +0.035 / +0.005, PSNR +0.12 / +0.12 / +0.23 dB); gate L judges it on the test set |
