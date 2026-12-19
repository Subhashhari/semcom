"""Run generative-JSCC prototype plans: build the data cache, train, evaluate. Resumable.

    python scripts/run_gen.py --stage smoke                      # offline, CPU, ~minutes
    python scripts/run_gen.py --stage week1 --evaluate           # CNN + DiT-S specialists at 0 dB
    python scripts/run_gen.py --stage week2 --evaluate           # 3 specialists + told + blind
    python scripts/run_gen.py --models dit --arms told blind --seeds 0 --steps 40000 --evaluate
    python scripts/run_gen.py --models dit --arms spec0 told --qam 16 --out-dir results/gen/p128-qam --evaluate
    python scripts/run_gen.py --models dit --arms blind --evaluate --sample-steps 1 2 4 --eval-suffix fewstep

Arms: spec<SNR> (a specialist trained at that SNR, e.g. spec0, spec-5), told (one model for
U[min, max] with the SNR in its slot), blind (the same model with a constant in the slot).

Finished runs (history.json present) are skipped; unfinished ones resume from checkpoint.pt.
Runs within one comparison should use the same GPU type, as in the blind study.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from semcom.gen.config import GenConfig  # noqa: E402

STAGES = {
    "smoke": [("dit", "spec0"), ("cnn", "spec0"), ("dit", "blind")],
    "week1": [("dit", "spec0"), ("cnn", "spec0")],
    "week2": [("dit", "spec-5"), ("dit", "spec5"), ("dit", "told"), ("dit", "blind")],
    "baselines": [("cnn", "spec-5"), ("cnn", "spec5"), ("cnn", "told"), ("cnn", "blind")],
}

#: Overrides for the smoke stage: synthetic data, stand-in frozen models, tiny everything.
SMOKE = dict(
    dataset="synthetic", fake_frozen=True, out_dir="results/gen/smoke", steps=30, batch_size=8,
    warmup_steps=5, val_every=15, sample_every=30, ckpt_every=15, log_every=10, num_workers=0,
    eval_images=16, eval_batch=8, eval_snrs=[0.0], sample_steps=[5, 2], cnn_hidden=16,
    det_hidden=16, wandb=False,
)


def arm_config(base: GenConfig, model: str, arm: str, seed: int, refine_from: str = "",
               dit_only: dict | None = None) -> GenConfig:
    """`dit_only`: options that apply to DiT runs only (the auxiliary losses); other models of a
    mixed plan get them switched off. `refine_from` reaches refiner runs only."""
    kw = dict(model=model, seed=seed, refine_from=refine_from if model == "refiner" else "")
    for k, v in (dit_only or {}).items():  # off = the field's default (0.0, "mlp", False, ...)
        kw[k] = v if model == "dit" else GenConfig.__dataclass_fields__[k].default
    if arm.startswith("spec"):
        return base.replace(snr_mode="fixed", snr_train_fixed=float(arm[4:]), **kw)
    if arm in ("told", "blind"):
        return base.replace(snr_mode="snr" if arm == "told" else "blank", **kw)
    raise ValueError(f"unknown arm {arm!r}: spec<SNR>, told or blind")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/gen/p128.yaml"))
    p.add_argument("--stage", choices=sorted(STAGES), default=None)
    p.add_argument("--models", nargs="+", choices=["dit", "cnn", "refiner"], default=None)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--steps", type=int, default=None, help="training steps per run")
    p.add_argument("--dit-size", choices=["S", "B", "L"], default=None)
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="DiT: activation checkpointing (less memory, slower; same results)")
    p.add_argument("--prediction", choices=["eps", "v"], default=None, help="DiT target: noise or velocity")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None,
                   help="CNN: split each batch into this many chunks (same update; for small GPUs)")
    p.add_argument("--qam", type=int, default=None, metavar="M",
                   help="digital: transmit M-QAM symbols (4, 16, 64, ...); default analog")
    p.add_argument("--anneal-period", type=int, default=None, help="digital: quantiser temperature schedule")
    p.add_argument("--max-hours", type=float, default=None, help="per-run wall-clock budget")
    p.add_argument("--patience", type=int, default=None,
                   help="train to convergence: stop after this many validations without a val-loss "
                        "gain above --min-delta (--steps is then a cap)")
    p.add_argument("--min-delta", type=float, default=None, help="relative val-loss gain that counts (0.002)")
    p.add_argument("--lr", type=float, default=None, help="peak learning rate (default: the config's, 1e-4)")
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default=None,
                   help="after warmup: constant (default) or a cosine decay to 0 at --steps")
    p.add_argument("--reg-weight", type=float, default=None,
                   help="DiT: weight of the regression loss (received symbols -> clean latent), W1-R3")
    p.add_argument("--repa-weight", type=float, default=None,
                   help="DiT: weight of the REPA loss (DiT tokens -> DINOv2 patch features), W1-R1")
    p.add_argument("--repa-depth", type=int, default=None, help="DiT: REPA aligns the tokens after this many blocks")
    # E-P3 recipe levers (month plan, 26 Nov); see semcom.gen.config.
    p.add_argument("--irepa", action="store_true",
                   help="DiT + REPA: iREPA (conv projector, spatially normalised DINOv2 target)")
    p.add_argument("--repa-stop", type=int, default=None, help="DiT + REPA: HASTE, REPA off from this step")
    p.add_argument("--qk-norm", action="store_true", help="DiT: RMS-normalise queries and keys per head")
    p.add_argument("--rope", action="store_true", help="DiT: 2-D rotary position embedding on queries and keys")
    p.add_argument("--t-sampling", choices=["uniform", "logit_normal"], default=None,
                   help="DiT: training timestep density (logit-normal: SD3's, mean 0, std 1)")
    p.add_argument("--refine-from", default=None,
                   help="refiner: the CNN run folder to freeze and refine (its settings must match the plan's)")
    p.add_argument("--sanity-steps", type=int, default=None,
                   help="steps of the one-batch overfit check; 0 skips it (the 16-QAM blind CNN stalls in it, g-cb2)")
    p.add_argument("--eval-images", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    p.add_argument("--evaluate", action="store_true", help="evaluate each run after training")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--snr-range", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                   help="training SNR range (dB) of the told / blind arms")
    p.add_argument("--init-from", default=None, help="fine-tune: start from this run folder's weights")
    p.add_argument("--eval-checkpoint", choices=["best", "final"], default=None,
                   help="weights to evaluate: best validation loss (default) or the last step")
    p.add_argument("--train-parts", choices=["all", "transmitter", "receiver"], default=None)
    p.add_argument("--tag", default=None, help="appended to the run name")
    p.add_argument("--eval-snrs", nargs="+", type=float, default=None)
    p.add_argument("--sample-steps", nargs="+", type=int, default=None)
    p.add_argument("--eval-cfg-scale", type=float, default=None,
                   help="with --evaluate: classifier-free guidance scale for DiT sampling (use with --eval-suffix)")
    p.add_argument("--eval-rx", default="true",
                   help="with --evaluate: what the receiver works from: true (default), est-<energy|dd|hybrid|m2m4> "
                        "(told an SNR estimated from the received symbols), offset<dB> (told SNR + dB) or "
                        "gain<dB> (received amplitude off by dB); use with --eval-suffix")
    p.add_argument("--eval-start", type=float, default=1.0,
                   help="with --evaluate, refiner only: start sampling from the CNN's output noised to this "
                        "fraction of the schedule (SDEdit; 1 = from pure noise, the default; use with --eval-suffix)")
    p.add_argument("--eval-subset", choices=["first", "spread"], default="first",
                   help="with --evaluate: first n test images, or n evenly spaced over all classes")
    p.add_argument("--cnn-lpips-weight", type=float, default=None,
                   help="CNN baseline: add this weight x LPIPS(VGG) to the pixel MSE loss")
    p.add_argument("--channel", choices=["awgn", "rayleigh"], default=None,
                   help="channel for training and evaluation (rayleigh: equalised slow fading per image)")
    p.add_argument("--c-sem", type=int, default=None,
                   help="DiT: semantic channels per grid cell (bandwidth split; with --c-det, keep c_sem + c_det "
                        "to keep k; name the run with --tag)")
    p.add_argument("--c-det", type=int, default=None, help="DiT: detail channels per grid cell")
    p.add_argument("--train-fraction", type=float, default=None,
                   help="data-scaling study: train on this class-balanced fraction of the training images")
    p.add_argument("--extra-train", default=None, metavar="DIR",
                   help="add the <class>/<image> files under DIR to the training split (names of the "
                        "dataset's own images are skipped); on Kaggle, a /kaggle/input/<slug> path is "
                        "found wherever the dataset is mounted")
    p.add_argument("--extra-per-class", type=int, default=None, help="cap on extra images per class folder")
    p.add_argument("--encoder-snr", action="store_true",
                   help="DiT: SNR-aware transmitter (FiLM on the SNR in both encoders)")
    p.add_argument("--eval-suffix", default="",
                   help="with --evaluate: write eval-<suffix>.json (at --eval-snrs / --sample-steps), "
                        "keeping a run's main eval.json; for re-evaluating finished runs")
    args = p.parse_args()
    # Checked here as well as in evaluate_run, so a --dry-run (kaggle_jobs push) catches it (g-g1).
    if args.eval_suffix and not all(c.isalnum() or c == "-" for c in args.eval_suffix):
        p.error(f"--eval-suffix must be letters, digits and '-', got {args.eval_suffix!r}")

    overrides = {"steps": args.steps, "dit_size": args.dit_size, "prediction": args.prediction, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                 "max_hours": args.max_hours, "eval_images": args.eval_images,
                 "out_dir": args.out_dir, "data_root": args.data_root, "wandb_mode": args.wandb_mode,
                 "anneal_period": args.anneal_period, "init_from": args.init_from,
                 "eval_checkpoint": args.eval_checkpoint,
                 "train_parts": args.train_parts, "tag": args.tag, "eval_snrs": args.eval_snrs,
                 "sample_steps": args.sample_steps, "encoder_snr": args.encoder_snr or None,
                 "channel": args.channel, "c_sem": args.c_sem, "c_det": args.c_det,
                 "train_fraction": args.train_fraction, "extra_train": args.extra_train,
                 "extra_per_class": args.extra_per_class, "sanity_steps": args.sanity_steps,
                 "lr_schedule": args.lr_schedule, "repa_depth": args.repa_depth,
                 "patience": args.patience, "min_delta": args.min_delta, "lr": args.lr,
                 "grad_checkpoint": args.grad_checkpoint or None}
    dit_only = {k: v for k, v in (("reg_weight", args.reg_weight), ("repa_weight", args.repa_weight),
                                  ("repa_proj", "irepa" if args.irepa else None), ("repa_stop", args.repa_stop),
                                  ("qk_norm", args.qk_norm), ("rope", args.rope),
                                  ("t_sampling", args.t_sampling)) if v}
    if args.snr_range:
        overrides.update(snr_train_min=args.snr_range[0], snr_train_max=args.snr_range[1])
    if args.qam:
        overrides.update(digital=True, modulation_order=args.qam)
    if args.stage == "smoke":
        overrides = {**SMOKE, **{k: v for k, v in overrides.items() if v is not None}}
    base = GenConfig.from_yaml(args.config, **overrides)

    if args.stage:
        pairs = STAGES[args.stage]
    elif args.models and args.arms:
        pairs = [(m, a) for m in args.models for a in args.arms]
    else:
        p.error("give --stage, or both --models and --arms")
    if any(m == "refiner" for m, _ in pairs) != bool(args.refine_from):
        p.error("--refine-from is needed for, and only with, refiner runs")
    cfgs = [arm_config(base, m, a, s, args.refine_from or "", dit_only) for s in args.seeds for m, a in pairs]
    if args.cnn_lpips_weight is not None:
        if not any(c.model == "cnn" for c in cfgs):
            p.error("--cnn-lpips-weight needs a CNN run in the plan")
        cfgs = [c.replace(cnn_lpips_weight=args.cnn_lpips_weight) if c.model == "cnn" else c for c in cfgs]

    names = [c.run_name for c in cfgs]
    if len(set(names)) != len(names):
        raise SystemExit("run-name collision in the plan; refusing to run")
    print(f"{len(cfgs)} runs (steps={base.steps}, dataset={base.dataset}, cache={base.cache_dir}):")
    for c in cfgs:
        state = "done " if (c.run_dir / "history.json").exists() else (
            "part " if (c.run_dir / "checkpoint.pt").exists() else "     ")
        print(f"  {state}{c.run_name:34s} k={c.k} -> {c.run_dir}")
    if args.dry_run:
        return

    from semcom.gen.evaluate import evaluate_run
    from semcom.gen.train import train

    for i, cfg in enumerate(cfgs, 1):
        print(f"\n--- [{i}/{len(cfgs)}] {cfg.run_name}", flush=True)
        if not (cfg.run_dir / "history.json").exists():
            if train(cfg) is None:
                print("stopped by max_hours; rerun the same plan to resume")
                continue
        else:
            print("already trained; skipping")
        tail = f"-{args.eval_suffix}" if args.eval_suffix else ""
        if args.evaluate and not (cfg.run_dir / f"eval{tail}.json").exists():
            evaluate_run(cfg.run_dir, eval_images=args.eval_images, external=cfg.dataset != "synthetic",
                         snrs=args.eval_snrs, steps_list=args.sample_steps, suffix=args.eval_suffix,
                         subset=args.eval_subset, cfg_scale=args.eval_cfg_scale, start=args.eval_start,
                         rx=args.eval_rx)


if __name__ == "__main__":
    main()
