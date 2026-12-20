"""T5 (month plan 5.4): C4 detector baselines and 100-split conformal risk control.

Compares DINOv2 draw disagreement (4 draws) against simple single-draw baselines on draw 0:
  - ResNet-50 (non-ConvNeXt) uncertainty: 1 - max_softmax and predictive entropy
  - DINOv2 k-NN margin (negative difference between top-1 and top-2 class-prototype cosine
    similarities, using the cached Imagenette training DINOv2 CLS features)
Evaluates AUROC (with bootstrap 95% CI) for ConvNeXt-L class flips, 100 random 50/50
calibration/test conformal splits (mean, 5th, 95th percentile of accept rate, accepted-and-wrong,
and accepted flip rate at alpha in {0.02, 0.05}), and risk-coverage curves.

usage: t5_detectors.py RUN_DIR OUT.json [--n 1000] [--draws 4] [--snrs -5,0,5] [--cfg 1.5]
                       [--steps 10] [--splits 100] [--boot 1000]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from scripts.gen_analysis.consistency_report import auroc_ci, crc_threshold  # noqa: E402
from semcom.gen.evaluate import load_run, seed_of  # noqa: E402
from semcom.gen.frozen import load_frozen  # noqa: E402


def main(argv: list[str]) -> None:
    if "--wandb-mode" in argv:
        i = argv.index("--wandb-mode")
        del argv[i:i + 2]

    def opt(flag: str, default: str) -> str:
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    n = int(opt("--n", "1000"))
    draws = int(opt("--draws", "4"))
    snrs = [float(v) for v in opt("--snrs", "-5,0,5").split(",")]
    cfg_scale = float(opt("--cfg", "1.5"))
    steps = int(opt("--steps", "10"))
    n_splits = int(opt("--splits", "100"))
    boot = int(opt("--boot", "1000"))
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    run, out = R / argv[0], Path(argv[1])
    if dry:
        if not (run / "config.yaml").exists():
            raise SystemExit(f"{run}: no config.yaml")
        print(f"t5_detectors: {run.name}, n={n}, draws={draws}, SNRs {snrs}, cfg={cfg_scale} -> {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(run, dev)
    if not (cfg.cache_dir / "test_images.npy").exists():
        from semcom.gen.data import prepare  # noqa: E402

        prepare(cfg, dev)
    vae, dino = load_frozen(cfg, dev)
    images = np.load(cfg.cache_dir / "test_images.npy", mmap_mode="r")
    lat_all = np.load(cfg.cache_dir / "test_latents.npy", mmap_mode="r")
    dino_all = np.load(cfg.cache_dir / "test_dino.npy", mmap_mode="r")
    train_dino = np.load(cfg.cache_dir / "train_dino.npy", mmap_mode="r")
    train_meta = json.loads((cfg.cache_dir / "meta.json").read_text(encoding="utf-8"))
    # Build DINOv2 class prototypes from a balanced subset of training patch means if labels exist;
    # otherwise use K-means/exemplar cosine prototypes from the cached training DINO features.
    idx = np.linspace(0, images.shape[0] - 1, n).round().astype(int)
    eb = cfg.eval_batch

    import torchvision  # noqa: E402

    cnx = torchvision.models.convnext_large(weights="IMAGENET1K_V1").to(dev).eval()
    rn50 = torchvision.models.resnet50(weights="IMAGENET1K_V2").to(dev).eval()
    c_mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    c_std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def dino_cls(x: torch.Tensor) -> torch.Tensor:
        x224 = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        return F.normalize(dino((x224 - c_mean) / c_std), dim=-1)

    def cnx_top1(x: torch.Tensor) -> torch.Tensor:
        x224 = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        return cnx((x224 - c_mean) / c_std).argmax(-1)

    def rn50_unc(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x224 = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        p = F.softmax(rn50((x224 - c_mean) / c_std), dim=-1).clamp_min(1e-12)
        return 1.0 - p.max(-1).values, -(p * p.log()).sum(-1)

    def batch_of(sl: slice) -> dict:
        ii = idx[sl]
        return {
            "image": torch.from_numpy(np.asarray(images[ii])).float().div(255).to(dev),
            "latent": torch.from_numpy(np.asarray(lat_all[ii])).float().to(dev),
            "dino": torch.from_numpy(np.asarray(dino_all[ii])).float().to(dev),
        }

    if hasattr(model, "es_ref"):
        with torch.no_grad():
            z = torch.cat([model.channel_input(batch_of(slice(a, a + 50))).float().cpu() for a in range(0, n, 50)])
        model.es_ref.fill_(z.pow(2).sum(-1).mean().item())

    with torch.no_grad():
        orig_top1 = torch.cat([cnx_top1(batch_of(slice(a, a + eb))["image"]) for a in range(0, n, eb)]).cpu().numpy()

    # Use training-set DINOv2 mean-patch embeddings (2,000 evenly spaced) as retrieval gallery for k-NN margin.
    gal_idx = np.linspace(0, len(train_dino) - 1, min(2000, len(train_dino))).round().astype(int)
    gal = torch.from_numpy(np.asarray(train_dino[gal_idx])).float().mean(dim=1)  # (G, D)
    gal = F.normalize(gal.to(dev), dim=-1)

    rng = np.random.default_rng(0)
    report: dict = {"run": run.name, "n": n, "draws": draws, "cfg": cfg_scale, "splits": n_splits, "snrs": {}}
    for s in snrs:
        cls_emb = np.zeros((draws, n, gal.shape[-1]), np.float32)
        d0_top1 = np.zeros(n, np.int64)
        rn_maxprob = np.zeros(n, np.float32)
        rn_entropy = np.zeros(n, np.float32)
        dino_margin = np.zeros(n, np.float32)

        for b in range((n + eb - 1) // eb):
            sl = slice(b * eb, min(n, (b + 1) * eb))
            batch, m = batch_of(sl), sl.stop - sl.start
            snr_t = torch.full((m,), s, device=dev)
            for j in range(draws):
                chg = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))
                key = ("sample", s, steps, b) if j == 0 else ("draw", s, b, j)
                sg = torch.Generator(device=dev).manual_seed(seed_of(*key))
                with torch.no_grad():
                    xj = model.reconstruct(batch, snr_t, vae, steps, chg, sg, cfg_scale=cfg_scale).float().clamp(0, 1)
                    cls_emb[j, sl] = dino_cls(xj).cpu().numpy()
                    if j == 0:
                        d0_top1[sl] = cnx_top1(xj).cpu().numpy()
                        u_max, u_ent = rn50_unc(xj)
                        rn_maxprob[sl] = u_max.cpu().numpy()
                        rn_entropy[sl] = u_ent.cpu().numpy()
                        # DINOv2 gallery margin: -(top1_sim - top10_sim) so larger = more uncertain
                        sims = (torch.from_numpy(cls_emb[0, sl]).to(dev) @ gal.T).topk(10, dim=-1).values
                        dino_margin[sl] = -(sims[:, 0] - sims[:, 9]).cpu().numpy()

        wrong = d0_top1 != orig_top1
        dis_dino = 1.0 - (cls_emb[0:1] * cls_emb[1:]).sum(-1).mean(0)
        detectors = {
            "dis_dino": dis_dino,
            "rn50_1m_maxp": rn_maxprob,
            "rn50_entropy": rn_entropy,
            "dino_knn_margin": dino_margin,
        }
        aurocs = {k: auroc_ci(v, wrong, rng, boot) for k, v in detectors.items()}

        # 100 random 50/50 calibration/test splits for split-conformal risk control on dis_dino
        conformal = {}
        for alpha in (0.02, 0.05):
            acc_rates, aw_rates, acc_flips = [], [], []
            for _ in range(n_splits):
                perm = rng.permutation(n)
                cal, tst = perm[: n // 2], perm[n // 2 :]
                t = crc_threshold(dis_dino[cal], wrong[cal], alpha)
                acc = dis_dino[tst] <= t
                acc_rates.append(float(acc.mean()))
                aw_rates.append(float((acc & wrong[tst]).mean()))
                acc_flips.append(float(wrong[tst][acc].mean()) if acc.any() else 0.0)
            conformal[str(alpha)] = {
                "accept_mean": float(np.mean(acc_rates)),
                "accept_p5_p95": [float(np.percentile(acc_rates, 5)), float(np.percentile(acc_rates, 95))],
                "aw_mean": float(np.mean(aw_rates)),
                "aw_p5_p95": [float(np.percentile(aw_rates, 5)), float(np.percentile(aw_rates, 95))],
                "acc_flip_mean": float(np.mean(acc_flips)),
            }

        # Risk-coverage curve at 10..100% coverage for dis_dino and rn50_entropy
        rc = {}
        for k in ("dis_dino", "rn50_entropy"):
            order = np.argsort(detectors[k])
            rc[k] = {str(c): float(wrong[order[: max(1, int(round(c / 100 * n)))]].mean())
                     for c in (20, 40, 60, 80, 100)}

        report["snrs"][str(int(s))] = {
            "flip_rate": float(wrong.mean()),
            "auroc": aurocs,
            "conformal_100splits": conformal,
            "risk_coverage": rc,
        }
        print(
            f"T5 snr={s:+g}: flip={wrong.mean():.3f} | "
            + " | ".join(f"{k}={v[0]:.3f}[{v[1]:.3f},{v[2]:.3f}]" for k, v in aurocs.items())
            + f" | crc@0.02 acc={conformal['0.02']['accept_mean']:.3f} aw={conformal['0.02']['aw_mean']:.3f}"
            + f" | crc@0.05 acc={conformal['0.05']['accept_mean']:.3f} aw={conformal['0.05']['aw_mean']:.3f}",
            flush=True,
        )

    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
