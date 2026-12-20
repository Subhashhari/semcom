"""T6, second half (month plan): is the draw spread an SNR estimator, and how good is it against the
estimators a receiver could run on the received symbols themselves? CPU job (no diffusion).

posterior.py (job bft-snr-spread, results/gen/analysis/posterior_bft_snr.npz) saved the per-image
spread of K = 4 draws at -10 to +10 dB on the 500 class-spread images; the receiver is never told the
SNR. This script rebuilds the same images' transmitted 16-QAM symbols with the same model, sends them
through AWGN at the same SNRs and applies the study-A estimators of semcom.snr_estimation per image:
    energy   mean|y|^2 - E_s            (E_s = es_ref, the mean energy sent on these images, as evaluate)
    dd       decision-directed residual to the nearest constellation point
    hybrid   mean|y|^2 - mean|Q(y)|^2
    m2m4     moment estimator, with the uniform 16-QAM kurtosis 1.32 (m2m4) and with the kurtosis of
             the symbols this transmitter actually sends (m2m4_emp, a constant the receiver can know)
Each gives an SNR in dB (unclipped; a failed estimate is +inf). The channel noise is drawn from the
evaluation's seeds on a CPU generator, so it is a different realisation from the GPU job's: the
images and SNRs are paired with the spreads, the noise is not (each estimator is scored against
the nominal SNR, which needs no pairing).

Saves OUT.npz: index (N,), es_ref, kurt_emp, energy_img (N,) the energy each image sent, and per
cue and SNR est_<cue>_<snr> (N,).

usage: spread_snr_estimators.py RUN_DIR OUT.npz [--n 500] [--snrs -10,-7.5,...,10]
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from semcom.gen.data import _split_paths, load_image  # noqa: E402
from semcom.gen.evaluate import load_run, seed_of  # noqa: E402
from semcom.gen.frozen import FrozenDINO  # noqa: E402
from semcom.gen.model import to_symbols  # noqa: E402
from semcom.snr_estimation import QAM_KURTOSIS, implied_snr_db  # noqa: E402

argv = sys.argv[1:]


def opt(flag, default):
    if flag in argv:
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


n = int(opt("--n", "500"))
snrs = [float(v) for v in opt("--snrs", "-10,-7.5,-5,-2.5,0,2.5,5,7.5,10").split(",")]
run, out = R / argv[0], Path(argv[1])
torch.set_num_threads(os.cpu_count() or 1)
dev = torch.device("cpu")
model, cfg = load_run(run, dev)
dino = FrozenDINO(cfg.dino_model, cfg.dino_input).to(dev).eval()
paths = _split_paths(cfg)["test"]
idx = np.linspace(0, len(paths) - 1, n).round().astype(int)  # = evaluate --subset spread
eb = cfg.eval_batch

batches = []
with torch.no_grad():
    for b in range((n + eb - 1) // eb):
        sl = slice(b * eb, min(n, (b + 1) * eb))
        x = torch.from_numpy(np.stack([load_image(paths[i], cfg.image_size) for i in idx[sl]])).float() / 255
        batch = {"image": x, "dino": dino(x, cfg.grid)[0]}
        batches.append(batch)
        print(f"encoded {sl.stop}/{n}", flush=True)
    z = torch.cat([model.channel_input(bt).float() for bt in batches])  # (N, k, 2)
energy_img = z.pow(2).sum(-1).mean(1)
model.es_ref.fill_(energy_img.mean().item())  # as evaluate, dump.py and posterior.py
es = float(model.es_ref.item())
r2 = z.pow(2).sum(-1)
kurt_emp = float(r2.pow(2).mean() / r2.mean().pow(2))
points = model.quantiser.points
print(f"es_ref {es:.4f}; per-image energy {energy_img.min():.4f}..{energy_img.max():.4f}; "
      f"kurtosis sent {kurt_emp:.3f} (uniform 16-QAM {QAM_KURTOSIS[16]})", flush=True)

res = {"index": idx, "es_ref": es, "kurt_emp": kurt_emp, "energy_img": energy_img.numpy(), "snrs": np.array(snrs)}
cues = {"energy": ("energy", None), "dd": ("dd", None), "hybrid": ("hybrid", None),
        "m2m4": ("m2m4", QAM_KURTOSIS[16]), "m2m4_emp": ("m2m4", kurt_emp)}
for s in snrs:
    est = {c: [] for c in cues}
    with torch.no_grad():
        for b, bt in enumerate(batches):
            m = bt["image"].shape[0]
            g = torch.Generator(device=dev).manual_seed(seed_of("channel", s, b))
            y_s, y_d, _ = model.received_rx(bt, torch.full((m,), s), g)
            y = torch.cat([to_symbols(y_s), to_symbols(y_d)], dim=1).float()
            for c, (cue, kurt) in cues.items():
                e, _ = implied_snr_db(cue, y, points, es, kurt, clip=None)
                est[c].append(e)
    for c in cues:
        v = torch.cat(est[c]).numpy()
        res[f"est_{c}_{s:g}"] = v
        fin = np.isfinite(v)
        print(f"{s:+5.1f} dB {c:9s} mean {v[fin].mean():+6.2f} dB, RMSE {np.sqrt(((v[fin] - s) ** 2).mean()):.3f} dB, "
              f"failed {(~fin).mean():.3f}", flush=True)
    np.savez_compressed(out, **res)
print("wrote", out)
