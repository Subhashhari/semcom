"""E-A6: decoding time per image on this GPU, for the runtime table. GPU job (the 5060).

    python scripts/gen_analysis/runtime.py OUT.json SPEC [SPEC ...] [--steps 1,2,5,10,20,50] [--batches 1,50] [--reps 5]

SPEC: RUN_DIR or RUN_DIR@G (guidance G). For each batch size and (DiT) step count: the receiver's time
per image from received symbols to pixels (the DiT's sampler and the VAE decoder; the CNN's decoder),
median of REPS timed calls after a warm-up, torch.cuda.synchronize() around each. The transmitter
(and, for the DiT, the DINOv2 features) is timed separately. Real Imagenette test images (the
spread set's first batch) at 0 dB. Writes OUT.json and prints a table.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))


def main(argv):
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    steps_l = [int(v) for v in opt("--steps", "1,2,5,10,20,50").split(",")]
    batches = [int(v) for v in opt("--batches", "1,50").split(",")]
    reps = int(opt("--reps", "5"))
    if "--wandb-mode" in argv:
        i = argv.index("--wandb-mode")
        del argv[i:i + 2]
    out, specs = R / argv[0], argv[1:]

    import torch

    from semcom.gen.evaluate import load_run
    from semcom.gen.frozen import load_frozen
    from semcom.gen.model import to_symbols  # noqa: F401  (import check)

    dev = torch.device("cuda")
    res = {"device": torch.cuda.get_device_name(0), "rows": []}

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    for spec in specs:
        run, _, g = spec.partition("@")
        guidance = float(g) if g else 1.0
        model, cfg = load_run(R / run, dev)
        vae, dino = load_frozen(cfg, dev)
        imgs = np.load(cfg.cache_dir / "test_images.npy", mmap_mode="r")
        dino_all = np.load(cfg.cache_dir / "test_dino.npy", mmap_mode="r")
        idx = np.linspace(0, imgs.shape[0] - 1, 1000).round().astype(int)[:max(batches)]
        x_all = torch.from_numpy(np.asarray(imgs[idx])).float().div(255).to(dev)
        d_all = torch.from_numpy(np.asarray(dino_all[idx])).float().to(dev)
        name = Path(run).name + (f"@g{guidance:g}" if g else "")
        generative = cfg.model != "cnn"
        for b in batches:
            x, d = x_all[:b], d_all[:b]
            snr = torch.zeros(b, device=dev)
            with torch.no_grad():
                if generative:
                    t_tx = timed(lambda: model.transmit({"image": x, "dino": dino(x, cfg.grid)[0].float()}))
                    y_s, y_d, told = model.received_rx({"image": x, "dino": d}, snr)
                    for st in steps_l:
                        t_rx = timed(lambda: vae.decode(model.sample_latent(y_s, y_d, told, st, None, 0.0, guidance).float()))
                        res["rows"].append({"run": name, "batch": b, "steps": st, "tx_ms": 1e3 * t_tx / b, "rx_ms": 1e3 * t_rx / b})
                        print(f"{name} batch {b} steps {st}: transmitter {1e3 * t_tx / b:.2f} ms, receiver {1e3 * t_rx / b:.2f} ms per image", flush=True)
                else:
                    z = model.jscc.transmit(x, snr)
                    t_tx = timed(lambda: model.jscc.transmit(x, snr))
                    t_rx = timed(lambda: model.jscc.decode(z, snr, z))
                    res["rows"].append({"run": name, "batch": b, "steps": None, "tx_ms": 1e3 * t_tx / b, "rx_ms": 1e3 * t_rx / b})
                    print(f"{name} batch {b}: transmitter {1e3 * t_tx / b:.3f} ms, receiver {1e3 * t_rx / b:.3f} ms per image", flush=True)
        del model, vae, dino
        torch.cuda.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
