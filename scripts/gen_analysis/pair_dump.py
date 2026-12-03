"""Build a dump folder for a subset of images, so the metric scripts can pair systems scored on
different numbers of images (3 Dec: DiffCom decoded 100 of the 1,000 spread images). CPU only.

    python scripts/gen_analysis/pair_dump.py OUT_DIR ORIGINAL.npz INDEX_FROM.npz KEY__SNR=FILE.npz ...

INDEX_FROM.npz's `index` (dataset indices) picks the images; a file without `index` (the
out-of-distribution dumps, ood.py) is taken to hold images 0, 1, ... in order. ORIGINAL.npz (a dump's _original.npz,
with `image` and `index`) gives the originals; every FILE.npz (with `recon` and `index`) is cut to the
same images in the same order and written as OUT_DIR/KEY__SNR.npz; the originals as
OUT_DIR/_original.npz. Fails if any image is missing from any file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def select(f: Path, idx: np.ndarray, key: str) -> np.ndarray:
    z = np.load(f)
    ids = z["index"] if "index" in z.files else np.arange(len(z[key]))  # OOD dumps: sorted-file order
    where = {int(i): j for j, i in enumerate(ids)}
    missing = [int(i) for i in idx if int(i) not in where]
    if missing:
        raise SystemExit(f"{f}: {len(missing)} of the images are missing (first {missing[:5]})")
    return z[key][[where[int(i)] for i in idx]]


def main(argv):
    out, original, index_from = Path(argv[0]), Path(argv[1]), Path(argv[2])
    idx = np.load(index_from)["index"]
    out.mkdir(parents=True, exist_ok=True)
    o = np.load(original)
    label = select(original, idx, "label") if "label" in o.files else np.zeros(len(idx), np.int64)
    np.savez_compressed(out / "_original.npz", image=select(original, idx, "image"), index=idx, label=label)
    for a in argv[3:]:
        name, path = a.split("=", 1)
        np.savez_compressed(out / f"{name}.npz", recon=select(Path(path), idx, "recon"), index=idx)
        print(f"{name}: {len(idx)} images from {path}", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
