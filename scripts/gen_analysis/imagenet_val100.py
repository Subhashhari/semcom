"""Plan 5.4, T1: DiT-JSCC's test set. DiffCom ("100 hold-out validation images") and DiT-JSCC ("the same
100 images") publish no list; the nearest standard one is DiffPIR's testsets/imagenet_val_100 (the
codebase HiFi-DiffCom builds on). CPU only.

    python scripts/gen_analysis/imagenet_val100.py RAW_DIR LIST.txt LOC_val_solution.csv TRAIN_DIR [--out data/ood/imagenetval100]

RAW_DIR holds the ILSVRC2012_val_*.JPEG files (Kaggle's ImageNet competition files); LIST.txt their
names. Each is saved losslessly as OUT/<name>.png (ood.py and diffcom_rx.py then crop and resize it as
the training data). TRAIN_DIR is DiT-B's ImageNet-100 pretraining subset (<wnid>/<file>): the Kaggle
mirror it came from merges ImageNet's val images into its classes, so some of the 100 were trained on.
Writes results/gen/analysis/diffcom-imagenetval100/clean_pos.npz (pos: positions, in sorted file
order, of the images whose files are not in TRAIN_DIR) and info.json (per image: class, file in
training, class in training).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[2]
IMAGENETTE = {"n01440764", "n02102040", "n02979186", "n03000684", "n03028079", "n03394916", "n03417042",
              "n03425413", "n03445777", "n03888605"}


def main(argv):
    out = Path("data/ood/imagenetval100")
    if "--out" in argv:
        i = argv.index("--out")
        out = Path(argv[i + 1])
        del argv[i:i + 2]
    raw, lst, sol, train = (Path(a) for a in argv[:4])
    names = sorted(n.strip().removesuffix(".jpg").removesuffix(".JPEG") for n in lst.read_text().split() if n.strip())
    labels = {}
    with open(sol, newline="") as f:
        for row in csv.DictReader(f):
            labels[row["ImageId"]] = row["PredictionString"].split()[0]
    trained_files = {p.stem for p in train.glob("*/*")}
    trained_classes = {p.name for p in train.iterdir() if p.is_dir()} | IMAGENETTE
    out = R / out
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for n in names:
        with Image.open(raw / f"{n}.JPEG") as im:
            im.convert("RGB").save(out / f"{n}.png")
        info.append({"name": n, "wnid": labels[n], "file_in_training": n in trained_files,
                     "class_in_training": labels[n] in trained_classes})
    pos = np.array([i for i, d in enumerate(info) if not d["file_in_training"]])
    a = R / "results/gen/analysis/diffcom-imagenetval100"
    a.mkdir(parents=True, exist_ok=True)
    np.savez(a / "clean_pos.npz", pos=pos)
    (a / "info.json").write_text(json.dumps(info, indent=1))
    print(f"{len(names)} images to {out}; files in DiT-B's training data: {sum(d['file_in_training'] for d in info)}; "
          f"classes in its training data: {sum(d['class_in_training'] for d in info)}; clean positions: {len(pos)}")


if __name__ == "__main__":
    main(sys.argv[1:])
