"""T5 (month plan): classifiers other than the flip-defining ConvNeXt-L, for trivial-detector baselines.

The failure-detection claim (C4) flags class flips (ConvNeXt-L top-1 of a reconstruction differs from
the original's) from the disagreement between draws. A reviewer's first baseline is the confidence of
an ordinary classifier on the one reconstruction. ConvNeXt-L's own confidence is circular (it defines
the flip), so this scores two independent ImageNet classifiers, ViT-B/16 and ResNet-50 (torchvision),
on the originals and on the scored reconstructions of a dump (dump.py --keep 1). CPU is enough.

Saves OUT.npz with, per <name> in {vit, r50} and <key> in {orig, <snr>...}:
    <name>_prob_<key>  (N, 1000) float16  softmax probabilities
and the dump's index. t5_report.py turns these into max-softmax, entropy and margin detectors, and a
second definition of a flip (the classifier's top-1 on the reconstruction differs from the original's).

usage: second_classifier.py DUMP_DIR RUN_KEY OUT.npz [--snrs -5,0,5] [--batch 50]
    e.g. second_classifier.py results/gen/dump/p256-bft-full \
             dit-B-v_cbr48_qam16_blind-5to5_repa0.5_ft_s0@g1.5 results/gen/analysis/t5_second_classifiers.npz
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision

argv = sys.argv[1:]


def opt(flag, default):
    if flag in argv:
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


snrs = opt("--snrs", "-5,0,5").split(",")
bs = int(opt("--batch", "50"))
dump, key, out = Path(argv[0]), argv[1], Path(argv[2])
torch.set_num_threads(os.cpu_count() or 1)

models = {
    "vit": torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1,
    "r50": torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
}
orig = np.load(dump / "_original.npz")
sets = {"orig": orig["image"]}
for s in snrs:
    d = np.load(dump / f"{key}__{s}.npz")
    if not np.array_equal(d["index"], orig["index"]):
        raise SystemExit(f"{key}__{s}: image index differs from the originals'")
    sets[s] = d["recon"]
res = {"index": orig["index"]}
for name, w in models.items():
    net = (torchvision.models.vit_b_16 if name == "vit" else torchvision.models.resnet50)(weights=w).eval()
    tf = w.transforms()
    for k, imgs in sets.items():
        probs = []
        with torch.inference_mode():
            for a in range(0, len(imgs), bs):
                x = torch.from_numpy(np.asarray(imgs[a:a + bs])).float().div(255)
                probs.append(net(tf(x)).softmax(1).half().numpy())
        res[f"{name}_prob_{k}"] = np.concatenate(probs)
        top1 = res[f"{name}_prob_{k}"].argmax(1)
        agree = (top1 == res[f"{name}_prob_orig"].argmax(1)).mean()
        print(f"{name} {k}: mean max-softmax {res[f'{name}_prob_{k}'].max(1).astype(np.float32).mean():.3f}, "
              f"top-1 kept {agree:.3f}", flush=True)
        np.savez_compressed(out, **res)
print("wrote", out)
