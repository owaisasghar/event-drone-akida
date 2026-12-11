"""Export trained PyTorch weights + reference inputs/outputs to .npz for the Akida converter.

    python export_npz.py --weights runs/float/best.pt --out runs/float/export.npz
(use --random to export an untrained model, for testing the conversion path)
"""
import argparse
import os

import numpy as np
import torch

from edrone.data import list_sequences
from edrone.dataset import EventSamples
from edrone.torch_model import EventDroneNet

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="runs/float/best.pt")
ap.add_argument("--random", action="store_true")
ap.add_argument("--data", default="data/fred")
ap.add_argument("--split", default="train")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--out", default="runs/float/export.npz")
args = ap.parse_args()

m = EventDroneNet().eval()
if not args.random:
    m.load_state_dict(torch.load(args.weights, map_location="cpu"))
# calibration samples: the 2 train sequences held out for validation during training
roots = list_sequences(os.path.join(args.data, args.split))[:2]
ds = EventSamples(roots, every=10, augment=False, neg_ratio=0.0)
pick = np.random.default_rng(0).choice(len(ds), min(args.n, len(ds)), replace=False)
X = np.stack([ds[int(k)][0] for k in pick])
with torch.no_grad():
    Y = np.concatenate([m(torch.from_numpy(X[i:i + 32])).numpy() for i in range(0, len(X), 32)])
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez_compressed(args.out, calib_x=X, calib_y=Y,
                    **{"w/" + k: v.numpy() for k, v in m.state_dict().items()})
print("saved", args.out, X.shape, Y.shape)
