"""Train the event-based drone detector (PyTorch, GPU) on FRED event frames.

    python train.py --epochs 12 --out runs/float
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from edrone.centernet_targets import decode
from edrone.data import list_sequences
from edrone.dataset import EventSamples, STRIDE, scaled_boxes
from edrone.metrics import APMeter
from edrone.torch_model import EventDroneNet, centernet_loss

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/fred")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--val-seqs", type=int, default=2)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--out", default="runs/float")
args = ap.parse_args()


class TorchWrap(Dataset):
    def __init__(self, s): self.s = s
    def __len__(self): return len(self.s)
    def __getitem__(self, k):
        x, y = self.s[k]
        return torch.from_numpy(x), torch.from_numpy(y)


roots = list_sequences(os.path.join(args.data, "train"))
val_roots, train_roots = roots[: args.val_seqs], roots[args.val_seqs:]
print(f"train {len(train_roots)} seqs, val {[os.path.basename(r) for r in val_roots]}")
train_ds = EventSamples(train_roots, every=2, augment=True)
val_ds = EventSamples(val_roots, every=6, augment=False, neg_ratio=0.0)
print(f"train samples {len(train_ds)}, val samples {len(val_ds)}")
tl = DataLoader(TorchWrap(train_ds), args.batch, shuffle=True, num_workers=args.workers,
                drop_last=True, persistent_workers=True, pin_memory=True)
vl = DataLoader(TorchWrap(val_ds), args.batch, num_workers=args.workers)

dev = "cuda"
model = EventDroneNet().to(dev)
print(f"params {sum(p.numel() for p in model.parameters()) / 1e3:.1f}k")
opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(tl), pct_start=0.1)
os.makedirs(args.out, exist_ok=True)
log = csv.writer(open(os.path.join(args.out, "log.csv"), "w")); log.writerow(["epoch", "loss", "val_ap50", "val_p", "val_r"])
best = -1

for ep in range(args.epochs):
    model.train(); t0 = time.time(); losses = []
    for k, (x, y) in enumerate(tl):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        loss, hm, reg = centernet_loss(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
        if k % 200 == 0:
            print(f"ep {ep} it {k}/{len(tl)} loss {np.mean(losses[-200:]):.3f} hm {hm:.3f} reg {reg:.3f}", flush=True)
    model.eval(); meter = APMeter(0.5); j = 0
    with torch.no_grad():
        for x, _ in vl:
            out = model(x.to(dev)).cpu().numpy()
            for o in out:
                s, i = val_ds.index[j]; j += 1
                meter.add(decode(o, STRIDE, 0.05), scaled_boxes(val_ds.seqs[s], i))
    r = meter.result(0.3)
    print(f"== ep {ep} loss {np.mean(losses):.3f} val AP50 {r['ap']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    log.writerow([ep, np.mean(losses), r["ap"], r["precision"], r["recall"]])
    torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
    if r["ap"] > best:
        best = r["ap"]; torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
print("best val AP50", best)
