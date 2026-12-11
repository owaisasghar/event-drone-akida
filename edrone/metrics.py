"""Single-class detection AP (VOC-style, all-point interpolation)."""
from __future__ import annotations

import numpy as np

from .tracker import iou


class APMeter:
    def __init__(self, thr=0.5, centre=False):
        """thr: IoU threshold. centre=True: a detection matches if its centre lies inside the GT box
        (a common criterion for tiny objects, insensitive to how tightly boxes were annotated)."""
        self.thr, self.centre, self.scores, self.tp, self.n_gt = thr, centre, [], [], 0

    def add(self, dets: np.ndarray, gts: np.ndarray):
        self.n_gt += len(gts)
        if len(dets) == 0:
            return
        dets = dets[np.argsort(-dets[:, 4])]
        used = np.zeros(len(gts), bool)
        ious = iou(dets[:, :4], gts[:, :4]) if len(gts) else np.zeros((len(dets), 0))
        if self.centre and len(gts):
            cx, cy = (dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2
            inside = ((cx[:, None] >= gts[None, :, 0]) & (cx[:, None] <= gts[None, :, 2]) &
                      (cy[:, None] >= gts[None, :, 1]) & (cy[:, None] <= gts[None, :, 3]))
            ious = np.where(inside, 1.0 + ious, 0.0)  # inside wins; IoU breaks ties
            ious = np.where(used[None, :], 0.0, ious)
        for k in range(len(dets)):
            self.scores.append(dets[k, 4])
            j = int(np.argmax(ious[k])) if ious.shape[1] else -1
            ok = j >= 0 and ious[k, j] >= self.thr and not used[j]
            if ok:
                used[j] = True
            self.tp.append(ok)

    def result(self, op_thresh=0.3):
        if not self.scores:
            return dict(ap=0.0, precision=0.0, recall=0.0, n_gt=self.n_gt)
        o = np.argsort(-np.array(self.scores))
        tp = np.array(self.tp)[o].astype(float); sc = np.array(self.scores)[o]
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec = ctp / max(self.n_gt, 1); prec = ctp / (ctp + cfp)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        k = np.searchsorted(-sc, -op_thresh, side="right") - 1
        return dict(ap=ap, precision=float(prec[k]) if k >= 0 else 0.0,
                    recall=float(rec[k]) if k >= 0 else 0.0, n_gt=self.n_gt)
