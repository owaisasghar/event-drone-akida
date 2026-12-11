"""Framework-agnostic sample access over FRED event sequences."""
from __future__ import annotations

import random

import cv2

import numpy as np

from .centernet_targets import make_target
from .data import SENSOR_H, SENSOR_W, clip_boxes, load_sequence, make_input

STRIDE = 8
INPUT_W, INPUT_H = 640, 352
GRID = (INPUT_H // STRIDE, INPUT_W // STRIDE)
SX, SY = INPUT_W / SENSOR_W, INPUT_H / SENSOR_H


def scaled_boxes(seq, i) -> np.ndarray:
    b = clip_boxes(seq.boxes.get(i, []))
    b[:, [0, 2]] *= SX
    b[:, [1, 3]] *= SY
    return b


def build_index(seqs, every=2, neg_ratio=0.1, seed=0):
    rng = random.Random(seed)
    idx = []
    for s, seq in enumerate(seqs):
        ann = sorted(seq.boxes)
        idx += [(s, i) for i in ann[::every] if i > 0]
        neg = [i for i in range(1, len(seq.frames)) if i not in seq.boxes]
        idx += [(s, i) for i in rng.sample(neg, min(len(neg), int(len(ann) / every * neg_ratio)))]
    rng.shuffle(idx)
    return idx


class EventSamples:
    """Item k -> (uint8 input (H, W, 3), target (gh, gw, 6))."""

    def __init__(self, roots, every=2, augment=True, neg_ratio=0.1):
        self.seqs = [load_sequence(r) for r in roots]
        self.index = build_index(self.seqs, every, neg_ratio)
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        s, i = self.index[k]
        seq = self.seqs[s]
        x = make_input(seq, i, (INPUT_W, INPUT_H))
        b = scaled_boxes(seq, i)
        if self.augment:
            if random.random() < 0.5:
                x = x[:, ::-1]
                b[:, [0, 2]] = INPUT_W - b[:, [2, 0]]
            if random.random() < 0.7:
                x, b = random_zoom(x, b)
        return np.ascontiguousarray(x), make_target(b, GRID, STRIDE)


def random_zoom(x: np.ndarray, b: np.ndarray, lo=0.55, hi=1.6):
    """Zoom in/out around a random point so apparent drone size is decoupled from the sequence."""
    s = float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
    if len(b):  # keep a drone in view when zooming in
        k = np.random.randint(len(b))
        cx, cy = (b[k, 0] + b[k, 2]) / 2, (b[k, 1] + b[k, 3]) / 2
    else:
        cx, cy = np.random.uniform(0, INPUT_W), np.random.uniform(0, INPUT_H)
    tx = INPUT_W / 2 - s * cx + np.random.uniform(-0.3, 0.3) * INPUT_W
    ty = INPUT_H / 2 - s * cy + np.random.uniform(-0.3, 0.3) * INPUT_H
    M = np.float32([[s, 0, tx], [0, s, ty]])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST
    x = cv2.warpAffine(x, M, (INPUT_W, INPUT_H), flags=interp, borderValue=0)
    if s < 1:  # keep sparse events visible after shrinking
        x = np.minimum(x.astype(np.uint16) * 2, 255).astype(np.uint8)
    if len(b):
        b = b.copy()
        b[:, [0, 2]] = b[:, [0, 2]] * s + tx
        b[:, [1, 3]] = b[:, [1, 3]] * s + ty
        full_w, full_h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, INPUT_W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, INPUT_H)
        vis = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) / np.maximum(full_w * full_h, 1e-6)
        b = b[(vis > 0.5) & (b[:, 2] - b[:, 0] >= 2) & (b[:, 3] - b[:, 1] >= 2)]
    return x, b
