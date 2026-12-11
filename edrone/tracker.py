"""Small SORT-style tracker for drones (constant-velocity Kalman + Hungarian matching).

Drones are small, so matching uses IoU with a centre-distance fallback rather than IoU alone.
High-score detections are matched first, then low-score ones extend existing tracks
(the ByteTrack idea), which keeps tracks alive through weak event frames.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


class Track:
    _next = 1

    def __init__(self, box, score):
        self.id = Track._next; Track._next += 1
        cx, cy, w, h = self._xywh(box)
        self.x = np.array([cx, cy, w, h, 0, 0], np.float64)   # state: centre, size, velocity
        self.P = np.diag([10, 10, 10, 10, 100, 100.0])
        self.score, self.hits, self.miss = score, 1, 0
        self.history = [box[:4].copy()]

    @staticmethod
    def _xywh(b):
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]

    def box(self):
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self):
        F = np.eye(6); F[0, 4] = F[1, 5] = 1
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag([1, 1, 2, 2, 4, 4.0])
        self.miss += 1

    def update(self, box, score):
        H = np.zeros((4, 6)); H[:4, :4] = np.eye(4)
        z = np.array(self._xywh(box))
        R = np.diag([4, 4, 16, 16.0])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P
        self.score, self.miss = score, 0
        self.hits += 1
        self.history.append(self.box())


class DroneTracker:
    def __init__(self, high=0.4, low=0.15, max_miss=15, min_hits=2):
        self.high, self.low, self.max_miss, self.min_hits = high, low, max_miss, min_hits
        self.tracks: list[Track] = []

    def _match(self, tracks, dets):
        if not tracks or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tb = np.array([t.box() for t in tracks])
        cost = 1 - iou(tb, dets[:, :4])
        # centre-distance fallback for tiny boxes that may not overlap after a fast move
        tc = (tb[:, :2] + tb[:, 2:4]) / 2; dc = (dets[:, :2] + dets[:, 2:4]) / 2
        scale = np.maximum(tb[:, 2:4] - tb[:, :2], 8).max(1)[:, None]
        dist = np.linalg.norm(tc[:, None] - dc[None], axis=2) / (3 * scale)
        cost = np.minimum(cost, 0.5 + 0.5 * dist)
        r, c = linear_sum_assignment(cost)
        m = [(i, j) for i, j in zip(r, c) if cost[i, j] < 0.95]
        mt = {i for i, _ in m}; md = {j for _, j in m}
        return m, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(dets)) if j not in md]

    def step(self, dets: np.ndarray) -> list[tuple[int, np.ndarray, float]]:
        for t in self.tracks:
            t.predict()
        hi, lo = dets[dets[:, 4] >= self.high], dets[(dets[:, 4] >= self.low) & (dets[:, 4] < self.high)]
        m, ut, ud = self._match(self.tracks, hi)
        for i, j in m:
            self.tracks[i].update(hi[j], hi[j, 4])
        rest = [self.tracks[i] for i in ut]
        m2, _, _ = self._match(rest, lo)
        for i, j in m2:
            rest[i].update(lo[j], lo[j, 4])
        for j in ud:
            self.tracks.append(Track(hi[j], hi[j, 4]))
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss]
        return [(t.id, t.box(), t.score) for t in self.tracks if t.miss == 0 and t.hits >= self.min_hits]
