"""CenterNet targets and decoding (NumPy, shared by PyTorch training and Keras/Akida inference).

Model output per stride-8 cell (5 channels):
  [0] centre heatmap logit, [1:3] sub-cell offset (x, y), [3:5] log box size (w, h) in cells.
"""
from __future__ import annotations

import numpy as np


def gaussian_radius(w: float, h: float) -> float:
    # size-proportional radius in cells; tiny drones get ~0.7
    return max(0.7, 0.18 * np.sqrt(w * h))


def make_target(boxes: np.ndarray, grid_hw: tuple[int, int], stride: int) -> np.ndarray:
    """boxes (N, 4+) in input pixels -> (gh, gw, 6): heatmap, off_x, off_y, log_w, log_h, mask."""
    gh, gw = grid_hw
    t = np.zeros((gh, gw, 6), np.float32)
    ys, xs = np.mgrid[0:gh, 0:gw].astype(np.float32)
    for x1, y1, x2, y2 in boxes[:, :4]:
        cx, cy = (x1 + x2) / 2 / stride, (y1 + y2) / 2 / stride
        bw, bh = max(x2 - x1, 1.0) / stride, max(y2 - y1, 1.0) / stride
        ix, iy = int(np.clip(cx, 0, gw - 1)), int(np.clip(cy, 0, gh - 1))
        r = gaussian_radius(bw, bh)
        g = np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * r * r))
        t[..., 0] = np.maximum(t[..., 0], g)
        t[iy, ix, 0] = 1.0
        t[iy, ix, 1:6] = [cx - ix, cy - iy, np.log(bw), np.log(bh), 1.0]
    return t


def decode(out: np.ndarray, stride: int, thresh: float = 0.1, max_det: int = 20) -> np.ndarray:
    """out (gh, gw, 5) raw output -> (K, 5) [x1, y1, x2, y2, score] in input pixels."""
    hm = 1.0 / (1.0 + np.exp(-out[..., 0]))
    pad = np.pad(hm, 1)
    win = np.stack([pad[dy:dy + hm.shape[0], dx:dx + hm.shape[1]] for dy in range(3) for dx in range(3)])
    peaks = (hm == win.max(0)) & (hm >= thresh)
    iy, ix = np.nonzero(peaks)
    order = np.argsort(-hm[iy, ix])[:max_det]
    dets = []
    for k in order:
        y, x = iy[k], ix[k]
        ox, oy, lw, lh = out[y, x, 1:5]
        cx, cy = (x + ox) * stride, (y + oy) * stride
        w, h = np.exp(np.clip(lw, -3, 5)) * stride, np.exp(np.clip(lh, -3, 5)) * stride
        dets.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, hm[y, x]])
    return np.array(dets, np.float32).reshape(-1, 5)
