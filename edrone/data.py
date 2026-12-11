"""FRED event data loading.

FRED (Florence RGB-Event Drone dataset, Apache-2.0) ships, per sequence, event frames rendered
by the authors from the raw Prophesee IMX636 stream: one PNG per 33.3 ms window, 1280x720,
with exactly three colours (background, ON events, OFF events). We decode those back into
polarity maps, so the model sees real sensor events, not RGB.

Model input (3 channels, uint8 0/255):
  ch0 = ON events in the current 33 ms window
  ch1 = OFF events in the current window
  ch2 = any event in the previous window (a short motion trail)
"""
from __future__ import annotations

import collections
import os
from dataclasses import dataclass

import cv2
import numpy as np

SENSOR_W, SENSOR_H = 1280, 720
# BGR colours used by the FRED renderer (checked on real frames)
ON_BGR = (255, 255, 255)
OFF_BGR = (200, 126, 64)


def decode_polarity(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rendered event frame (H, W, 3) BGR -> (on, off) boolean maps."""
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    on = (b == 255) & (g == 255) & (r == 255)
    off = (b == 200) & (g == 126) & (r == 64)
    return on, off


def _frame_time_us(name: str) -> int:
    return int(name.rsplit("_", 1)[-1][:-4])


@dataclass
class Sequence:
    root: str
    frames: list[str]          # file names sorted by time
    times_us: np.ndarray       # (N,) window timestamps in microseconds
    boxes: dict[int, list]     # frame index -> [[x1,y1,x2,y2,track_id], ...] in sensor pixels

    @property
    def name(self) -> str:
        return os.path.basename(self.root.rstrip("/"))


def load_sequence(root: str) -> Sequence:
    fdir = os.path.join(root, "Event", "Frames")
    frames = sorted(os.listdir(fdir), key=_frame_time_us)
    times = np.array([_frame_time_us(f) for f in frames], dtype=np.int64)
    ann = collections.defaultdict(list)
    with open(os.path.join(root, "coordinates.txt")) as fh:
        for line in fh:
            if ":" not in line:
                continue
            t, rest = line.split(":", 1)
            p = [s.strip() for s in rest.split(",")]
            ann[round(float(t) * 1e6)].append([float(v) for v in p[:4]] + [int(float(p[4]))])
    boxes: dict[int, list] = {}
    for t_us, bs in ann.items():
        i = int(np.searchsorted(times, t_us))
        cands = [j for j in (i - 1, i) if 0 <= j < len(times)]
        j = min(cands, key=lambda k: abs(times[k] - t_us))
        if abs(times[j] - t_us) <= 2000:  # within 2 ms
            boxes[j] = bs
    return Sequence(root, frames, times, boxes)


def read_polarity(seq: Sequence, i: int) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(os.path.join(seq.root, "Event", "Frames", seq.frames[i]), cv2.IMREAD_COLOR)
    return decode_polarity(img)


def make_input(seq: Sequence, i: int, size: tuple[int, int]) -> np.ndarray:
    """Build the 3-channel uint8 model input at size (W, H)."""
    on, off = read_polarity(seq, i)
    if i > 0:
        pon, poff = read_polarity(seq, i - 1)
        prev = pon | poff
    else:
        prev = np.zeros_like(on)
    x = np.stack([on, off, prev], -1).astype(np.uint8) * 255
    # INTER_AREA keeps isolated events visible as faint dots instead of dropping them
    x = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
    # boost: any event in the cell counts fully
    return np.minimum(x.astype(np.uint16) * 4, 255).astype(np.uint8)


def clip_boxes(bs: list, w: int = SENSOR_W, h: int = SENSOR_H) -> np.ndarray:
    """Clip boxes to the sensor and drop ones that end up tiny."""
    out = []
    for x1, y1, x2, y2, tid in bs:
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append([x1, y1, x2, y2, tid])
    return np.array(out, dtype=np.float32).reshape(-1, 5)


def list_sequences(split_dir: str) -> list[str]:
    return sorted(
        (os.path.join(split_dir, d) for d in os.listdir(split_dir)
         if os.path.exists(os.path.join(split_dir, d, ".done"))),
        key=lambda p: int(os.path.basename(p)),
    )
