"""Assemble rendered clips into one demo video with title and caption cards (H.264 via ffmpeg).

    python make_video.py --clips runs/v3/video --out docs/event_drone_akida_demo.mp4 --stats runs/v3/eval_torch.json
"""
import argparse
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--clips", required=True)
ap.add_argument("--out", default="docs/event_drone_akida_demo.mp4")
ap.add_argument("--stats", help="eval json for the title card")
ap.add_argument("--akida-stats", help="akida eval json")
ap.add_argument("--seconds", type=float, default=20, help="seconds used from each clip")
args = ap.parse_args()

W, H, FPS = 1280, 400, 30
SCENES = [  # (sequence, caption)
    ("230", "Daylight, drone in front of a building"),
    ("219", "Several drones against bright sky"),
    ("21", ["Night: the RGB camera is blind", "The event camera still catches the drone about half the time"]),
]


def card(lines, sub=None, n=int(2.5 * FPS)):
    img = np.zeros((H, W, 3), np.uint8)
    y = 150 if len(lines) == 1 else 120
    for i, t in enumerate(lines):
        scale = 1.1 if i == 0 else 0.75
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, t, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += 55 if i == 0 else 42
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(img, sub, ((W - tw) // 2, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
    return [img] * n


title = ["Event-camera drone detection on BrainChip Akida",
         "Prophesee IMX636 events (FRED dataset)  ->  8-bit Akida model  ->  tracker"]
if args.stats:
    s = json.load(open(args.stats))["ALL"]
    title.append(f"Unseen test sequences: {s['n_gt']} drones, centre-hit AP {s['ap_centre']:.2f} (float)")
if args.akida_stats:
    a = json.load(open(args.akida_stats))["ALL"]
    title.append(f"8-bit Akida model: centre-hit AP {a['ap_centre']:.2f} on every 5th frame")
frames = card(title, "Akida results from BrainChip's software runtime (MetaTF 2.19.3), not a physical chip", n=int(4 * FPS))

for sid, cap in SCENES:
    path = os.path.join(args.clips, f"demo_{sid}_akida.mp4")
    if not os.path.exists(path):
        continue
    frames += card(cap if isinstance(cap, list) else [cap], f"FRED test sequence {sid} (never seen in training)",
                   n=int(2.5 * FPS))
    c = cv2.VideoCapture(path)
    for _ in range(int(args.seconds * FPS)):
        ok, f = c.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (W, H)))

with tempfile.TemporaryDirectory() as td:
    raw = os.path.join(td, "raw.avi")
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", "-preset", "medium", "-movflags", "+faststart", args.out], check=True)
print("wrote", args.out, f"{len(frames) / FPS:.0f}s", f"{os.path.getsize(args.out) / 1e6:.1f} MB")
