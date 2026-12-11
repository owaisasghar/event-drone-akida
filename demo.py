"""Evaluate detection + tracking on FRED test sequences and render a side-by-side demo video.

    # metrics on all downloaded test sequences, PyTorch float model
    python demo.py --backend torch --weights runs/float/best.pt --eval
    # same with the converted Akida model (run in the `akida` env)
    python demo.py --backend akida --weights runs/akida/event_drone_akida_8bit.fbz --eval
    # video for one sequence (RGB | events + tracks)
    python demo.py --backend torch --weights runs/float/best.pt --video 64 --start 0 --frames 600
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from edrone.centernet_targets import decode
from edrone.data import list_sequences, load_sequence, make_input, read_polarity
from edrone.dataset import INPUT_H, INPUT_W, STRIDE, SX, SY, scaled_boxes
from edrone.metrics import APMeter
from edrone.tracker import DroneTracker

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["torch", "akida"], default="torch")
ap.add_argument("--weights", required=True)
ap.add_argument("--data", default="data/fred/test")
ap.add_argument("--eval", action="store_true")
ap.add_argument("--every", type=int, default=3, help="evaluate every n-th annotated frame")
ap.add_argument("--video", help="test sequence id to render")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--frames", type=int, default=600)
ap.add_argument("--out", default="runs/demo")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


class Runner:
    def __init__(self):
        if args.backend == "torch":
            import torch
            from edrone.torch_model import EventDroneNet
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.m = EventDroneNet().to(self.dev).eval()
            self.m.load_state_dict(torch.load(args.weights, map_location=self.dev))
        else:
            import akida
            self.m = akida.Model(args.weights)

    def __call__(self, x):  # x (H, W, 3) uint8 -> (gh, gw, 5) float
        if args.backend == "torch":
            with self.torch.no_grad():
                return self.m(self.torch.from_numpy(x[None]).to(self.dev))[0].cpu().numpy()
        return np.asarray(self.m.predict(x[None].astype(np.uint8)), np.float32)[0]


run = Runner()

if args.eval:
    res = {}
    m50, m30, mc = APMeter(0.5), APMeter(0.3), APMeter(0.5, centre=True)
    t_inf = []
    for root in list_sequences(args.data):
        seq = load_sequence(root)
        s50, s30, sc = APMeter(0.5), APMeter(0.3), APMeter(0.5, centre=True)
        for i in sorted(seq.boxes)[::args.every]:
            if i == 0:
                continue
            x = make_input(seq, i, (INPUT_W, INPUT_H))
            t0 = time.perf_counter(); out = run(x); t_inf.append(time.perf_counter() - t0)
            d, g = decode(out, STRIDE, 0.05), scaled_boxes(seq, i)
            for mm in (m50, s50):
                mm.add(d, g)
            for mm in (m30, s30, mc, sc):
                mm.add(d, g)
        res[seq.name] = {"ap50": round(s50.result()["ap"], 4), "ap30": round(s30.result()["ap"], 4),
                         "ap_centre": round(sc.result()["ap"], 4), "n_gt": s50.n_gt}
        print(seq.name, res[seq.name], flush=True)
    r50, r30, rc = m50.result(0.3), m30.result(0.3), mc.result(0.3)
    res["ALL"] = {"ap50": round(r50["ap"], 4), "ap30": round(r30["ap"], 4), "ap_centre": round(rc["ap"], 4),
                  "centre_precision@score0.3": round(rc["precision"], 4), "centre_recall@score0.3": round(rc["recall"], 4),
                  "n_gt": r50["n_gt"],
                  "ms_per_frame_model": round(1000 * float(np.median(t_inf)), 2), "backend": args.backend}
    print(json.dumps(res["ALL"], indent=2))
    json.dump(res, open(os.path.join(args.out, f"eval_{args.backend}.json"), "w"), indent=2)

if args.video:
    root = os.path.join(args.data, args.video)
    seq = load_sequence(root)
    rgb_dir = os.path.join(root, "RGB")
    rgbs = sorted(os.listdir(rgb_dir)) if os.path.isdir(rgb_dir) else []
    trk = DroneTracker()
    W, H = 640, 360
    vw = cv2.VideoWriter(os.path.join(args.out, f"demo_{args.video}_{args.backend}.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 30, (2 * W, H + 40))
    colors = {}
    for i in range(max(1, args.start), min(len(seq.frames), args.start + args.frames)):
        x = make_input(seq, i, (INPUT_W, INPUT_H))
        dets = decode(run(x), STRIDE, 0.1)
        tracks = trk.step(dets)
        on, off = read_polarity(seq, i)
        # display only: thicken events so sparse ones stay visible after downscaling (model input unchanged)
        k = np.ones((3, 3), np.uint8)
        on_d = cv2.dilate(on.astype(np.uint8), k).astype(bool); off_d = cv2.dilate(off.astype(np.uint8), k).astype(bool)
        ev = np.full((720, 1280, 3), 18, np.uint8); ev[off_d] = (255, 140, 40); ev[on_d] = (255, 255, 255)
        ev = cv2.resize(ev, (W, H), interpolation=cv2.INTER_AREA)
        if rgbs and i < len(rgbs):
            rgb = cv2.resize(cv2.imread(os.path.join(rgb_dir, rgbs[i])), (W, H))
        else:
            rgb = np.zeros((H, W, 3), np.uint8)
        sx, sy = W / INPUT_W, H / INPUT_H
        for b in scaled_boxes(seq, i):  # ground truth, thin grey
            cv2.rectangle(ev, (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy)), (120, 120, 120), 1)
        for tid, b, sc in tracks:
            c = colors.setdefault(tid, tuple(int(v) for v in np.random.default_rng(tid).integers(80, 255, 3)))
            p1, p2 = (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy))
            for img in (ev, rgb):
                cv2.rectangle(img, p1, p2, c, 2)
                cv2.putText(img, f"drone {tid} {sc:.2f}", (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        bar = np.zeros((40, 2 * W, 3), np.uint8)
        t = seq.times_us[i] / 1e6
        cv2.putText(bar, f"RGB camera (reference only)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(bar, f"Prophesee IMX636 events -> {args.backend} detector + tracker   t={t:6.2f}s",
                    (W + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        vw.write(np.vstack([np.hstack([rgb, ev]), bar]))
    vw.release()
    print("video written", os.path.join(args.out, f"demo_{args.video}_{args.backend}.mp4"))
