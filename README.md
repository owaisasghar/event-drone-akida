# Event-camera drone detection and tracking on BrainChip Akida

Detects and tracks drones from a **Prophesee event camera** with a small network that converts to a
**BrainChip Akida** neuromorphic model. It is trained on real event recordings from a Prophesee IMX636
sensor (the FRED dataset), quantized to 8 bits with BrainChip's MetaTF tools and run in the Akida runtime.
On FRED's official test split, the 8-bit Akida model detects drones as well as the float model.

![Akida model tracking drones from Prophesee events](docs/demo_frame.jpg)
*Left: RGB camera, shown for reference only. Right: Prophesee events (white = brighter, blue = darker) and
drone tracks from the 8-bit Akida model. Thin grey boxes are ground truth.*

**Demo video (72 s):** [`docs/event_drone_akida_demo.mp4`](docs/event_drone_akida_demo.mp4): daylight,
several drones against the sky, and night.

## Results

FRED's official test split: 8 sequences, 26,799 annotated drones, none used in training or model selection.

| Model | Runs on | Centre-hit AP | AP@IoU 0.3 | AP@IoU 0.5 | Precision / recall\* |
|---|---|---|---|---|---|
| Float (PyTorch) | RTX 4060 Laptop GPU, 2.2 ms/frame | **0.910** | 0.882 | 0.749 | 0.88 / 0.87 |
| Akida 8-bit\*\* | Akida runtime (software) | **0.911** | 0.889 | 0.755 | 0.87 / 0.87 |
| Float, same frames as Akida\*\* | | 0.911 | 0.880 | 0.753 | 0.88 / 0.87 |

\* At detection score 0.3, using the centre-hit criterion.
\*\* Every 5th annotated frame (5,366 drones), because the Akida software runtime is slow on a CPU.

- **Quantization costs nothing here:** the 8-bit Akida model matches the float model on every measure.
- The whole network maps to Akida: **21 layers, 80.5k parameters, a 121 KB model file**
  ([`docs/event_drone_akida_8bit.fbz`](docs/event_drone_akida_8bit.fbz); raw results in `docs/*.json`).

**Per sequence (float model, all frames)**

| Sequence | Scene | Drones | Centre-hit AP | AP@0.5 |
|---|---|---|---|---|
| 219 | Several drones, bright sky | 1,754 | 0.978 | 0.910 |
| 110 | | 2,831 | 0.959 | 0.879 |
| 111 | | 2,826 | 0.942 | 0.129 |
| 230 | Drone in front of a building | 3,691 | 0.939 | 0.843 |
| 65 | | 5,904 | 0.933 | 0.865 |
| 64 | | 5,592 | 0.917 | 0.849 |
| 115 | | 2,900 | 0.825 | 0.790 |
| 21 | **Night** | 1,301 | 0.673 | 0.531 |

**How to read the numbers**

- **Centre-hit AP** counts a detection as correct when its centre falls inside the drone's ground-truth box.
  It is a common measure for tiny objects, and it isn't affected by how tightly a box was drawn.
- **Sequence 111 shows why that matters.** Its boxes are annotated much looser than in other sequences, so
  the model finds 94% of its drones (centre-hit AP) yet its boxes rarely overlap the loose labels by 50%.
- **Night (sequence 21) is the hardest case.** The RGB camera sees nothing at all, while the event camera
  still records the drone's motion. The model catches the drone in roughly half of those frames. More night
  training data is the clear next step.
- No speed or power numbers are given for Akida hardware. The software runtime's 236 ms per frame on a CPU
  says nothing about the chip.

## How it works

```
Prophesee IMX636 events ──► 33 ms windows ──► 3-channel event image ──► detector (Akida) ──► peaks + boxes ──► tracker
  (FRED dataset)              ON / OFF          640×352, uint8           stride-8 heatmap       host CPU          Kalman + matching
```

1. **Event input.** Each 33 ms window becomes a 3-channel image: ON events now, OFF events now, and all
   events from the previous window, which gives the network a short motion trail.
2. **Detector.** A CenterNet-style network predicts, on a stride-8 grid, a drone-centre heatmap, a sub-cell
   offset and the box size. It uses only blocks that Akida 2 runs: Conv2D, DepthwiseConv2D, BatchNorm and
   ReLU, with no upsampling or skip connections.
3. **Akida conversion.** Training happens in PyTorch on the GPU. The weights are copied into an identical Keras
   model (maximum output difference 2e-5), quantized with QuantizeML (8-bit weights and activations,
   calibrated on 256 held-out event frames) and converted with `cnn2snn.convert`.
4. **Tracking.** A SORT/ByteTrack-style tracker (constant-velocity Kalman filter, Hungarian matching) links
   detections over time. Matching falls back to centre distance, because tiny fast drones often don't overlap
   between frames. Low-confidence detections may extend existing tracks but never start new ones.

## Engineering notes

- **Akida 2 compatibility was checked before training.** The first design used `SeparableConv2D`, which
  `cnn2snn` rejects for Akida 2. Converting an untrained model caught this early, and the network was changed
  to MobileNet-style DepthwiseConv2D → ReLU → 1×1 Conv2D → ReLU blocks.
- **PyTorch and Keras are matched exactly,** including Keras's asymmetric "same" padding on stride-2
  layers and BatchNorm epsilon. A dense random-input test gives a maximum difference of 5e-7.
- **Scale augmentation** (random zoom 0.55–1.6×) makes the box size come from the event blob rather than
  from the training sequences' typical drone size.
- **Training data mattered most.** On the same 3 test sequences (21, 219, 230), a first model trained on only
  6 sequences scored 0.17 AP@0.5 and 0.85 centre-hit AP. The same network trained on FRED's 22-sequence
  training split scores 0.80 and 0.90.
- **4-bit also converts** (the strongest peak lands in the same cell as the float model's in 85% of
  calibration frames, with post-training quantization only). Quantization-aware training is the next step
  for 4 bits.

## Data

[FRED: Florence RGB-Event Drone dataset](https://miccunifi.github.io/FRED/) (Apache-2.0), recorded with a
Prophesee EVK4 (IMX636, 1280×720) next to an RGB camera, with per-frame drone boxes and track IDs.

- **Split:** FRED's official train split, 24 sequences (22 for training, sequences 0 and 2 for validation), and
  its official test split, 8 sequences. The scripts download a subset of FRED: all 24 training sequences listed
  in `scripts/download_fred.sh` and the 8 test sequences.
- **Input format:** the model reads FRED's event frames, 33 ms windows the dataset authors rendered from the
  raw IMX636 stream with exactly three colours (background, ON, OFF). These are decoded back into polarity
  maps. The raw `events.hdf5` files need Prophesee's ECF codec plugin to read; the pipeline does not use them
  yet.

## Run it

```bash
# 1. data (resumable)
./scripts/download_fred.sh

# 2. train (PyTorch + CUDA), about 70 min on an RTX 4060 Laptop GPU
python train.py --data data/fred --epochs 30 --val-seqs 2 --out runs/v3

# 3. export weights, then quantize and convert in a MetaTF env
python export_npz.py --weights runs/v3/best.pt --data data/fred --out runs/v3/export.npz
conda create -n akida python=3.11 && conda activate akida && pip install metatf==2.19.3 opencv-python-headless scipy
python convert_akida.py --npz runs/v3/export.npz --bits 8 --out runs/v3/akida

# 4. evaluate, render, assemble
python demo.py --backend torch --weights runs/v3/best.pt --data data/fred/test --eval
python demo.py --backend akida --weights runs/v3/akida/event_drone_akida_8bit.fbz --data data/fred/test --eval --every 5
python demo.py --backend akida --weights runs/v3/akida/event_drone_akida_8bit.fbz --data data/fred/test --video 230
python make_video.py --clips runs/v3/video --stats runs/v3/eval_torch.json --akida-stats runs/v3/akida8/eval_akida.json
```

| File | What it does |
|---|---|
| `edrone/data.py` | Reads FRED sequences, decodes event polarity, builds the 3-channel input |
| `edrone/dataset.py` | Training samples, flip and zoom augmentation |
| `edrone/torch_model.py`, `edrone/model.py` | The same network in PyTorch (training) and Keras (Akida) |
| `edrone/centernet_targets.py` | Heatmap targets and decoding |
| `edrone/tracker.py` | Drone tracker |
| `edrone/metrics.py` | AP at IoU thresholds and centre-hit AP |
| `train.py`, `export_npz.py`, `convert_akida.py`, `demo.py`, `make_video.py` | Pipeline steps above |

## Limits

- Akida results come from BrainChip's software runtime, not a physical Akida chip. Latency and power on
  hardware are not measured.
- Night performance is limited (0.67 centre-hit AP on the one night test sequence).
- Tracking is shown in the video but not scored with tracking metrics (MOTA, IDF1).
- Tested only on FRED (one sensor, one lens, a few locations).

## Credits

FRED dataset by the MICC group, University of Florence (Apache-2.0). Akida, MetaTF, QuantizeML and cnn2snn
are BrainChip products. Prophesee and IMX636 are trademarks of their owners. This is an independent demo.
