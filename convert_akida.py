"""Port weights to Keras, quantize with MetaTF (QuantizeML) and convert to an Akida model.

    python convert_akida.py --npz runs/float/export.npz --bits 8 --out runs/akida

Runs in the `akida` conda env (MetaTF 2.19.3); the .npz comes from export_npz.py.
Outputs: keras_float.h5, the Akida model (.fbz) and convert_report.json (parity numbers).
"""
import argparse
import json
import os

import numpy as np

from edrone.dataset import INPUT_H, INPUT_W
from edrone.model import build_detector
from edrone.torch_model_spec import LAYERS

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="runs/float/export.npz")
ap.add_argument("--bits", type=int, default=8, help="weight/activation bits (Akida 2 supports 4 and 8)")
ap.add_argument("--out", default="runs/akida")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

z = np.load(args.npz)
sd = {k[2:]: z[k] for k in z.files if k.startswith("w/")}
X, Y_torch = z["calib_x"], z["calib_y"]

# ---- 1. PyTorch -> Keras weight port ---------------------------------------------------
km = build_detector((INPUT_H, INPUT_W))
for name, cout, stride, sep in LAYERS:
    p = f"blocks.{name}."
    if sep:
        km.get_layer(name + "_dw").set_weights([sd[p + "dw.weight"].transpose(2, 3, 0, 1)])  # (C,1,3,3)->(3,3,C,1)
        km.get_layer(name + "_dw_bn").set_weights([sd[p + "dw_bn.weight"], sd[p + "dw_bn.bias"],
                                                   sd[p + "dw_bn.running_mean"], sd[p + "dw_bn.running_var"]])
        km.get_layer(name).set_weights([sd[p + "pw.weight"].transpose(2, 3, 1, 0)])          # (O,C,1,1)->(1,1,C,O)
    else:
        km.get_layer(name).set_weights([sd[p + "conv.weight"].transpose(2, 3, 1, 0)])
    km.get_layer(name + "_bn").set_weights([sd[p + "bn.weight"], sd[p + "bn.bias"],
                                            sd[p + "bn.running_mean"], sd[p + "bn.running_var"]])
km.get_layer("out").set_weights([sd["out.weight"].transpose(2, 3, 1, 0), sd["out.bias"]])
km.save(os.path.join(args.out, "keras_float.h5"))
Y_keras = km.predict(X, batch_size=16, verbose=0)
port_err = float(np.abs(Y_torch - Y_keras).max())
print(f"PyTorch vs Keras max abs diff: {port_err:.2e}")

# ---- 2. Quantize (post-training, calibrated on held-out event frames) -------------------
from quantizeml.models import QuantizationParams, quantize  # noqa: E402

qp = QuantizationParams(input_weight_bits=8, weight_bits=args.bits, activation_bits=args.bits, output_bits=8)
qm = quantize(km, qparams=qp, samples=X, num_samples=len(X), batch_size=16, epochs=1)
qm.save(os.path.join(args.out, f"keras_quant_{args.bits}bit.h5"))

# ---- 3. Convert to Akida ------------------------------------------------------------------
import akida  # noqa: E402
from cnn2snn import convert  # noqa: E402

am = convert(qm)
am.summary()
fbz = os.path.join(args.out, f"event_drone_akida_{args.bits}bit.fbz")
am.save(fbz)
Y_akida = np.concatenate([np.asarray(am.predict(X[i:i + 16].astype(np.uint8)), np.float32)
                          for i in range(0, len(X), 16)])

sig = lambda o: 1 / (1 + np.exp(-o[..., 0]))  # noqa: E731
peak_agree = float(np.mean([np.unravel_index(sig(a).argmax(), a.shape[:2]) == np.unravel_index(sig(b).argmax(), b.shape[:2])
                            for a, b in zip(Y_keras, Y_akida)]))
report = {
    "akida_version": akida.__version__,
    "bits": args.bits,
    "port_max_abs_diff_torch_vs_keras": port_err,
    "heatmap_mae_float_vs_akida": float(np.abs(sig(Y_keras) - sig(Y_akida)).mean()),
    "strongest_peak_same_cell_float_vs_akida": peak_agree,
    "akida_layers": len(am.layers),
    "akida_model_file": fbz,
    "akida_model_kb": round(os.path.getsize(fbz) / 1024, 1),
}
print(json.dumps(report, indent=2))
json.dump(report, open(os.path.join(args.out, "convert_report.json"), "w"), indent=2)
