"""Layer list shared by the PyTorch training model and the Keras/Akida model (no framework imports)."""
# (name, out_channels, stride, separable)
LAYERS = [
    ("stem", 24, 2, False), ("b1a", 32, 1, False),
    ("b2a", 48, 2, True), ("b2b", 48, 1, True),
    ("b3a", 96, 2, True), ("b3b", 96, 1, True), ("b3c", 96, 1, True),
    ("ctx1", 128, 1, True), ("ctx2", 128, 1, True), ("head", 64, 1, True),
]
N_OUT = 5
STRIDE = 8
