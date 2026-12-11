"""PyTorch twin of edrone/model.py (the Keras/Akida model), layer for layer.

Training runs here on the GPU; weights are then copied into the Keras model for MetaTF
quantization and Akida conversion (see port_weights.py). To make outputs identical:
  * stride-2 convs pad (0, 1, 0, 1) like Keras "same" padding on even sizes
  * BatchNorm eps = 1e-3 (Keras default)
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .torch_model_spec import LAYERS, N_OUT, STRIDE  # noqa: F401


class Block(nn.Module):
    """Conv3x3-BN-ReLU6, or (Akida-friendly MobileNet style) DW3x3-BN-ReLU6 + PW1x1-BN-ReLU6."""

    def __init__(self, cin, cout, stride, separable):
        super().__init__()
        self.stride, self.separable = stride, separable
        pad = 0 if stride == 2 else 1
        if separable:
            self.dw = nn.Conv2d(cin, cin, 3, stride, pad, groups=cin, bias=False)
            self.dw_bn = nn.BatchNorm2d(cin, eps=1e-3)
            self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        else:
            self.conv = nn.Conv2d(cin, cout, 3, stride, pad, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3)

    def forward(self, x):
        if self.stride == 2:
            x = F.pad(x, (0, 1, 0, 1))
        if self.separable:
            x = self.pw(F.relu6(self.dw_bn(self.dw(x))))
        else:
            x = self.conv(x)
        return F.relu6(self.bn(x))


class EventDroneNet(nn.Module):
    def __init__(self):
        super().__init__()
        blocks, cin = {}, 3
        for name, cout, s, sep in LAYERS:
            blocks[name] = Block(cin, cout, s, sep)
            cin = cout
        self.blocks = nn.ModuleDict(blocks)
        self.out = nn.Conv2d(cin, N_OUT, 1)
        nn.init.constant_(self.out.bias[0], -4.6)  # heatmap prior ~1%

    def forward(self, x_uint8_nhwc):
        x = x_uint8_nhwc.permute(0, 3, 1, 2).float() / 255.0
        for b in self.blocks.values():
            x = b(x)
        return self.out(x).permute(0, 2, 3, 1)  # NHWC like Keras


def centernet_loss(pred, tgt):
    hm_t, mask = tgt[..., 0], tgt[..., 5]
    p = torch.sigmoid(pred[..., 0]).clamp(1e-4, 1 - 1e-4)
    pos = (hm_t == 1.0).float()
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * (1 - hm_t) ** 4 * (1 - pos)).sum()
    n = pos.sum().clamp(min=1.0)
    hm = (pos_loss + neg_loss) / n
    reg = ((pred[..., 1:5] - tgt[..., 1:5]).abs() * mask[..., None]).sum() / mask.sum().clamp(min=1.0)
    return hm + 1.0 * reg, hm.detach(), reg.detach()
