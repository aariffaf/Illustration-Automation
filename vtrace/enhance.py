"""Sharpen / enlarge a small or blurry picture before it is redrawn.

Free model: Real-ESRGAN (Xintao Wang et al., BSD 3-Clause licence, github.com/xinntao/Real-ESRGAN).
Two weight files in models/ :
  fast  realesr-general-x4v3.pth  (small network, a few seconds on the CPU)
  best  RealESRGAN_x4plus.pth     (large network, best edges, slow on the CPU)
The network definitions below follow the published architectures (SRVGGNetCompact, RRDBNet).
Runs on the CPU with PyTorch; nothing leaves this PC. Callers must cope with available() == False.
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
FILES = {"fast": "realesr-general-x4v3.pth", "best": "RealESRGAN_x4plus.pth"}
_lock = threading.Lock()
_nets: dict = {}


def available(kind: str = "fast") -> bool:
    import importlib.util
    return importlib.util.find_spec("torch") is not None and os.path.isfile(os.path.join(MODELS, FILES.get(kind, "")))


def _compact():
    import torch.nn as nn
    import torch.nn.functional as F

    class SRVGGNetCompact(nn.Module):
        def __init__(self, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            self.upscale = upscale
            body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")

    return SRVGGNetCompact()


def _rrdb():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
            self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
            self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = ResidualDenseBlock(nf, gc), ResidualDenseBlock(nf, gc), ResidualDenseBlock(nf, gc)

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, nf=64, nb=23, gc=32):
            super().__init__()
            self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
            self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    return RRDBNet()


def _net(kind: str):
    import torch
    with _lock:
        if kind not in _nets:
            net = _compact() if kind == "fast" else _rrdb()
            state = torch.load(os.path.join(MODELS, FILES[kind]), map_location="cpu", weights_only=True)
            state = state.get("params_ema", state.get("params", state))
            net.load_state_dict(state)
            net.eval()
            _nets[kind] = net
    return _nets[kind]


def upscale4(rgb: np.ndarray, kind: str = "fast", tile: int = 0) -> np.ndarray:
    """4x enlarged, sharpened copy of an RGB uint8 picture. Works in tiles so memory stays small."""
    import torch
    net = _net(kind)
    tile = tile or (512 if kind == "fast" else 160)
    pad = 12
    h, w = rgb.shape[:2]
    src = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    out = np.zeros((h * 4, w * 4, 3), np.uint8)
    with _lock, torch.inference_mode():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y1, x1 = min(y + tile, h), min(x + tile, w)
                part = np.ascontiguousarray(src[y:y1 + 2 * pad, x:x1 + 2 * pad])
                t = torch.from_numpy(part).float().div_(255).permute(2, 0, 1)[None]
                r = net(t)[0].clamp_(0, 1).mul_(255).round_().permute(1, 2, 0).numpy().astype(np.uint8)
                out[y * 4:y1 * 4, x * 4:x1 * 4] = r[pad * 4:pad * 4 + (y1 - y) * 4, pad * 4:pad * 4 + (x1 - x) * 4]
    return out


def enhance(rgb: np.ndarray, target_long: int = 1600, kind: str = "fast") -> np.ndarray:
    """Bring a small picture to about target_long pixels on its long side with the AI enlarger
    (4x, then reduced to the size wanted: reducing afterwards also hides the enlarger's small mistakes)."""
    h, w = rgb.shape[:2]
    big = upscale4(rgb, kind)
    s = min(1.0, target_long / (4.0 * max(h, w)))
    if s < 0.999:
        big = cv2.resize(big, (max(8, int(round(w * 4 * s))), max(8, int(round(h * 4 * s)))), interpolation=cv2.INTER_AREA)
    return big
