"""Photo -> line drawing with the free 'Informative Drawings' network
(Chan, Durand, Isola 2022 - MIT licence). Runs on the CPU with PyTorch.

Optional: if PyTorch or the model files are missing, callers fall back to the
classical XDoG method in photo.py.
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
FILES = {"fine": "sk_model.pth", "coarse": "sk_model2.pth"}
_lock = threading.Lock()
_nets: dict = {}
_ok: bool | None = None


def available() -> bool:
    global _ok
    if _ok is None:
        import importlib.util                 # only checks that PyTorch is installed (no slow import)
        _ok = (importlib.util.find_spec("torch") is not None
               and os.path.isfile(os.path.join(MODELS, FILES["fine"])))
    return _ok


def _generator():
    import torch.nn as nn

    norm = nn.InstanceNorm2d

    class ResidualBlock(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.conv_block = nn.Sequential(
                nn.ReflectionPad2d(1), nn.Conv2d(n, n, 3), norm(n), nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1), nn.Conv2d(n, n, 3), norm(n))

        def forward(self, x):
            return x + self.conv_block(x)

    class Generator(nn.Module):
        def __init__(self, input_nc=3, output_nc=1, n_blocks=3):
            super().__init__()
            self.model0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(input_nc, 64, 7), norm(64), nn.ReLU(inplace=True))
            self.model1 = nn.Sequential(
                nn.Conv2d(64, 128, 3, stride=2, padding=1), norm(128), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1), norm(256), nn.ReLU(inplace=True))
            self.model2 = nn.Sequential(*[ResidualBlock(256) for _ in range(n_blocks)])
            self.model3 = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), norm(128), nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), norm(64), nn.ReLU(inplace=True))
            self.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64, output_nc, 7), nn.Sigmoid())

        def forward(self, x):
            return self.model4(self.model3(self.model2(self.model1(self.model0(x)))))

    return Generator()


def _net(kind: str):
    import torch
    with _lock:
        if kind not in _nets:
            net = _generator()
            state = torch.load(os.path.join(MODELS, FILES[kind]), map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            _nets[kind] = net
    return _nets[kind]


def lineart(rgb: np.ndarray, long_side: int = 896, kind: str = "fine") -> np.ndarray:
    """Returns a float32 map at the network's size: 1 = paper, 0 = ink."""
    import torch
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    nw, nh = max(64, int(round(w * s / 8)) * 8), max(64, int(round(h * s / 8)) * 8)
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x = torch.from_numpy(np.ascontiguousarray(img)).float().div_(255).permute(2, 0, 1)[None]
    net = _net(kind)
    with _lock, torch.inference_mode():
        y = net(x)[0, 0].numpy()
    return y.astype(np.float32)
