"""Make an error map: original | vector render | red = wrong pixels."""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from vtrace import engine

img, svgp, out = sys.argv[1], sys.argv[2], sys.argv[3]
crop = tuple(int(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
rgb = engine.load(img)
h, w = rgb.shape[:2]
ren = engine.render(open(svgp).read(), w, h)
a, b = engine.to_lab(rgb), engine.to_lab(ren)
a[..., 0] *= 100 / 255; b[..., 0] *= 100 / 255
de = np.sqrt(((a - b) ** 2).sum(-1))
heat = (rgb * 0.35).astype(np.uint8)
heat[de > 15] = (255, 0, 0)
tiles = [rgb, ren, heat]
if crop:
    x0, y0, x1, y1 = crop
    tiles = [t[y0:y1, x0:x1] for t in tiles]
    tiles = [np.kron(t, np.ones((2, 2, 1), np.uint8)) for t in tiles]
Image.fromarray(np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles])).save(out)
print("saved", out, "bad%", round(float((de > 15).mean() * 100), 2))
