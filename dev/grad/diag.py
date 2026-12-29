"""diag.py <crop> <method> [<method2>] : error map (dE vs smoothed original) + full outline view + small-path map."""
import os, re, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from measure import render, lab, outline_svg, label, CROPS, OUT

crop = sys.argv[1]
orig = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
h, w = orig.shape[:2]
so = cv2.GaussianBlur(orig, (0, 0), 1.5)
tiles = []
for m in sys.argv[2:]:
    svg = open(os.path.join(OUT, crop, m + ".svg"), encoding="utf-8").read()
    r = render(svg, w, h)
    de = np.sqrt(((lab(so) - lab(r)) ** 2).sum(-1))
    em = cv2.applyColorMap(np.clip(de * 12, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    ol = render(outline_svg(svg, 0.5), w, h)
    tiles.append(np.hstack([label(r, m), label(em.copy(), f"dE map mean {de.mean():.2f}"), label(ol, "outline")]))
Image.fromarray(np.vstack(tiles)).save(os.path.join(OUT, crop, "diag.png"))
print(os.path.join(OUT, crop, "diag.png"))
