"""stages.py <crop> [key=value ...] : runs the prototype and scores every intermediate raster with detail.py, so the
step that removes structure is visible.  original -> calm -> fine split (mean colours) -> merged (mean colours)
-> merged with fitted gradients (raster) -> final SVG render.  Writes out/<crop>/stages.png"""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import regrad
from detail import masks, scores
from measure import render, label, CROPS, OUT

crop = sys.argv[1]
kv = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
P = {k: type(regrad.DEFAULT[k])(v) for k, v in kv.items() if k in regrad.DEFAULT}
orig = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
h, w = orig.shape[:2]
st = {}
svg, info = regrad.run(orig, P, st)
st["svg"] = render(svg, w, h)
M = masks(orig)
print(crop, P or "baseline", info["fine_regions"], "->", info["regions"], "regions")
tiles = []
win = [float(v) for v in kv.get("win", "0,0,1,1").split(",")]
x0, y0, x1, y1 = int(win[0] * w), int(win[1] * h), int(win[2] * w), int(win[3] * h)
for k in ["orig", "calm", "fine", "merged", "fills", "svg"]:
    im = orig if k == "orig" else st[k]
    s = scores(orig, im, M)
    print(f"  {k:7s} geo {s['geo_rec%']:5.1f}  struct {s['struct%']:5.1f}  dE_calm {s['dE_calm']:5.2f}  false {s['false%']:5.2f}  tex {s['tex%']:4.0f}")
    t = np.kron(im[y0:y1, x0:x1], np.ones((3, 3, 1), np.uint8))
    tiles.append(label(t, f"{k}: struct {s['struct%']}%", 13))
row = [np.pad(t, ((0, 6), (0, 6), (0, 0)), constant_values=255) for t in tiles]
Image.fromarray(np.vstack([np.hstack(row[:3]), np.hstack(row[3:])])).save(os.path.join(OUT, crop, f"stages_{kv.get('tag', 'base')}.png"))
