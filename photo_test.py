"""Test the photo presets on real photos: python photo_test.py [name-filter] [preset,preset]
Writes SVGs + side-by-side preview PNGs to output/photo/."""
import glob
import io
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import resvg_py
from vtrace import engine, neural

OUT = os.path.join(HERE, "output", "photo")
os.makedirs(OUT, exist_ok=True)
flt = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "all" else ""
presets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ink"]
extra = {}
for a in sys.argv[3:]:                       # e.g. lines=0.7 hatch=1
    k, v = a.split("=")
    extra[k] = bool(int(v)) if k in ("hatch", "ai", "strokes") else float(v)
print("AI line model available:", neural.available())

for f in sorted(glob.glob(os.path.join(HERE, "samples", "photos", "*.*"))):
    name = os.path.splitext(os.path.basename(f))[0]
    if flt not in name:
        continue
    rgb = engine.load(f)
    h, w = rgb.shape[:2]
    a = engine.analyse(rgb)
    print(f"\n== {name} {w}x{h} auto->{engine.auto_pick(rgb)} cover32={a['cover32']} flat_rest={a['flat_rest']} line_like={a['line_like']}")
    ph = 700
    tiles = [np.asarray(Image.fromarray(rgb).resize((int(w * ph / h), ph), Image.LANCZOS))]
    for pr in presets:
        r = engine.trace(f, engine.Options.from_preset(pr, **extra))
        open(os.path.join(OUT, f"{name}_{pr}.svg"), "w").write(r.svg)
        s = r.stats
        print(f"  {pr:8s} {r.timings['total']:5.2f}s {r.timings}  lines={s.get('lines')} work={s.get('work')}"
              f" paths={s['paths']} points={s['points']} {s['kb']}KB")
        png = resvg_py.svg_to_bytes(svg_string=r.svg, width=int(w * ph / h), height=ph, background="white")
        tiles.append(np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB").resize((int(w * ph / h), ph))))
    gap = np.full((ph, 8, 3), 255, np.uint8)
    row = []
    for tl in tiles:
        row += [tl[:ph, :int(w * ph / h)], gap]
    Image.fromarray(np.hstack(row[:-1])).save(os.path.join(OUT, f"{name}_preview.png"))
