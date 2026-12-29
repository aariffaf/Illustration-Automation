"""diff_ai.py : how Illustrator shows our SVG (inai_*.png) against a browser-style render of the same file."""
import os, io, sys
import numpy as np, cv2
from PIL import Image
import resvg_py
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
for f in sorted(os.listdir(OUT)):
    if not f.startswith("inai_"):
        continue
    tag = f[5:-4]
    a = cv2.cvtColor(cv2.imread(os.path.join(OUT, f)), cv2.COLOR_BGR2RGB)
    H, W = a.shape[:2]
    s = open(os.path.join(OUT, tag + ".svg"), encoding="utf-8").read()
    b = np.asarray(Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=s, width=W, height=H, background="white")))).convert("RGB"))
    b = cv2.resize(b, (W, H)) if b.shape[:2] != (H, W) else b
    d = np.abs(cv2.GaussianBlur(a, (0, 0), 2).astype(np.int16) - cv2.GaussianBlur(b, (0, 0), 2)).max(-1)
    bad = d > 60
    n, comp, stats, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8))
    big = sorted([(int(st[4]), int(st[0]), int(st[1]), int(st[2]), int(st[3])) for st in stats[1:] if st[4] > 150], reverse=True)[:6]
    print(f"{tag:30s} {W}x{H}  pixels that differ strongly: {100.0 * bad.mean():.3f} %  biggest differing patches (area,x,y,w,h): {big}")
    side = np.hstack([a, np.full((H, 10, 3), 200, np.uint8), b])
    cv2.imwrite(os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo3", f"inai_vs_{tag}.png"), cv2.cvtColor(cv2.resize(side, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
