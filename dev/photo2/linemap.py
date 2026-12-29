"""linemap.py <photo name> <size,size,...> [x0 y0 x1 y1 in 0..1] [fine|coarse]
The raw AI line map of a sample photo at several input sizes, side by side (optionally one window of it)."""
import os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, neural
name = sys.argv[1]
sizes = [int(v) for v in sys.argv[2].split(",")]
win = [float(v) for v in sys.argv[3:7]] if len(sys.argv) >= 7 else [0, 0, 1, 1]
kind = sys.argv[7] if len(sys.argv) > 7 else "fine"
d = r"C:\Aariff\Vector_Tracer\samples\photos"
f = [p for p in os.listdir(d) if os.path.splitext(p)[0] == name][0]
rgb = engine.load(os.path.join(d, f))
h, w = rgb.shape[:2]
x0, y0, x1, y1 = int(win[0] * w), int(win[1] * h), int(win[2] * w), int(win[3] * h)
TH = 700
tw = int(TH * (x1 - x0) / (y1 - y0))
tiles = [cv2.resize(rgb[y0:y1, x0:x1], (tw, TH), interpolation=cv2.INTER_CUBIC)]
for s in sizes:
    t = time.perf_counter()
    m = neural.lineart(rgb, s, kind)
    dt = time.perf_counter() - t
    mh, mw = m.shape
    c = m[int(win[1] * mh):int(win[3] * mh), int(win[0] * mw):int(win[2] * mw)]
    c = cv2.resize(c, (tw, TH), interpolation=cv2.INTER_CUBIC)
    tiles.append(np.repeat((np.clip(c, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2))
    print(f"size {s}: map {mw}x{mh}, {dt:.1f} s")
gap = np.full((TH, 6, 3), 200, np.uint8)
row = []
for tl in tiles:
    row += [tl, gap]
out = os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo2", f"linemap_{name}.png")
cv2.imwrite(out, cv2.cvtColor(np.hstack(row[:-1]), cv2.COLOR_RGB2BGR))
print(out)
