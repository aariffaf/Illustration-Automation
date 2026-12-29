"""lab_time.py <picture> : time the parts of the label step (a copy of the first half of shapes.label_fine with a stopwatch)."""
import sys, time, math
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, shapes
rgb = engine.load(sys.argv[1])
h, w = rgb.shape[:2]
long_side = max(h, w)
S = 4 if long_side <= 700 else 3 if long_side <= 1000 else 2 if long_side <= 1800 else 1
T = []
def lap(name, t=[time.perf_counter()]):
    now = time.perf_counter(); T.append((name, now - t[0])); t[0] = now
noise = 0.0
pal = shapes.find_palette(rgb, 24, noise) if False else None
st = {}
svg, hexes, st = shapes.trace_clean(rgb, 24)
pal = np.array([[int(x[i:i + 2], 16) for i in (1, 3, 5)] for x in hexes], np.float32)
lap("(whole trace, for the palette)")
up = cv2.resize(rgb, (w * S, h * S), interpolation=cv2.INTER_CUBIC) if S > 1 else rgb
H, W = up.shape[:2]
lap("enlarge")
upf = up.astype(np.float32); lap("to float")
q = up >> 2
lut = shapes._nearest_lut(pal); lap("colour table")
hard = lut[(q[..., 0].astype(np.int32) << 12) | (q[..., 1].astype(np.int32) << 6) | q[..., 2]]; lap("nearest colour per pixel")
d0 = np.sqrt(((upf - pal[hard]) ** 2).sum(-1)); lap("distance to that colour")
g = cv2.GaussianBlur(upf, (0, 0), max(0.6, 0.45 * S)); lap("blur")
gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * 0.125
gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * 0.125; lap("slopes")
jxx, jyy, jxy = (gx * gx).sum(-1), (gy * gy).sum(-1), (gx * gy).sum(-1); lap("slope products")
core = (d0 < 18 + 14 * noise) & (np.sqrt(jxx + jyy) < (10.0 + 10 * noise) / S); lap("flat mask")
s2 = max(0.8, 0.5 * S)
jxx, jyy, jxy = (cv2.GaussianBlur(j, (0, 0), s2) for j in (jxx, jyy, jxy)); lap("blur products")
theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy); lap("edge direction")
ys_all, xs_all = np.nonzero(~core); lap("list soft pixels")
print(f"size {w}x{h}, enlarged {S}x = {W}x{H} ({W * H / 1e6:.1f} Mpx), colours {len(pal)}, soft pixels {len(ys_all)} ({100 * len(ys_all) / (W * H):.1f} %)")
for n, t in T[1:]:
    print(f"  {n:28s} {t:6.3f} s")
print(f"  first half total             {sum(t for _, t in T[1:]):6.3f} s   (label step in the engine: {st['steps']['label']} s)")
