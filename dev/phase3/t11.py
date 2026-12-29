import sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
rgb = engine.load(r"C:\Aariff\Vector_Tracer\exam\inputs\blobs_B.png")
calls = []
orig = shapes.fit_cubics
def spy(pts, t0, t1, eps):
    r = orig(pts, t0, t1, eps); calls.append((pts.copy(), t0, t1, eps, r)); return r
shapes.fit_cubics = spy
shapes.trace_clean(rgb)
pts, t0, t1, eps, r = calls[2]
print("pieces", [(a, b) for _, a, b in r])
a0 = r[0][1]
for j in (60, 80, 100, 120, 140, 160, 200, 240):
    seg = pts[a0:a0 + j + 1]
    out = []
    for iters in (4, 8, 12, 30):
        c, e = shapes._fit1(seg, None, None, 0.0, iters=iters)
        out.append(round(e, 3))
    c, e = shapes._fit1(seg, None, None, 0.16)
    print("span", j, "pts; err by iters 4/8/12/30:", out, "| with eps early exit:", round(e, 3))
# noise level of the data: distance from a local quadratic
k = 6
res = []
for i in range(k, len(pts) - k, 3):
    W = pts[i - k:i + k + 1]
    t = np.arange(-k, k + 1.0)
    A = np.stack([np.ones_like(t), t, t * t], 1)
    co = np.linalg.lstsq(A, W, rcond=None)[0]
    res.append(np.sqrt(((A @ co - W) ** 2).sum(1)).max())
res = np.array(res)
print("local roughness of the points (max miss from a smooth local curve): median", np.median(res).round(3), "p90", np.percentile(res, 90).round(3), "max", res.max().round(3))
