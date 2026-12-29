import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
n = sys.argv[1]; tx, ty = float(sys.argv[2]), float(sys.argv[3])
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
dbg = {}
svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
S = dbg["S"]; sp = 1 / S
for si, sup in enumerate(dbg["supers"]):
    P, G = sup["P"], sup["G"]
    d = np.hypot(P[:, 0] - tx, P[:, 1] - ty)
    if d.min() > 3: continue
    i = int(d.argmin())
    print("super", si, "closed", sup["closed"], "single", sup["single"], "n", len(P), "nearest idx", i, P[i])
    N = len(P)
    idx = np.arange(i - 14, i + 15) % N
    for j in idx:
        print("   ", j, P[j], "good" if G[j] else "-")
    cor, ang = shapes.find_corners(P, sup["closed"], sp)
    print("corners", cor, ang.round(1))
    # turn angles around i
    k1 = max(3, int(round(1.4 / sp)))
    for k in (k1, 2 * k1):
        a, b = P[(idx - k) % N], P[(idx + k) % N]
        v1, v2 = P[idx] - a, b - P[idx]
        cr = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        print("turn k", k, np.degrees(np.abs(np.arctan2(cr, (v1 * v2).sum(1)))).round(0))
