import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
dbg = {}
calls = []
orig = shapes.fit_cubics
def spy(pts, t0, t1, eps):
    r = orig(pts, t0, t1, eps)
    calls.append((pts.copy(), t0, t1, eps, r))
    return r
shapes.fit_cubics = spy
svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
print(st)
for pts, t0, t1, eps, r in calls:
    dl = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    print(f"\ncall: n={len(pts)} len={dl.sum():.1f} step max={dl.max():.2f} t0={t0} t1={t1} eps={eps:.3f} -> {len(r)} cubics; first {pts[0]} last {pts[-1]}")
    c, e = shapes._fit1(pts, t0, t1)
    print("   whole fit err", round(e, 3))
    c, e = shapes._fit1(pts, None, None)
    print("   whole free fit err", round(e, 3), c.round(2).tolist())
    for cb, a, b in r[:12]:
        c2, e2 = shapes._fit1(pts[a:b + 1], None, None)
        print("     piece", a, b, "len", round(float(dl[a:b].sum()), 1), "free err", round(e2, 3))
