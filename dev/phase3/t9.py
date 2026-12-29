import sys, time
SP = r"C:\Aariff\Vector_Tracer\dev\phase3"
sys.path.insert(0, r"C:\Aariff\Vector_Tracer"); sys.path.insert(0, SP)
from vtrace import engine, shapes
import fit1_new
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
n = sys.argv[1]
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.png")
calls = []
orig = shapes.fit_cubics
def spy(pts, t0, t1, eps):
    r = orig(pts, t0, t1, eps); calls.append((pts.copy(), t0, t1, eps, r)); return r
shapes.fit_cubics = spy
shapes.trace_clean(rgb)
for pts, t0, t1, eps, r in calls[1:3]:
    print("n", len(pts))
    for K in (1, 2, 3, 4, 6, 8, 12, 20):
        t = time.perf_counter()
        c, e = fit1_new._fit1(pts, None, None, eps=0.0, iters=K)
        print("  iters", K, "err", round(e, 4), "ms", round(1000 * (time.perf_counter() - t), 1), c.round(2).tolist())
print("true top (reversed):", (np.array([[640,300],[520,80],[260,80],[150,300]]) * 0.32).tolist())
