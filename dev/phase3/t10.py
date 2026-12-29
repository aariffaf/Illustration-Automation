import sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
calls = []
orig = shapes.fit_cubics
nfit = [0]
of1 = shapes._fit1
def f1(*a, **k):
    nfit[0] += 1
    return of1(*a, **k)
shapes._fit1 = f1
def spy(pts, t0, t1, eps, count_only=False):
    if count_only: return orig(pts, t0, t1, eps, True)
    c0 = nfit[0]; t = time.perf_counter()
    r = orig(pts, t0, t1, eps)
    calls.append((pts.copy(), t0, t1, eps, r, nfit[0] - c0, time.perf_counter() - t)); return r
shapes.fit_cubics = spy
shapes.trace_clean(rgb)
tot = 0
for pts, t0, t1, eps, r, nf, dt in calls:
    dl = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    L = np.r_[0, np.cumsum(dl)]
    tot += dt
    print(f"n={len(pts)} len={dl.sum():.0f} t0={'Y' if t0 is not None else '-'} t1={'Y' if t1 is not None else '-'} eps={eps:.2f} -> {len(r)} cubics, fits {nf}, {dt*1000:.0f} ms; pieces(px): {[round(float(L[b]-L[a])) for _, a, b in r]}")
print("total fit_cubics time", round(tot, 2), "calls", len(calls))
