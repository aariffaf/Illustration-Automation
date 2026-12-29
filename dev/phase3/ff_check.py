"""ff_check.py : the machine-code curve fit must give the same answers as the plain one. Also times both."""
import sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from vtrace import shapes, fastfit
print("numba available:", fastfit.HAVE)
t = time.perf_counter(); fastfit.warm_up(); print("warm-up %.2f s" % (time.perf_counter() - t))
rng = np.random.default_rng(7)
cases = []
for k in range(3000):
    n = int(rng.choice([2, 3, 4, 6, 9, 15, 30, 60, 100, 200, 400]))
    kind = k % 4
    s = np.sort(rng.uniform(0, 1, n)); s[0], s[-1] = 0.0, 1.0
    if kind == 0:                                   # one true cubic
        c = rng.uniform(-40, 40, (4, 2))
        P = shapes._bez(c, s)
    elif kind == 1:                                 # arc
        a0, a1, r = rng.uniform(0, 6.28), rng.uniform(0.2, 4.5), rng.uniform(3, 80)
        a = a0 + a1 * s
        P = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    elif kind == 2:                                 # wavy line (needs more than one curve)
        P = np.stack([s * 120, 9 * np.sin(s * rng.uniform(3, 20))], 1)
    else:                                           # corner
        P = np.stack([s * 60, np.abs(s - 0.5) * 50], 1)
    P = P + rng.normal(0, rng.choice([0.0, 0.03, 0.15]), P.shape)
    d0 = shapes._unit(P[min(2, n - 1)] - P[0]); d1 = shapes._unit(P[max(n - 3, 0)] - P[-1])
    t0 = d0 if rng.random() < 0.5 else None
    t1 = d1 if rng.random() < 0.5 else None
    eps = float(rng.choice([0.0, 0.16, 0.4]))
    cases.append((np.ascontiguousarray(P), t0, t1, eps))
worst_c, worst_e, flips = 0.0, 0.0, 0
ta = time.perf_counter(); A = [shapes._fit1_py(P, t0, t1, eps) for P, t0, t1, eps in cases]; ta = time.perf_counter() - ta
tb = time.perf_counter(); B = [shapes._fit1(P, t0, t1, eps) for P, t0, t1, eps in cases]; tb = time.perf_counter() - tb
for (P, t0, t1, eps), (ca, ea), (cb, eb) in zip(cases, A, B):
    worst_c = max(worst_c, float(np.abs(np.asarray(ca) - np.asarray(cb)).max()))
    worst_e = max(worst_e, abs(ea - eb))
    if eps > 0 and (ea <= eps) != (eb <= eps):
        flips += 1
print(f"{len(cases)} fits: largest difference in control points {worst_c:.2e}, in the miss {worst_e:.2e}, fits/does-not-fit answers that differ: {flips}")
print(f"plain {ta:.2f} s, machine code {tb:.2f} s  ->  {ta / tb:.0f}x faster")
