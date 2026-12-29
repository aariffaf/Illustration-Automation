"""ff_same.py [filter] : trace every exam picture twice (plain maths / machine code) and compare the two results.
Also checks the small helpers on random data."""
import sys, os, glob, time, re
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from vtrace import engine, shapes, fastfit
import exam
fastfit.warm_up()
flt = sys.argv[1] if len(sys.argv) > 1 else ""

# helpers on random data
rng = np.random.default_rng(3)
bad = {"line": 0.0, "circle": 0.0, "circle_none": 0, "ok": 0}
for k in range(4000):
    n = int(rng.integers(3, 120))
    s = np.linspace(0, 1, n)
    if k % 2:
        a = rng.uniform(0, 6.28) + rng.uniform(0.05, 5.0) * s
        r = rng.uniform(1, 400)
        Q = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    else:
        Q = np.stack([s * rng.uniform(2, 90), s * rng.uniform(-40, 40) + rng.uniform(0, 3) * s * s], 1)
    Q = Q + rng.normal(0, rng.choice([0.0, 0.02, 0.2]), Q.shape)
    g = None if k % 5 == 0 else (rng.random(n) < rng.choice([0.2, 0.6, 1.0]))
    tol = float(rng.choice([0.1, 0.12, 0.3]))
    c1, d1, e1 = shapes._line_fit_py(Q, g); c2, d2, e2 = shapes._line_fit(Q, g)
    bad["line"] = max(bad["line"], float(np.abs(e1 - e2).max()), float(np.abs(c1 - c2).max()), float(np.abs(d1 - d2).max()))
    if shapes._ok_py(e1, g, tol) != shapes._ok(e1, g, tol):
        bad["ok"] += 1
    f1, f2 = shapes._circle_fit_py(Q, g), shapes._circle_fit(Q, g)
    if (f1 is None) != (f2 is None):
        bad["circle_none"] += 1
    elif f1 is not None:
        bad["circle"] = max(bad["circle"], float(np.abs(f1[2] - f2[2]).max()))
        if shapes._ok_py(f1[2], g, tol) != shapes._ok(f2[2], g, tol):
            bad["ok"] += 1
print("helpers, 4000 random cases: largest difference line %.1e, circle %.1e; found/not-found differs %d; pass/fail differs %d"
      % (bad["line"], bad["circle"], bad["circle_none"], bad["ok"]))

same = diff = 0
ta = tb = 0.0
for p in exam.inputs(flt):
    rgb = engine.load(p)
    fastfit.HAVE = False
    t = time.perf_counter(); a = shapes.trace_clean(rgb, 24)[0]; ta += time.perf_counter() - t
    fastfit.HAVE = True
    t = time.perf_counter(); b = shapes.trace_clean(rgb, 24)[0]; tb += time.perf_counter() - t
    if a == b:
        same += 1
    else:
        diff += 1
        h, w = rgb.shape[:2]
        ia, ib = exam.render_svg(a, w * 4, h * 4), exam.render_svg(b, w * 4, h * 4)
        d = np.abs(ia.astype(int) - ib.astype(int)).max(-1)
        print("  differs: %-22s points %d -> %d; pixels that differ at 4x zoom: %d (%.4f %%)"
              % (os.path.basename(p), exam.count_anchors(a), exam.count_anchors(b), int((d > 40).sum()), 100 * (d > 40).mean()))
print(f"{same} results identical, {diff} differ; time plain {ta:.1f} s, machine code {tb:.1f} s")
