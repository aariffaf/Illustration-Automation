import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
dbg = {}
svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
sup = max((s for s in dbg["supers"] if not s["frame"]), key=lambda s: len(s["P"]))
P, G = sup["P"], sup["G"]
print("n", len(P), "good", G.mean().round(3), "idx", sup["idx"])
c = np.array([160.0, 160.0]); r = 128.0
dev = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - r
print("true-circle dev: good max", np.abs(dev[G]).max().round(3), "rms", np.sqrt((dev[G] ** 2).mean()).round(4), "| not-good max", np.abs(dev[~G]).max().round(3) if (~G).any() else None)
big = np.flatnonzero(np.abs(dev) > 0.1)
print("points with |dev|>0.1:", len(big))
for i in big[:40]:
    print("  ", i, P[i], "dev", dev[i].round(3), "good", G[i])
f = shapes._circle_fit(P, G)
print("fit", f[0], f[1], "good max", f[2][G].max(), "all max", f[2].max())
