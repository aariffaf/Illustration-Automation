"""t14.py <case_level> x0 y0 x1 y1 [what]: ASCII picture of the fine label map (what = labels | reg)"""
import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from vtrace import engine, shapes
n = sys.argv[1]
x0, y0, x1, y1 = (float(v) for v in sys.argv[2:6])
what = sys.argv[6] if len(sys.argv) > 6 else "labels"
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
dbg = {}
svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
S = dbg["S"]
L = dbg[what]
sub = L[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)]
ids = sorted(set(sub.ravel().tolist()))
sym = {v: "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"[i % 62] for i, v in enumerate(ids)}
if what == "labels":
    print({sym[v]: "#%02x%02x%02x" % tuple(int(round(c)) for c in dbg["pal"][v]) for v in ids})
else:
    print({sym[v]: v for v in ids})
for r, row in enumerate(sub):
    print("%7.2f " % (y0 + r / S) + "".join(sym[v] for v in row))
