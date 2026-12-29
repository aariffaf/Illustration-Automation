"""dbg_real.py <picture> x0 y0 x1 y1 [labels] : what the Clean method does inside a window of a real sample.
Prints the pieces (lines / arcs / curves) of every border that passes through the window; with 'labels' also the
fine label map as text."""
import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from vtrace import engine, shapes
f = sys.argv[1]
x0, y0, x1, y1 = (float(v) for v in sys.argv[2:6])
rgb = engine.load(f)
dbg = {}
svg, hexes, st = shapes.trace_clean(rgb, 24, debug=dbg)
S, chains, supers, labels, reg = dbg["S"], dbg["chains"], dbg["supers"], dbg["labels"], dbg["reg"]
print("S", S, "palette", [tuple(int(v) for v in c) for c in dbg["pal"]], st)
if "labels" in sys.argv:
    L = labels[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)]
    chars = ".#abcdefghijklmnop"
    for row in L:
        print("".join(chars[v] for v in row))


def inside(P):
    return bool(((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)).any())


def show(p):
    k = p[0]
    if k == "L":
        return "L (%.2f,%.2f)->(%.2f,%.2f)" % (*p[1], *p[2])
    if k == "A":
        return "A (%.2f,%.2f)->(%.2f,%.2f) r=%.2f sweep=%.0fdeg" % (*p[1], *p[2], p[4], np.degrees(p[5]))
    if k == "C":
        return "C (%.2f,%.2f)->(%.2f,%.2f)" % (*p[1], *p[4])
    return str(k)


for k, ch in chains.items():
    if not inside(ch.pts):
        continue
    g = ch.good
    print(f"chain {k}: {'closed' if ch.closed else 'open'} regions {ch.left}|{ch.right} points {len(ch.pts)} measured exactly {int(g.sum())}/{len(g)}"
          f" from ({ch.pts[0][0]:.1f},{ch.pts[0][1]:.1f}) to ({ch.pts[-1][0]:.1f},{ch.pts[-1][1]:.1f}) pieces {len(ch.prims or [])}")
    for p in (ch.prims or []):
        print("     ", show(p))
