import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
np.set_printoptions(precision=2, suppress=True)
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
dbg = {}
svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
print(st)
ch = dbg["chains"]
def pstr(p):
    if p[0] == "L": return f"L {p[1].round(2)}->{p[2].round(2)}"
    if p[0] == "A": return f"A {p[1].round(2)}->{p[2].round(2)} c={p[3].round(2)} r={p[4]:.2f} sw={np.degrees(p[5]):.1f}"
    if p[0] == "C": return f"C {p[1].round(2)}->{p[4].round(2)}"
    if p[0] == "O": return f"O c={p[1].round(2)} r={p[2]:.2f}"
    return str(p[0])
for si, sup in enumerate(dbg["supers"]):
    if sup["frame"]: continue
    P = sup["P"]
    print(f"\nsuper {si}: closed={sup['closed']} single={sup['single']} n={len(P)} members={[(k, r, ch[k].left, ch[k].right, len(ch[k].pts)) for k, r in sup['seq']]} idx={sup['idx']} good={sup['G'].mean():.2f}")
    print("   start", P[0].round(2), "end", P[-1].round(2), "bound", sorted(k for k in sup["bound"]), "J", {k: v.round(2) for k, v in sup["J"].items()})
    for it in sup["prims"][:14]:
        print("   ", pstr(it[0]), it[1], it[2])
