"""t13.py <case_level> [old module file]: compare the label map and the measured points of two engine versions"""
import sys, importlib.util
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, shapes as new
SP = r"C:\Aariff\Vector_Tracer\dev\phase3"
oldf = sys.argv[2] if len(sys.argv) > 2 else SP + r"\shapes_v4.py"
spec = importlib.util.spec_from_file_location("shapes_old", oldf)
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
res = {}
for name, M in (("old", old), ("new", new)):
    dbg = {}
    svg, hx, st = M.trace_clean(rgb, debug=dbg)
    res[name] = dbg
    g = np.concatenate([c.good for c in dbg["chains"].values() if not c.frame])
    print(name, "regions", st["regions"], "chains", len(dbg["chains"]), "good %.1f%%" % (100 * g.mean()),
          {k: st[k] for k in ("lines", "arcs", "curves", "circles")})
a, b = res["old"]["labels"], res["new"]["labels"]
S = res["new"]["S"]
if a.shape == b.shape:
    d = a != b
    print("label pixels that differ:", int(d.sum()), "of", d.size)
    if d.any():
        nc, lbl, stats, cen = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:14] + 1
        pal_o, pal_n = res["old"]["pal"], res["new"]["pal"]
        hx = lambda c: "#%02x%02x%02x" % tuple(int(round(v)) for v in c)
        for i in order:
            ys, xs = np.nonzero(lbl == i)
            print(f"   at ({cen[i][0] / S:.1f}, {cen[i][1] / S:.1f}) px, {stats[i, cv2.CC_STAT_AREA]} fine px, box {stats[i, 2] / S:.1f}x{stats[i, 3] / S:.1f}: "
                  f"old {hx(pal_o[a[ys[0], xs[0]]])} new {hx(pal_n[b[ys[0], xs[0]]])}")
