import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
for n in sys.argv[1:]:
    ext = "jpg" if n.endswith("_C") else "png"
    rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
    dbg = {}
    svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
    g = np.concatenate([s["G"] for s in dbg["supers"] if not s["frame"]])
    print(n, "noise", st["noise"], "regions", st["regions"], "good points %.0f%%" % (100 * g.mean()), "supers", len(dbg["supers"]), "fallbacks", st["fallbacks"], {k: st[k] for k in ("lines", "arcs", "curves", "circles")})
