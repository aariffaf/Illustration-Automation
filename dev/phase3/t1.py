import sys, time, traceback
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np
names = sys.argv[1:] or ["shapes_basic_B"]
for n in names:
    ext = "jpg" if n.endswith("_C") else "png"
    p = rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}"
    rgb = engine.load(p)
    t = time.perf_counter()
    try:
        svg, pal, st = shapes.trace_clean(rgb)
    except Exception:
        traceback.print_exc(); continue
    dt = time.perf_counter() - t
    open(rf"C:\Aariff\Vector_Tracer\dev\phase3\{n}.svg", "w").write(svg)
    print(n, f"{dt:.2f}s", pal, st, len(svg))
