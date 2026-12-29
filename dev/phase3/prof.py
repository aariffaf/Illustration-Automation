"""prof.py <picture> [rows] : where does the Clean method spend its time on this picture?"""
import sys, time, cProfile, pstats, io
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes, fastfit
fastfit.warm_up()
rgb = engine.load(sys.argv[1])
rows = int(sys.argv[2]) if len(sys.argv) > 2 else 28
pr = cProfile.Profile()
t = time.perf_counter()
pr.enable()
svg, hexes, st = shapes.trace_clean(rgb, 24)
pr.disable()
print("total %.2f s" % (time.perf_counter() - t), "size", rgb.shape[1], "x", rgb.shape[0],
      {k: st.get(k) for k in ("work", "regions", "lines", "arcs", "curves", "circles", "noise", "steps")})
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(rows)
for line in s.getvalue().splitlines():
    if line.strip() and not line.startswith(("   Ordered", "   List")):
        print(line[:150])
