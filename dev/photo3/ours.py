"""ours.py [photo] : every method of our tool on one photo -> SVG files + times (study: us against Illustrator)."""
import os, sys, time, json
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
sys.stdout.reconfigure(encoding="utf-8")
from vtrace import engine
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
os.makedirs(OUT, exist_ok=True)
name = sys.argv[1] if len(sys.argv) > 1 else "hilux"
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
runs = [("auto", "auto", {}), ("ink", "ink", {}), ("ink_strokes", "ink", {"strokes": True}), ("ink_classic", "ink", {"classic": True}),
        ("cartoon", "cartoon", {}), ("cartoon_classic", "cartoon", {"classic": True}), ("illustration", "illustration", {}), ("c16", "c16", {}), ("c6", "c6", {}),
        ("clean", "clean", {}), ("lineart", "lineart", {})]
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
rows = {}
for tag, preset, kw in runs:
    if only and tag not in only:
        continue
    t = time.perf_counter()
    try:
        r = engine.trace(f, engine.Options.from_preset(preset, **kw))
    except Exception as e:
        print(f"{tag:14s} FAILED {type(e).__name__}: {e}")
        continue
    dt = time.perf_counter() - t
    open(os.path.join(OUT, f"ours_{name}_{tag}.svg"), "w", encoding="utf-8").write(r.svg)
    st = r.stats
    rows[tag] = dict(sec=round(dt, 2), kind=r.kind, paths=st.get("paths"), points=st.get("points"), kb=st.get("kb"))
    print(f"{tag:14s} {r.kind:14s} {dt:6.2f} s  paths {st.get('paths')}  points {st.get('points')}  {st.get('kb')} KB")
if not only:
    json.dump(rows, open(os.path.join(OUT, f"ours_{name}.json"), "w"), indent=1)
