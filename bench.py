"""Benchmark: plain VTracer vs our presets on every image in samples/.
usage: python bench.py [sample-name-filter] [preset,preset,...]"""
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vtracer
from vtrace import engine

OUT = os.path.join(HERE, "output", "bench")
os.makedirs(OUT, exist_ok=True)
flt = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "all" else ""
presets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["illustration", "logo", "poster"]


def line(label, t, s):
    print(f"  {label:13s}: {t:5.2f}s  colors={s.get('colors', '-'):>3} paths={s['paths']:6d} points={s['points']:7d}"
          f" {s['kb']:7.1f}KB  dE={s['mean_dE']:5.2f}  shape_err={s['shape_err%']:5.2f}%")


for p in sorted(glob.glob(os.path.join(HERE, "samples", "*.*"))):
    name = os.path.splitext(os.path.basename(p))[0]
    if flt not in name:
        continue
    rgb = engine.load(p)
    h, w = rgb.shape[:2]
    print(f"\n== {name} {w}x{h}")
    t = time.perf_counter()
    base = vtracer.Config().convert_pixels(np.dstack([rgb, np.full((h, w), 255, np.uint8)]).tobytes(), w, h)
    line("plain vtracer", time.perf_counter() - t, {**engine.svg_stats(base), **engine.score(rgb, engine.render(base, w, h))})
    for pr in presets:
        r = engine.trace(p, engine.Options.from_preset(pr), do_score=True)
        open(os.path.join(OUT, f"{name}_{pr}.svg"), "w").write(r.svg)
        line(pr, r.timings["total"], r.stats)
