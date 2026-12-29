"""quick tuning of repair.py on the finished s1400 SVGs (no slow paint step). usage: try_repair.py pics=a,b keys=balanced_light k=v..."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); GRAD = os.path.dirname(HERE)
sys.path.insert(0, GRAD); sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from PIL import Image
import repair
from detail import masks, scores
from measure import render
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pics = kv.pop("pics").split(","); keys = kv.pop("keys", "balanced_light").split(","); tag = kv.pop("tag", "t")
par = {k: (tuple(float(x) for x in v.split("/")) if "/" in v else float(v) if "." in v else int(v)) for k, v in kv.items()}
src = os.path.join(HERE, "runs", "s1400")
for p in pics:
    rgb = np.asarray(Image.open(os.path.join(src, p, "original.png")).convert("RGB")); h, w = rgb.shape[:2]; M = masks(rgb)
    for k in keys:
        svg = open(os.path.join(src, p, k + ".svg"), encoding="utf-8").read()
        a = scores(rgb, render(svg, w, h), M)
        t = time.perf_counter(); frag, info = repair.repair(rgb, svg, **par); el = time.perf_counter() - t
        out = svg.replace("</svg>", frag + "\n</svg>")
        os.makedirs(os.path.join(HERE, "try", tag), exist_ok=True)
        open(os.path.join(HERE, "try", tag, f"{p}_{k}.svg"), "w", encoding="utf-8").write(out)
        b = scores(rgb, render(out, w, h), M)
        print(f"{p:18s} {k:16s} {el:5.1f}s KB {len(svg)//1024}->{len(out)//1024}  " +
              "  ".join(f"{c} {a[c]}->{b[c]}" for c in ("geo_rec%", "struct%", "dE_calm", "false%")), info["rounds"], flush=True)
