"""levels.py : STEP 3 - three detail levels (the slider), each = gradient shapes (+ pen lines from STEP 2).
  smooth   : the gradient shapes as the first prototype (crumb pre-clean 6 px), no pen lines
  balanced : pre-clean 2 px + the clear lines as pen strokes
  detailed : no pre-clean (every small piece goes through the slope test) + finer lines as pen strokes
usage: levels.py [crops=bird,rose_flower,leaf_green,...] [levels=smooth,balanced,detailed]
writes out/<crop>/L_<level>.svg + times.json + out/levels.json"""
import json, os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import regrad, pen_lines
from detail import masks, scores, svg_stats
from measure import render, CROPS, OUT

CFG = {"smooth": ({}, None), "balanced": ({"pre": 2}, "balanced"), "detailed": ({"pre": 0}, "detailed"),
       # the same three, with STEP 1 object parts (MobileSAM, dev/sam/parts.py) as borders shapes may not cross
       "psmooth": ({"parts": 1}, None), "pbalanced": ({"pre": 2, "parts": 1}, "balanced"),
       "pdetailed": ({"pre": 0, "parts": 1}, "detailed")}
PARTS = r"C:\Aariff\Vector_Tracer\dev\sam\out"

if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    crops = kv.get("crops", "bird,rose_flower,leaf_green,leaf_yellow,rose_leaves").split(",")
    levels = kv.get("levels", "smooth,balanced,detailed").split(",")
    rp = os.path.join(OUT, "levels.json")
    res = json.load(open(rp)) if os.path.exists(rp) else {}
    for crop in crops:
        rgb = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
        h, w = rgb.shape[:2]
        M = masks(rgb)
        od = os.path.join(OUT, crop)
        tp = os.path.join(od, "times.json"); times = json.load(open(tp))
        for lv in levels:
            P, pl = CFG[lv]
            P = dict(P)
            if P.pop("parts", 0):
                P["parts_map"] = np.load(os.path.join(PARTS, crop + "_parts.npy")).astype(np.int64)
            t = time.perf_counter()
            svg, info = regrad.run(rgb, P)
            nl = {"lines": 0, "paths": 0}
            if pl:
                frag, nl = pen_lines.lines(rgb, render(svg, w, h), pl)
                svg = svg.replace("</svg>", frag + "\n</svg>")
            el = round(time.perf_counter() - t, 2)
            name = "L_" + lv
            open(os.path.join(od, name + ".svg"), "w", encoding="utf-8").write(svg)
            times[name] = el
            s = {**svg_stats(svg), "time": el, **scores(rgb, render(svg, w, h), M), "pen_lines": nl["lines"], "pen_paths": nl["paths"],
                 "P": {k: v for k, v in P.items() if k != "parts_map"}}
            res.setdefault(crop, {})[lv] = s
            print(f"{crop:12s} {lv:9s} objects {s['paths']:5d} (pen paths {nl['paths']}, {nl['lines']} lines) KB {s['KB']:5.0f} "
                  f"t {el:5.1f}s | geo {s['geo_rec%']:5.1f} struct {s['struct%']:5.1f} dEc {s['dE_calm']:4.2f} false {s['false%']:4.2f}", flush=True)
        json.dump(times, open(tp, "w"), indent=1)
        json.dump(res, open(rp, "w"), indent=1)
