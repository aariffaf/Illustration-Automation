import sys, os, json, time, numpy as np
sys.path[:0] = [r"C:\Aariff\Vector_Tracer\dev\grad", r"C:\Aariff\Vector_Tracer"]
from PIL import Image
import svgjson
from measure import render
from detail import masks, scores
R = r"C:\Aariff\Vector_Tracer\dev\grad\regress\runs\r1"
for p in sys.argv[1:]:
    svg = open(os.path.join(R, p, "balanced_off.svg"), encoding="utf-8").read()
    rgb = np.asarray(Image.open(os.path.join(R, p, "original.png")).convert("RGB")); h, w = rgb.shape[:2]
    t = time.perf_counter(); J = svgjson.to_json(svg); back = svgjson.to_svg(J); el = time.perf_counter() - t
    a, b = render(svg, w, h).astype(int), render(back, w, h).astype(int)
    d = np.abs(a - b).max(2)
    nseg = sum(len(s["ncp"]) for sh in J["shapes"] for s in sh["subs"])
    print(p, f"{w}x{h} W={J['W']}", len(J["shapes"]), "shapes", nseg, "segments", len(J["grads"]), "grads", f"{el:.1f}s",
          "diff mean", round(d.mean(), 3), "px>8:", int((d > 8).sum()), "max", d.max(), "KB", len(svg) // 1024, "->", len(back) // 1024)
    M = masks(rgb); sa, sb = scores(rgb, a.astype(np.uint8), M), scores(rgb, b.astype(np.uint8), M)
    print("   ", {k: (sa[k], sb[k]) for k in ("geo_rec%", "struct%", "dE_calm", "false%")})
    if (d > 8).sum():
        ys, xs = np.nonzero(d > 8); print("    first bad px", list(zip(xs[:5], ys[:5])))
