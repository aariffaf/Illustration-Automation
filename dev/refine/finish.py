"""score the GPU-refined SVGs against the starting ones. usage: finish.py <out dir with *_fit.json>"""
import sys, os, json, numpy as np
sys.path[:0] = [r"C:\Aariff\Vector_Tracer\dev\grad", r"C:\Aariff\Vector_Tracer", os.path.dirname(os.path.abspath(__file__))]
from PIL import Image
import svgjson
from measure import render
from detail import masks, scores
R = r"C:\Aariff\Vector_Tracer\dev\grad\regress\runs\r1"
od = sys.argv[1]
K = ("geo_rec%", "struct%", "dE_calm", "false%")
rows = {}
for f in sorted(os.listdir(od)):
    if not f.endswith("_fit.json"):
        continue
    p = f[:-9]
    rgb = np.asarray(Image.open(os.path.join(R, p, "original.png")).convert("RGB")); h, w = rgb.shape[:2]; M = masks(rgb)
    svg = svgjson.to_svg(json.load(open(os.path.join(od, f))))
    open(os.path.join(od, p + "_refined.svg"), "w", encoding="utf-8").write(svg)
    res = {}
    for name, s in (("start (off)", open(os.path.join(R, p, "balanced_off.svg"), encoding="utf-8").read()),
                    ("start (light)", open(os.path.join(R, p, "balanced_light.svg"), encoding="utf-8").read()),
                    ("refined", svg)):
        img = render(s, w, h); res[name] = {**{k: scores(rgb, img, M)[k] for k in K}, "KB": len(s.encode()) // 1024}
        if name == "refined":
            Image.fromarray(img).save(os.path.join(od, p + "_refined.png"))
    res["today"] = {k: json.load(open(os.path.join(R, p, "scores.json")))["today"][k] for k in K}
    lg = json.load(open(os.path.join(od, p + "_fit_log.json")))
    res["gpu"] = {"seconds": lg["seconds"], "iters": lg["iters"], "mse": [round(lg["mse0"], 5), round(lg["mse1"], 5)]}
    rows[p] = res
    print(p); [print("   ", k, v) for k, v in res.items()]
json.dump(rows, open(os.path.join(od, "summary.json"), "w"), indent=1)
