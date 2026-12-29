import sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np, cv2
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
noise = shapes.noise_level(rgb)
src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0) if noise > 0.35 else rgb
pal = shapes.find_palette(src, 24, noise)
print("noise", round(noise, 3), "palette", len(pal))
print(np.rint(pal).astype(int).tolist())
dbg = {}
svg, hx, st = shapes.trace_clean(rgb, debug=dbg)
print(st)
reg = dbg["reg"]
area = np.bincount(reg.ravel())[1:]
print("regions", len(area), "small(<64 fine px)", int((area < 64).sum()), "median", np.median(area))
ch = dbg["chains"]
print("chains", len(ch), "points", sum(len(c.pts) for c in ch.values()), "good%", round(100*np.mean(np.concatenate([c.good for c in ch.values()])),1))
