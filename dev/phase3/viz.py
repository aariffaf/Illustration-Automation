"""viz.py <case_level> [contestant] [x0 y0 size]  -> side-by-side input / result / truth / difference"""
import sys, os
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
import exam
key = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "clean"
case, lv = key.rsplit("_", 1)
size, ext = exam.LEVELS[lv]
svg = open(os.path.join(exam.EX, "out", name, key + ".svg"), encoding="utf-8").read()
V = 1280
res = exam.render_svg(svg, V, V)
tr = cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(exam.EX, "truth", case + ".png")), cv2.COLOR_BGR2RGB), (V, V), interpolation=cv2.INTER_AREA)
inp = cv2.cvtColor(cv2.imread(os.path.join(exam.EX, "inputs", f"{key}.{ext}")), cv2.COLOR_BGR2RGB)
inp = cv2.resize(inp, (V, V), interpolation=cv2.INTER_NEAREST)
d = np.abs(res.astype(int) - tr.astype(int)).max(-1)
diff = (tr.astype(np.float32) * 0.35 + 160).clip(0, 255).astype(np.uint8)
diff[d > 40] = (230, 0, 0)
if len(sys.argv) > 5:
    x0, y0, sz = (int(float(v) * V / size) for v in sys.argv[3:6])
    crop = lambda im: cv2.resize(im[y0:y0 + sz, x0:x0 + sz], (640, 640), interpolation=cv2.INTER_NEAREST)
    tiles = [crop(inp), crop(res), crop(tr), crop(diff)]
else:
    tiles = [cv2.resize(t, (640, 640), interpolation=cv2.INTER_AREA) for t in (inp, res, tr, diff)]
sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
out = rf"C:\Aariff\Vector_Tracer\dev\phase3\viz_{key}.png"
cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
print(out, "wrong px %", round(float((d > 40).mean() * 100), 3))
