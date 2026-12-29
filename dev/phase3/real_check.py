"""real_check.py <sample file> : trace a real sample with the old Logo method and the new Clean method,
render both, measure how far each is from the picture, write a side-by-side close-up."""
import sys, os, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine
import exam
f = sys.argv[1]
rgb = engine.load(f)
h, w = rgb.shape[:2]
out = {}
for name in ("logo", "clean"):
    t = time.perf_counter()
    r = engine.trace(f, engine.Options.from_preset(name))
    sec = time.perf_counter() - t
    img = exam.render_svg(r.svg, w, h)
    d = np.abs(img.astype(int) - rgb.astype(int)).max(-1)
    out[name] = (r.svg, img)
    print(f"{name:6s} {sec:5.1f} s  points {exam.count_anchors(r.svg):6d}  mean colour difference {d.mean():.2f}  pixels off by more than 60: {100 * (d > 60).mean():.2f} %")
if len(sys.argv) > 4:
    x0, y0, sz = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    Z = 8
    tiles = [cv2.resize(rgb[y0:y0 + sz, x0:x0 + sz], (sz * Z, sz * Z), interpolation=cv2.INTER_NEAREST)]
    for name in ("logo", "clean"):
        big = exam.render_svg(out[name][0], w * Z, h * Z)
        tiles.append(big[y0 * Z:(y0 + sz) * Z, x0 * Z:(x0 + sz) * Z])
    sheet = np.hstack(tiles)
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_" + os.path.splitext(os.path.basename(f))[0] + ".png")
    cv2.imwrite(p, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("close-up (picture | Logo method | Clean method), 8x zoom:", p)
