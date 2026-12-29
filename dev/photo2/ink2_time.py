"""ink2_time.py <photo> [window x0,y0,x1,y1] : where the time of the new ink method goes + a picture of its parts
(grey = solid black areas, black = lines, red = white lines inside black)."""
import os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, redraw, photo, shapes
D = r"C:\Aariff\Vector_Tracer\samples\photos"
name = sys.argv[1]
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
rgb = engine.load(f)
h, w = rgb.shape[:2]
redraw.ink_parts(rgb, key="k")                       # fills the cache (AI steps)
t = time.perf_counter(); parts = redraw.ink_parts(rgb, key="k"); t_parts = time.perf_counter() - t
t = time.perf_counter(); field = redraw.ink_field(parts); t_field = time.perf_counter() - t
from skimage.measure import find_contours
t = time.perf_counter(); cs = find_contours(np.pad(field, 1), 0.5); t_cont = time.perf_counter() - t
t = time.perf_counter(); d, n = redraw.field_path(field, redraw.SS); t_path = time.perf_counter() - t
lens = np.array([len(c) for c in cs])
print(f"{name}: parts {t_parts:.2f} s, field {t_field:.2f} s, contours {t_cont:.2f} s ({len(cs)} outlines, {lens.sum()} points, "
      f"{(lens < 60).sum()} shorter than 60), outline+fit {t_path:.2f} s -> {n} pieces; lines out {len(parts['out'])}, inside {len(parts['inside'])}")
import cProfile, pstats
pr = cProfile.Profile(); pr.enable(); redraw.field_path(field, redraw.SS); pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(14)
if len(sys.argv) > 2:
    x0, y0, x1, y1 = [float(v) for v in sys.argv[2].split(",")]
    W, H = parts["W"], parts["H"]
    Z = 4
    a, b, c, e = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
    img = np.full(((e - b) * Z, (c - a) * Z, 3), 255, np.uint8)
    img[cv2.resize(parts["dark"][b:e, a:c].astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST) > 0] = (170, 170, 170)
    for items, col in ((parts["out"], (0, 0, 0)), (parts["inside"], (0, 0, 230))):
        for q, closed in items:
            cv2.polylines(img, [np.round((q - [a, b]) * Z).astype(np.int32).reshape(-1, 1, 2)], closed, col, 2, cv2.LINE_AA)
    src = cv2.resize(cv2.resize(rgb, (W, H))[b:e, a:c], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    out = os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo2", f"parts_{name}.png")
    cv2.imwrite(out, np.vstack([cv2.cvtColor(src, cv2.COLOR_RGB2BGR), img]))
    print(out)
