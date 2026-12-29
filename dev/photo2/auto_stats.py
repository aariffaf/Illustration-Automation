"""auto_stats.py : what Auto measures on every sample / exam picture / wallpaper, plus candidate new measures
(mid_area = grey that is an AREA, not just the soft edge of a line; grad = share of pixels inside a soft gradient)."""
import glob, os, sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine


def extra(rgb):
    big = max(rgb.shape[:2])
    if big > 1000:
        f = 1000 / big
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = np.ones((5, 5), np.uint8)
    dark_near = cv2.dilate((g < 80).astype(np.uint8), k) > 0
    light_near = cv2.dilate((g > 175).astype(np.uint8), k) > 0
    mid = (g >= 80) & (g <= 175)
    mid_area = float((mid & ~(dark_near & light_near)).mean())
    # soft shading: pixels whose surroundings change slowly but steadily (not flat, not an edge)
    gf = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0)
    gx, gy = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.hypot(gx, gy)
    grad = float(((mag > 0.25) & (mag < 4.0)).mean())
    flat = float((mag <= 0.25).mean())
    return mid_area, grad, flat


files = sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\*.*")) + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\photos\*.*"))
files += sorted(glob.glob(r"C:\Aariff\Vector_Tracer\exam\in\*_A.png"))[:16] + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\exam\in\*_C.jpg"))[:16]
files += sorted(glob.glob(r"C:\Windows\Web\Wallpaper\*\*.jpg"))[:8] + sorted(glob.glob(r"C:\Windows\Web\Screen\*.jpg"))[:4]
print(f"{'picture':28s} {'auto':12s} kind  cover32 cover8 flat_rest line | mid_area  grad  flat")
for f in files:
    try:
        rgb = engine.load(f)
    except Exception as e:
        continue
    a = engine.analyse(rgb)
    m, gr, fl = extra(rgb)
    print(f"{os.path.basename(f)[:28]:28s} {engine.auto_pick(rgb):12s} {a['kind']:5s} {a['cover32']:6.3f} {a['cover8']:6.3f} {a['flat_rest']:8.3f} "
          f"{str(a['line_like'])[0]:>4s} | {m:7.4f} {gr:6.3f} {fl:6.3f}")
