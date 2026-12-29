"""auto_probe.py : numbers that could tell 'flat art with JPEG dirt' from 'detailed illustration' (for Auto mode)."""
import sys, glob, os, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, shapes
files = sorted(glob.glob(r"C:\Aariff\Vector_Tracer\exam\inputs\*_C.jpg")) + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\*.png")) \
    + sorted(glob.glob(r"C:\Windows\Web\Wallpaper\*\*.jpg"))[:3]
for p in files:
    rgb = engine.load(p)
    if max(rgb.shape[:2]) > 1600:
        f = 1600 / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    a = engine.analyse(rgb)
    t = time.perf_counter()
    noise = shapes.noise_level(rgb)
    src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0) if noise > 0.35 else rgb
    pal = shapes.find_palette(src, 24, noise)
    lut = shapes._nearest_lut(pal)
    q = src >> 2
    hard = lut[(q[..., 0].astype(np.int32) << 12) | (q[..., 1].astype(np.int32) << 6) | q[..., 2]]
    d = np.sqrt(((src.astype(np.float32) - pal[hard]) ** 2).sum(-1))
    near = float((d < 18 + 14 * noise).mean())
    dt = time.perf_counter() - t
    print("%-28s pick %-12s kind %-4s cover8 %.2f noise %.2f | colours %2d, pixels near a found colour %.3f | %.2f s"
          % (os.path.basename(p)[:28], engine.auto_pick(rgb), a["kind"], a["cover8"], noise, len(pal), near, dt))
