"""auto_probe2.py : for photos and for the exam's JPEG pictures: colours the Clean method finds, share of flat pixels."""
import sys, glob, os
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, shapes
files = sorted(glob.glob(r"C:\Windows\Web\Wallpaper\*\*.jpg")) + sorted(glob.glob(r"C:\Windows\Web\Screen\*.jpg")) \
    + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\photos\*.*")) + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\*.png")) \
    + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\exam\inputs\*_C.jpg"))
k3 = np.ones((3, 3), np.uint8)
for p in files:
    try:
        rgb = engine.load(p)
    except Exception as e:
        continue
    big = max(rgb.shape[:2])
    if big > 1000:
        f = 1000 / big
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    a = engine.analyse(rgb)
    noise = shapes.noise_level(rgb)
    src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0) if noise > 0.35 else rgb
    pal = shapes.find_palette(src, 24, noise)
    flat = float(((cv2.dilate(src, k3).astype(np.int16) - cv2.erode(src, k3)).max(-1) <= 8 + 6 * noise).mean())
    print("%-34s kind %-4s line_like %-5s cover8 %.2f noise %.2f | colours %2d | flat pixels %.2f"
          % (os.path.basename(os.path.dirname(p))[:10] + "/" + os.path.basename(p)[:22], a["kind"], a["line_like"], a["cover8"], noise, len(pal), flat))
