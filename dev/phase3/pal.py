"""pal.py [filter]: palettes the engine finds for the exam inputs, next to the true colours"""
import sys, glob, os, re
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np, cv2
flt = sys.argv[1] if len(sys.argv) > 1 else "_C"
for f in sorted(glob.glob(r"C:\Aariff\Vector_Tracer\exam\inputs\*")):
    n = os.path.splitext(os.path.basename(f))[0]
    if flt not in n:
        continue
    rgb = engine.load(f)
    noise = shapes.noise_level(rgb)
    src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0) if noise > 0.35 else rgb
    pal = shapes.find_palette(src, 24, noise)
    truth = open(rf"C:\Aariff\Vector_Tracer\exam\truth\{n.rsplit('_', 1)[0]}.svg").read()
    tc = sorted(set(re.findall(r'(?:fill|stroke)="(#[0-9a-f]{6})"', truth)))
    tca = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in tc], np.float32)
    out = []
    for c in pal:
        d = np.linalg.norm(tca - c, axis=1)
        out.append("#%02x%02x%02x(%s %+d)" % (*[int(round(v)) for v in c], tc[int(d.argmin())], round(float(d.min()))))
    miss = [t for i, t in enumerate(tc) if np.linalg.norm(pal - tca[i], axis=1).min() > 40]
    print("%-18s %.2f" % (n, noise), " ".join(out), ("  MISSING " + " ".join(miss)) if miss else "")
