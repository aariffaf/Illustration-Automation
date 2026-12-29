import sys, json
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np, cv2
def stats(n):
    ext = "jpg" if n.endswith("_C") else "png"
    rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
    k = np.ones((3, 3), np.uint8)
    rng = (cv2.dilate(rgb, k).astype(np.int16) - cv2.erode(rgb, k)).max(-1)
    strong = (rng > 80).astype(np.uint8)
    dist = cv2.distanceTransform(1 - strong, cv2.DIST_L2, 5)
    ring = (dist >= 2.5) & (dist <= 6)
    r = rng[ring]
    meta = json.load(open(rf"C:\Aariff\Vector_Tracer\exam\truth\{n[:-2]}.json"))
    pal = np.array([[int(c[i:i+2], 16) for i in (1, 3, 5)] for c in meta["colors"]], np.float32)
    d = np.sqrt(((rgb[:, :, None, :].astype(np.float32) - pal[None, None]) ** 2).sum(-1)).min(-1)
    out = [n, "noise", round(shapes.noise_level(rgb), 3), "ring p25/p50/p75", *(np.percentile(r, [25, 50, 75]).round(1).tolist() if len(r) else [0])]
    for lo, hi in ((1.5, 3), (3, 6), (6, 12), (12, 99)):
        m = (dist >= lo) & (dist < hi)
        if m.any():
            out.append(f"d{lo}-{hi}: mean {d[m].mean():.1f} p95 {np.percentile(d[m], 95):.1f}")
    print(*out)
for n in sys.argv[1:]:
    stats(n)
