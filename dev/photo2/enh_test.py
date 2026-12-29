"""enh_test.py <small photo> <sharp twin or -> [x0 y0 x1 y1 in 0..1] [kinds]
Small picture -> plain enlarge / fast AI enlarge / best AI enlarge / the sharp twin, one window side by side."""
import os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, enhance
D = r"C:\Aariff\Vector_Tracer\samples\photos"


def find(name):
    return os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])


small = engine.load(find(sys.argv[1]))
twin = engine.load(find(sys.argv[2])) if sys.argv[2] != "-" else None
win = [float(v) for v in sys.argv[3:7]] if len(sys.argv) >= 7 else [0, 0, 1, 1]
kinds = sys.argv[7].split(",") if len(sys.argv) > 7 else ["fast", "best"]
h, w = small.shape[:2]
tiles = [("plain", cv2.resize(small, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC))]
for k in kinds:
    t = time.perf_counter()
    big = enhance.upscale4(small, k)
    print(f"{k}: {w}x{h} -> {big.shape[1]}x{big.shape[0]} in {time.perf_counter() - t:.1f} s")
    tiles.append((k, big))
    cv2.imwrite(os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo2", f"enh_{sys.argv[1]}_{k}.png"), cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
if twin is not None:
    tiles.append(("twin", twin))
TH = 620
row = []
for name, im in tiles:
    H, W = im.shape[:2]
    c = im[int(win[1] * H):int(win[3] * H), int(win[0] * W):int(win[2] * W)]
    c = cv2.resize(c, (int(TH * c.shape[1] / c.shape[0]), TH), interpolation=cv2.INTER_CUBIC)
    row += [c, np.full((TH, 6, 3), 200, np.uint8)]
out = os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo2", f"enh_{sys.argv[1]}.png")
cv2.imwrite(out, cv2.cvtColor(np.hstack(row[:-1]), cv2.COLOR_RGB2BGR))
print(out)
