"""proto_faithful.py <photo> [k=16 up=2 sig=1.2 speck=15 blur=2 tag=] : TRY-OUT only (nothing in the app changes).
"Follow the colours" trace of a photo the way Illustrator's Image Trace is built, from free parts we already have:
  smart blur -> palette (k-means) -> every pixel to its palette colour -> ragged borders rounded, specks removed
  -> flat picture with clean soft edges -> our Clean engine (shared borders, sub-pixel edges, fitted curves)."""
import os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cv2
from vtrace import engine, photo, shapes
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
name = sys.argv[1]
kv = dict(a.split("=") for a in sys.argv[2:])
K = int(kv.get("k", 16)); UP = int(kv.get("up", 2)); SIG = float(kv.get("sig", 1.2)); SPECK = float(kv.get("speck", 15))
BLUR = int(kv.get("blur", 2)); tag = kv.get("tag", "")
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
rgb = engine.load(f)
h, w = rgb.shape[:2]
T = {}
t0 = time.perf_counter()
up = cv2.resize(rgb, (w * UP, h * UP), interpolation=cv2.INTER_CUBIC) if UP > 1 else rgb.copy()
sm = up
for _ in range(BLUR):                                         # "smart blur": flat areas calm down, edges stay
    sm = cv2.bilateralFilter(sm, 0, 22, 2.0 * UP)
T["blur"] = time.perf_counter() - t0; t0 = time.perf_counter()
lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
samp = cv2.resize(lab, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA).reshape(-1, 3)
cv2.setRNGSeed(7)
_, _, cen = cv2.kmeans(samp, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
T["palette"] = time.perf_counter() - t0; t0 = time.perf_counter()
H, W = lab.shape[:2]
labels = np.empty((H, W), np.int32)
for y in range(0, H, 256):                                    # every pixel to its nearest palette colour
    blk = lab[y:y + 256]
    labels[y:y + 256] = ((blk[:, :, None, :] - cen[None, None]) ** 2).sum(-1).argmin(-1)
labels = photo.smooth_labels(labels, K, SIG * UP)             # ragged borders rounded
labels = engine.remove_specks(labels, K, int(SPECK * UP * UP))  # specks under SPECK picture pixels go
T["labels"] = time.perf_counter() - t0; t0 = time.perf_counter()
pal_rgb = cv2.cvtColor(cen.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3)
flat = pal_rgb[labels].astype(np.uint8)
flat1 = cv2.resize(flat, (w, h), interpolation=cv2.INTER_AREA) if UP > 1 else flat
cv2.imwrite(os.path.join(OUT, f"proto_{name}{tag}_flat.png"), cv2.cvtColor(flat1, cv2.COLOR_RGB2BGR))
T["flat"] = time.perf_counter() - t0; t0 = time.perf_counter()
svg, hexes, st = shapes.trace_clean(flat1, max_colors=K + 4)
T["clean engine"] = time.perf_counter() - t0
open(os.path.join(OUT, f"proto_{name}{tag}.svg"), "w", encoding="utf-8").write(svg)
s2 = engine.svg_stats(svg)
print(f"{name} {w}x{h}: total {sum(T.values()):.2f} s  " + "  ".join(f"{k} {v:.2f}" for k, v in T.items()))
print(f"  colours {len(hexes)}  paths {s2['paths']}  points {s2['points']}  {s2['kb']} KB  | {st}")
