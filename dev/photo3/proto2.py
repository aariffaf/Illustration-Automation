"""proto2.py <photo> [k=16 up=3 sig=0.4 speck=8 blur=1 noise=0.3 tag=] : TRY-OUT only (nothing in the app changes).
Photo -> "follow the colours" trace, built like Illustrator's Image Trace from parts we already own:
  1. enlarge 3x (so a 2-pixel line gets a middle)        2. light smart blur
  3. palette of k colours (k-means)                      4. every fine pixel to its palette colour
  5. borders rounded a little, specks removed            6. our Clean engine's back half on that map:
     one shared border between two areas, edge points moved to the true edge, corners, fitted curves."""
import os, re, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cv2
from vtrace import engine, photo, shapes
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
name = sys.argv[1]
kv = dict(a.split("=") for a in sys.argv[2:])
K = int(kv.get("k", 16)); UP = int(kv.get("up", 3)); SIG = float(kv.get("sig", 0.4)); SPECK = float(kv.get("speck", 8))
BLUR = int(kv.get("blur", 1)); NOISE = float(kv.get("noise", 0.3)); tag = kv.get("tag", "")
cand = [p for p in os.listdir(D) if os.path.splitext(p)[0] == name]
f = os.path.join(D, cand[0]) if cand else name
rgb = engine.load(f)
name = os.path.splitext(os.path.basename(f))[0]
h, w = rgb.shape[:2]
T = {}
t0 = time.perf_counter()
up = cv2.resize(rgb, (w * UP, h * UP), interpolation=cv2.INTER_CUBIC)
sm = up
for _ in range(BLUR):
    sm = cv2.bilateralFilter(sm, 0, 22, 2.0 * UP)
T["enlarge+blur"] = time.perf_counter() - t0; t0 = time.perf_counter()
lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
samp = cv2.resize(lab, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA).reshape(-1, 3)
cv2.setRNGSeed(7)
_, _, cen = cv2.kmeans(samp, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
T["palette"] = time.perf_counter() - t0; t0 = time.perf_counter()
H, W = lab.shape[:2]
labels = np.empty((H, W), np.int32)
for y in range(0, H, 128):
    blk = lab[y:y + 128]
    labels[y:y + 128] = ((blk[:, :, None, :] - cen[None, None]) ** 2).sum(-1).argmin(-1)
labels = photo.smooth_labels(labels, K, SIG * UP)
labels = engine.remove_specks(labels, K, int(SPECK * UP * UP))
T["areas"] = time.perf_counter() - t0; t0 = time.perf_counter()
pal_rgb = cv2.cvtColor(cen.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3).astype(np.float32)
flat = pal_rgb[labels].astype(np.uint8)
cv2.imwrite(os.path.join(OUT, f"proto2_{name}{tag}_flat.png"), cv2.cvtColor(cv2.resize(flat, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
t0 = time.perf_counter()
shapes.noise_level = lambda x: NOISE
shapes.find_palette = lambda src, mc, noise: pal_rgb
shapes.label_fine = lambda src, pal, S, noise: (np.ascontiguousarray(labels.astype(np.int32)), np.full(labels.shape, -1, np.int16),
                                                np.ones(labels.shape, np.float32))
svg, hexes, st = shapes.trace_clean(up, max_colors=K)
svg = re.sub(r'<svg [^>]*>', f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {W} {H}">', svg, 1)
T["curves"] = time.perf_counter() - t0
open(os.path.join(OUT, f"proto2_{name}{tag}.svg"), "w", encoding="utf-8").write(svg)
s2 = engine.svg_stats(svg)
print(f"{name} {w}x{h}: total {sum(T.values()):.2f} s  " + "  ".join(f"{k} {v:.2f}" for k, v in T.items()))
print(f"  colours {len(hexes)}  paths {s2['paths']}  points {s2['points']}  {s2['kb']} KB  | {st}")
