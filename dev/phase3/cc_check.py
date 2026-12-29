"""cc_check.py : the machine-code region numbering and small-patch clean-up must equal the scikit-image version."""
import sys, time, glob
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from skimage.measure import label as cc_label
from vtrace import engine, shapes, fastfit
fastfit.warm_up()
rng = np.random.default_rng(1)
bad = 0
for k in range(300):
    h, w = int(rng.integers(1, 60)), int(rng.integers(1, 60))
    lab = rng.integers(0, int(rng.integers(1, 5)), (h, w)).astype(np.int32)
    if k % 3 == 0:
        lab = np.repeat(np.repeat(lab, 3, 0), 3, 1)
    a = cc_label(lab + 1, connectivity=1)
    b, area = fastfit.regions4(np.ascontiguousarray(lab))
    if not np.array_equal(a, b) or not np.array_equal(np.bincount(a.ravel()), area):
        bad += 1
print("region numbering, 300 random maps: differing", bad)
files = sorted(glob.glob(r"C:\Aariff\Vector_Tracer\exam\inputs\*_[AC].*"))[::3] + [r"C:\Aariff\Vector_Tracer\samples\gold_logo.png", r"C:\Aariff\Vector_Tracer\samples\gemini_illustration.png"]
bad2 = 0; ta = tb = 0.0
for f in files:
    rgb = engine.load(f)
    h, w = rgb.shape[:2]
    big = max(h, w)
    S = 4 if big <= 700 else 3 if big <= 1000 else 2 if big <= 1800 else 1
    noise = shapes.noise_level(rgb)
    src = shapes.cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0) if noise > 0.35 else rgb
    pal = shapes.find_palette(src, 24, noise)
    labels, other, fown = shapes.label_fine(src, pal, S, noise)
    min_area = (1.0 + 6.0 * min(noise, 2.5)) * S * S
    fastfit.HAVE = False
    t = time.perf_counter(); A = shapes.clean_labels(labels, other, fown, min_area); ta += time.perf_counter() - t
    fastfit.HAVE = True
    t = time.perf_counter(); B = shapes.clean_labels(labels, other, fown, min_area); tb += time.perf_counter() - t
    if not all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(A, B)):
        bad2 += 1
        print("  differs:", f)
print(f"clean-up on {len(files)} real label maps: differing {bad2}; time scikit-image {ta:.2f} s, machine code {tb:.2f} s")
