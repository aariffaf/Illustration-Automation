"""proto_ink.py <photo> [key=value ...] : try-out of the new ink redraw (raster only), next to today's.
keys: enh=0/1 (AI enlarge first), size=line model size, lw=line width (share of the width, in 1/1000),
      dark=black threshold, win=x0,y0,x1,y1 (0..1) close-up window"""
import os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from skimage.morphology import skeletonize
from vtrace import engine, neural, photo, enhance
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo2"
name = sys.argv[1]
kv = dict(a.split("=") for a in sys.argv[2:])
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
rgb = engine.load(f)
h, w = rgb.shape[:2]
T = {}
t0 = time.perf_counter()
src = rgb
if int(kv.get("enh", 0)):
    src = enhance.enhance(rgb, 1600, kv.get("kind", "fast"))
    T["enhance"] = time.perf_counter() - t0
sh, sw = src.shape[:2]
W, H = photo.work_size(sw, sh, 1800)
size = int(kv.get("size", np.clip(max(sh, sw), 768, 1280)))
t = time.perf_counter()
soft = neural.lineart(src, size, "fine")
T["lines"] = time.perf_counter() - t
t = time.perf_counter()
soft_up = cv2.resize(soft, (W, H), interpolation=cv2.INTER_CUBIC)
lines = float(kv.get("lines", 0.5))
tt = 0.22 + 0.5 * lines
strong, weak = soft_up < tt, soft_up < min(0.93, tt + 0.22)
_, comp = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
has = np.zeros(int(comp.max()) + 1, bool)
has[np.unique(comp[strong])] = True
has[0] = False
m = has[comp]
m = photo._components(m, min_diag=W * (0.022 - 0.018 * lines))
sk = skeletonize(m)
lw = float(kv.get("lw", 1.6)) / 1000 * W                 # line width in work pixels
r = max(1, int(round(lw / 2)))
el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
line_px = cv2.dilate(sk.astype(np.uint8), el(r)) > 0
# solid blacks at the working size, from the picture itself (not from a small blurred copy)
big = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA if W < sw else cv2.INTER_CUBIC)
ab = cv2.bilateralFilter(cv2.bilateralFilter(big, 9, 30, 6), 9, 30, 6)
mx = ab.max(-1).astype(np.float32)
g = 0.75 * mx + 0.25 * cv2.cvtColor(ab, cv2.COLOR_RGB2GRAY).astype(np.float32) + 0.5 * (mx - ab.min(-1).astype(np.float32))
lo, hi = min(float(np.percentile(g, 1)), 30.0), float(np.percentile(g, 99))
tone = np.clip((g - lo) / max(hi - lo, 1.0), 0, 1)
dark_t = float(kv.get("dark", 0.24))
dark = tone < dark_t
dark = photo._components(dark, min_area=W * H * 1.5e-4)
dark = photo._fill_small_holes(dark, W * H * 4e-5)
dark = photo._drop_dark_background(dark)
inner = cv2.erode(dark.astype(np.uint8), el(int(round(lw * 1.5)) + 1)) > 0
carve = cv2.dilate((sk & inner).astype(np.uint8), el(max(1, r - 0))) > 0
carve = photo._components(carve, min_diag=W * 0.012)
ink = (line_px & ~dark) | (dark & ~carve)
ink = cv2.medianBlur(ink.astype(np.uint8) * 255, 3) > 0
T["draw"] = time.perf_counter() - t
old, info = photo.photo_to_ink(rgb, key=None)
print(name, f"{w}x{h}", "source used", f"{sw}x{sh}", "line model size", size, {k: round(v, 2) for k, v in T.items()})
win = [float(v) for v in kv["win"].split(",")] if "win" in kv else [0, 0, 1, 1]


def crop(im, th=760):
    Hh, Ww = im.shape[:2]
    c = im[int(win[1] * Hh):int(win[3] * Hh), int(win[0] * Ww):int(win[2] * Ww)]
    if c.ndim == 2:
        c = np.repeat(np.where(c, 0, 255).astype(np.uint8)[..., None], 3, 2)
    return cv2.resize(c, (int(th * c.shape[1] / c.shape[0]), th), interpolation=cv2.INTER_AREA)


tiles = [crop(src), crop(old), crop(ink)]
tw = min(t_.shape[1] for t_ in tiles)
row = []
for t_ in tiles:
    row += [t_[:, :tw], np.full((t_.shape[0], 6, 3), 200, np.uint8)]
out = os.path.join(OUT, f"proto_{name}{kv.get('tag', '')}.png")
cv2.imwrite(out, cv2.cvtColor(np.hstack(row[:-1]), cv2.COLOR_RGB2BGR))
print(out)
