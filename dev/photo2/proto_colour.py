"""proto_colour.py <photo> [T=16] [k=24] [win=...] : try-out of "lines + flat colours" (raster), next to today's
colour illustration. Regions are cut by the drawn lines; neighbours with nearly the same colour are merged, so a
soft gradient becomes one flat colour instead of wobbly bands."""
import os, sys, time, heapq
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from vtrace import engine, photo, redraw, fastfit
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo2"
name = sys.argv[1]
kv = dict(a.split("=") for a in sys.argv[2:])
T_MERGE, K = float(kv.get("T", 16)), int(kv.get("k", 24))
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
rgb = engine.load(f)
h, w = rgb.shape[:2]
t0 = time.perf_counter()
parts = redraw.ink_parts(rgb, shadows=0.0, key="c", long_side=1500)
W, H = parts["W"], parts["H"]
t1 = time.perf_counter()
src, _ = redraw.prepare(rgb, "c")
ab = photo.abstract(src)
ab_up = cv2.resize(ab, (W, H), interpolation=cv2.INTER_CUBIC)
lab = engine.to_lab(ab_up)
pal = engine.pick_palette(engine.to_lab(ab), K, 4.0)
lab0 = engine.assign(ab_up, pal)
lab0 = engine.remove_specks(lab0, len(pal), int(W * H * 6e-5))
line = np.zeros((H, W), np.uint8)
for q, closed in parts["out"]:
    cv2.polylines(line, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], closed, 1, 2)
line = line > 0
lab1 = lab0.astype(np.int32).copy()
lab1[line] = 255
reg, area = fastfit.regions4(lab1)
n = int(reg.max()) + 1
is_line = np.zeros(n, bool)
is_line[np.unique(reg[line])] = True
t2 = time.perf_counter()
sums = np.stack([np.bincount(reg.ravel(), weights=lab[..., c].ravel(), minlength=n) for c in range(3)], 1)
cnt = np.bincount(reg.ravel(), minlength=n).astype(np.float64)


def pairs(a, b):
    m = (a != b) & ~is_line[a] & ~is_line[b]
    lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
    return lo.astype(np.int64) * n + hi


code = np.concatenate([pairs(reg[:, :-1], reg[:, 1:]), pairs(reg[:-1], reg[1:])])
code = np.unique(code)
nb = [set() for _ in range(n)]
for c in code.tolist():
    a, b = divmod(c, n)
    nb[a].add(b); nb[b].add(a)
parent = list(range(n))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


ver = [0] * n
heap = []


def dist(a, b):
    d = sums[a] / cnt[a] - sums[b] / cnt[b]
    return float(np.sqrt((d * d).sum()))


for c in code.tolist():
    a, b = divmod(c, n)
    heapq.heappush(heap, (dist(a, b), a, b, 0, 0))
merges = 0
while heap:
    d, a, b, va, vb = heapq.heappop(heap)
    if d > T_MERGE:
        break
    if parent[a] != a or parent[b] != b or ver[a] != va or ver[b] != vb:
        continue
    if cnt[a] < cnt[b]:
        a, b = b, a
    parent[b] = a
    sums[a] += sums[b]; cnt[a] += cnt[b]
    ver[a] += 1
    nb[a] |= nb[b]
    nb[a].discard(a); nb[a].discard(b)
    for c in nb[b]:
        nb[c].discard(b)
        if c != a:
            nb[c].add(a)
    for c in nb[a]:
        if parent[c] == c:
            heapq.heappush(heap, (dist(a, c), a, c, ver[a], ver[c]))
    merges += 1
root = np.array([find(i) for i in range(n)])
t3 = time.perf_counter()
left = int((np.bincount(root[~is_line]) > 0).sum())
col = np.zeros((n, 3), np.float32)
col[:] = (sums / np.maximum(cnt, 1)[:, None])[root]
flat_lab = col[reg]
flat = cv2.cvtColor(np.clip(flat_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
flat = engine.pal = flat
lblmap = root[reg]
lblmap = engine.fill_nearest(lblmap, line)                # the pixels under the lines take the nearest region
flat = cv2.cvtColor(np.clip(col[0:0], 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB) if False else flat
mean_rgb = cv2.cvtColor(np.clip(sums / np.maximum(cnt, 1)[:, None], 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
flat = mean_rgb[lblmap]
with_lines = flat.copy()
dark = (np.array(mean_rgb[np.argmin(mean_rgb.astype(int).sum(1))]).astype(np.float32) * 0.45).astype(np.uint8)
thick = cv2.dilate(line.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
with_lines[thick] = (25, 22, 22)
print(f"{name}: regions {n} -> {left} after {merges} merges; lines {t1 - t0:.1f} s, regions {t2 - t1:.2f} s, merge {t3 - t2:.2f} s")
old_lab, old_pal, _ = photo.photo_to_poster(rgb, key="c0")
old = old_pal[old_lab]
win = [float(v) for v in kv["win"].split(",")] if "win" in kv else [0, 0, 1, 1]
TH = int(kv.get("th", 700))


def crop(im):
    Hh, Ww = im.shape[:2]
    c = im[int(win[1] * Hh):int(win[3] * Hh), int(win[0] * Ww):int(win[2] * Ww)]
    return cv2.resize(c, (int(TH * c.shape[1] / c.shape[0]), TH), interpolation=cv2.INTER_AREA)


tiles = [crop(src), crop(old), crop(flat), crop(with_lines)]
tw = min(t_.shape[1] for t_ in tiles)
row = []
for t_ in tiles:
    row += [t_[:, :tw], np.full((TH, 6, 3), 200, np.uint8)]
out = os.path.join(OUT, f"colour_{name}{kv.get('tag', '')}.png")
cv2.imwrite(out, cv2.cvtColor(np.hstack(row[:-1]), cv2.COLOR_RGB2BGR))
print(out)
