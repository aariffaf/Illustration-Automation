"""hatch.py : STEP 3 - fine painted streaks as TAPERED brush strokes (thin in the middle, pointed at both ends).

pen_lines.py draws the clear lines (veins, outlines of stamens). The faint streaks a painter puts inside a petal
(contrast only 2-6 L units, 1-3 px wide) fall under its limits, and the soft shading (soft.py) smooths them away.
Here they come back the way an illustrator draws them:
  original -> dark ridge filter (Hessian 'sato', wider scales) -> keep only streaks the current picture is missing
           -> skeleton -> polylines -> smoothed
           -> each streak becomes a FILLED outline whose width swells in the middle and goes to a point at the ends
              (a real brush/pen mark, not a constant-width tube), colour = the streak's ink, slightly see-through
           -> grouped by colour: each group ONE editable compound path
Only long, thin streaks qualify (paper grain / noise are short blobs)."""
import os, sys
import numpy as np, cv2
from skimage.filters import sato
from skimage.morphology import skeletonize
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace.strokes import skeleton_paths, _smooth, _bezier
sys.path.insert(0, os.path.dirname(__file__))
from measure import lab
from regrad import hexc


def _taper(p, wd, ends=0.12):
    """polyline (x, y) -> closed outline of a stroke whose half-width follows a brush profile."""
    n = len(p)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = seg / max(seg[-1], 1e-6)
    prof = np.abs(np.sin(np.pi * np.clip(t, 0, 1))) ** 0.7                     # 0 at both ends, 1 in the middle
    hw = 0.5 * wd * np.maximum(prof, ends)
    tan = np.gradient(p, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nor = np.c_[-tan[:, 1], tan[:, 0]]
    left, right = p + nor * hw[:, None], p - nor * hw[:, None]
    return np.vstack([left, right[::-1]])


def _ink(rgb, ys, xs):
    """darkest pixel in the 3x3 around each line pixel: the streak's own ink, not ink blended with the petal."""
    h, w = rgb.shape[:2]
    Y = rgb.astype(np.float64) @ [0.3, 0.59, 0.11]
    best = np.full(len(ys), np.inf); by, bx = ys.copy(), xs.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
            b = Y[yy, xx] < best
            best = np.where(b, Y[yy, xx], best); by = np.where(b, yy, by); bx = np.where(b, xx, bx)
    return rgb[by, bx].astype(np.float64)


def _oriented(L, width=5, llen=13, n=12):
    C = cv2.morphologyEx(L.astype(np.float32), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
    c = llen // 2; R = []
    for a in np.arange(n) * np.pi / n:
        k = np.zeros((llen, llen), np.float32)
        for t in np.linspace(-c, c, 4 * llen):
            k[int(round(c + t * np.sin(a))), int(round(c + t * np.cos(a)))] = 1
        R.append(cv2.filter2D(C, -1, k / k.sum()))
    R = np.stack(R)
    return R.max(0) - R.mean(0)


def hatch(rgb, base, strength=2.5, miss=1.8, min_len=14, width=7, exclude=None, up=2, alpha=0.8, max_frac=0.06,
          sig=(1.0, 1.5, 2.2), rk=0.35, wk=1.8, wmin=0.7, wmax=2.6, thin=3.5,
          mode="oriented", dt=1.5, dmiss=0.7, llen=13, thick=1.6, ink=0.5):
    """rgb: original, base: render of the current SVG (soft shading + pen lines) at the same size.
    -> (svg fragment, info)"""
    h, w = rgb.shape[:2]
    o7 = cv2.GaussianBlur(rgb, (0, 0), 0.7)
    Lo = lab(cv2.GaussianBlur(rgb, (0, 0), 0.6))[..., 0]
    Lb = lab(base)[..., 0]
    if mode == "oriented":
        # line filter that only answers to LONG thin marks: average the line contrast along 12 directions; a streak
        # gives a strong answer in one direction, paper grain the same weak answer in all of them
        Do, Db = _oriented(Lo, 5, llen), _oriented(Lb, 5, llen)
        m = (Do > dt) & (Do - Db > dt * dmiss)
    else:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        contrast = cv2.morphologyEx(Lo, cv2.MORPH_BLACKHAT, ker)
        missing = contrast - cv2.morphologyEx(Lb, cv2.MORPH_BLACKHAT, ker)
        r = sato(Lo, sigmas=tuple(sig), black_ridges=True)
        m = (r > rk * strength) & (contrast > strength) & (missing > miss)
    if exclude is not None:
        m &= ~exclude
    if mode == "oriented":
        # the line filter already rejects grain: judge every skeleton PATH by its length and thickness instead of
        # whole connected blobs (a streak touching the stamens would otherwise be thrown away with them)
        if m.mean() > 0.3:                      # most of the picture: texture, not streaks
            return "", {"streaks": 0, "skipped": True}
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        polys, ids, (ys, xs) = skeleton_paths(skeletonize(m), min_spur=4)
        sel = [(p, ix) for p, ix in zip(polys, ids) if len(p) >= min_len and np.median(dist[ys[ix], xs[ix]]) <= thick]
        polys = [p for p, _ in sel]; ids = [ix for _, ix in sel]
    else:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0
        n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        span = np.hypot(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
        keep = (span >= min_len) & (st[:, cv2.CC_STAT_AREA] <= thin * span); keep[0] = False
        m = keep[cc]
        if not m.any() or m.mean() > max_frac:
            return "", {"streaks": 0, "skipped": bool(m.any())}
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        polys, ids, (ys, xs) = skeleton_paths(skeletonize(m), min_spur=5)
    marks = []
    for p, ix in zip(polys, ids):
        if len(p) < min_len:
            continue
        py, px = ys[ix], xs[ix]
        col = (1 - ink) * np.median(o7[py, px].astype(np.float64), 0) + ink * np.median(_ink(rgb, py, px), 0)
        wd = float(np.clip(np.median(dist[py, px]) * wk, wmin, wmax))
        q = _smooth(p, False); q = np.vstack([q[:-1:3], q[-1:]]) if len(q) > 6 else q   # every 3rd point: curves stay smooth, file smaller
        marks.append((col, _taper(q, wd)))
    if not marks:
        return "", {"streaks": 0}
    cols = np.array([c for c, _ in marks], np.float32)
    labc = cv2.cvtColor(cols[None] / 255, cv2.COLOR_RGB2LAB)[0]
    k = int(min(8, max(1, len(marks) // 8)))
    _, lb, _ = cv2.kmeans(labc, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for c in range(k):
        sel = [mk for mk, l in zip(marks, lb.ravel()) if l == c]
        if not sel:
            continue
        colr = np.median(np.array([s[0] for s in sel]), 0)
        d = "".join(_bezier(s[1] * up, True, 70.0) for s in sel)
        out.append(f'<path d="{d}" fill="{hexc(colr)}" fill-opacity="{alpha}" data-layer="brush-streaks"/>')
    return '<g id="brush-streaks">\n' + "\n".join(out) + "\n</g>", {"streaks": len(marks), "paths": len(out)}
