"""pen_lines.py : STEP 2 - thin lines drawn as real pen strokes on top of the gradient shapes.

Veins, petal stripes, feather lines are 1-3 px wide: as filled pieces they vanish or turn into blobs. Here they
become centre-line STROKES (one path, a stroke width, a colour taken from the original) like an illustrator draws:
  original -> line filter (Hessian 'sato', dark lines and light lines separately)
           -> keep only lines the gradient base does NOT already show (compare with the base render)
           -> 1-px skeleton -> polylines (vtrace/strokes.py, the app's own centre-line walker, used read-only)
           -> smooth curves; width from the line's own thickness; colour = the line's real colour in the original
           -> grouped by colour+width: each group ONE editable stroke path (Illustrator: compound path)
"""
import os, sys
import numpy as np, cv2
from skimage.filters import sato
from skimage.morphology import skeletonize
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace.strokes import skeleton_paths, _smooth, _bezier
sys.path.insert(0, os.path.dirname(__file__))
from measure import lab
from detail import dog
from regrad import hexc

# level -> line settings.  strength: how clear a line must be (L units of line contrast);
# min_len: shortest line kept (px); miss: how much of the line's contrast the base must be missing
LEVELS = {
    "balanced": dict(strength=7.0, min_len=10, miss=4.0, width=5),
    "detailed": dict(strength=5.0, min_len=12, miss=3.0, width=5),
}


def _extreme_colour(rgb, L, ys, xs, dark):
    """colour of the darkest (or lightest) pixel in the 3x3 around each line pixel: the line's own ink,
    not the blend of ink and paper at its edge."""
    h, w = L.shape
    best = np.full(len(ys), np.inf if dark else -np.inf); by, bx = ys.copy(), xs.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
            v = L[yy, xx]
            better = v < best if dark else v > best
            best = np.where(better, v, best); by = np.where(better, yy, by); bx = np.where(better, xx, bx)
    return rgb[by, bx].astype(np.float64)


def lines(rgb, base, level="detailed", up=2, exclude=None):
    """rgb: original, base: render of the gradient SVG at the same size. -> (svg fragment, info)"""
    S = LEVELS[level]
    h, w = rgb.shape[:2]
    o7 = cv2.GaussianBlur(rgb, (0, 0), 0.6)
    Lo = lab(rgb)[..., 0]
    Lb = lab(base)[..., 0]
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (S["width"], S["width"]))
    # black-hat / top-hat: how much darker (lighter) a pixel is than BOTH sides within `width` px.
    # A plain colour step (an object's outline) gives ~0 here, a thin line gives its full contrast.
    hat = lambda L, dark: cv2.morphologyEx(L, cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT, ker)
    groups = []
    for dark in (True, False):
        r = sato(Lo, sigmas=(0.8, 1.2, 1.8), black_ridges=dark)
        contrast = hat(Lo, dark)
        missing = contrast - hat(Lb, dark)                   # the part of it the base does not show
        m = (r > 0.35 * S["strength"]) & (contrast > S["strength"]) & (missing > S["miss"])
        if exclude is not None:     # sharp details (letters, logos) are drawn by sharp.py: no pen lines there
            m &= ~exclude
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0
        n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = np.hypot(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= S["min_len"]; keep[0] = False
        m = keep[cc]
        if not m.any():
            continue
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        sk = skeletonize(m)
        polys, ids, (ys, xs) = skeleton_paths(sk, min_spur=6)
        for p, ix in zip(polys, ids):
            if len(p) < S["min_len"]:
                continue
            py, px = ys[ix], xs[ix]
            # colour: mostly the line's centre as the original shows it, a little toward its darkest (lightest) ink
            col = 0.65 * np.median(o7[py, px].astype(np.float64), 0) + 0.35 * np.median(_extreme_colour(o7, Lo, py, px, dark), 0)
            wd = float(np.clip(np.median(dist[py, px]) * 1.4, 0.6, 2.2))
            closed = len(p) > 8 and np.hypot(*(p[0] - p[-1])) < 1.5
            groups.append((dark, col, wd, _smooth(p, closed), closed))
    if not groups:
        return "", {"lines": 0, "paths": 0}
    # group by colour (k-means in Lab over the lines) and width (0.5 px steps) -> few editable objects
    cols = np.array([g[1] for g in groups], np.float32)
    labc = cv2.cvtColor(cols[None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
    k = int(min(10, max(1, len(groups) // 6)))
    _, lb, _ = cv2.kmeans(labc, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    lb = lb.ravel()
    buckets = {}
    for g, c in zip(groups, lb):
        key = (int(c), round(g[2] * 2) / 2)
        buckets.setdefault(key, []).append(g)
    out = []
    # light lines first, dark on top (as an engraver's lines sit over the colour)
    for key in sorted(buckets, key=lambda k_: -np.mean([g[1] @ [0.3, 0.59, 0.11] for g in buckets[k_]])):
        gs = buckets[key]
        colr = np.median(np.array([g[1] for g in gs]), 0)
        d = "".join(_bezier(g[3] * up, g[4], 50.0) for g in gs)
        out.append(f'<path d="{d}" fill="none" stroke="{hexc(colr)}" stroke-width="{key[1] * up:.1f}" '
                   f'stroke-linecap="round" stroke-linejoin="round" data-layer="pen-lines"/>')
    return "<g id=\"pen-lines\">\n" + "\n".join(out) + "\n</g>", {"lines": len(groups), "paths": len(out)}
