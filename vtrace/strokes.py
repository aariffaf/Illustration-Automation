"""Lines as real strokes (centre-line tracing).

A normal tracer turns every drawn line into a filled shape with two edges.
A human illustrator draws a line as ONE path with a stroke width. This file does
the same: thin parts of the ink become single centre-line paths (editable strokes),
thick parts stay filled shapes.
"""
from __future__ import annotations

import cv2
import numpy as np

_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def split_thin_thick(mask: np.ndarray, r_thick: float, min_len: float):
    """(thin, thick, dist): thin = line work (narrower than 2*r_thick), thick = solid areas."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    core = dist > r_thick
    thick = np.zeros_like(mask)
    if core.any():
        k = int(np.ceil(r_thick)) + 2
        thick = (cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0) & mask
    thin = mask & ~thick
    # slivers left at the corners of solid shapes are not lines: give them back to the fill
    n, comp, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    keep = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= min_len
    keep[0] = False
    thin = keep[comp]
    return thin, mask & ~thin, dist


def _graph(sk: np.ndarray):
    ys, xs = np.nonzero(sk)
    H, W = sk.shape
    idx = -np.ones((H + 2, W + 2), np.int32)
    idx[ys + 1, xs + 1] = np.arange(len(ys), dtype=np.int32)
    nb = np.stack([idx[ys + 1 + dy, xs + 1 + dx] for dy, dx in _OFFS], 1)
    # a diagonal link is dropped when a straight neighbour already connects the two pixels
    up, left, right, down = nb[:, 1] >= 0, nb[:, 3] >= 0, nb[:, 4] >= 0, nb[:, 6] >= 0
    nb[up | left, 0] = -1
    nb[up | right, 2] = -1
    nb[down | left, 5] = -1
    nb[down | right, 7] = -1
    return ys, xs, nb


def skeleton_paths(sk: np.ndarray, min_spur: float) -> list[np.ndarray]:
    """Walk the 1-pixel skeleton and return polylines (arrays of [x, y])."""
    ys, xs, nb = _graph(sk)
    n = len(ys)
    if n == 0:
        return [], [], (ys, xs)
    nbrs = [[j for j in row if j >= 0] for row in nb.tolist()]
    deg = np.array([len(r) for r in nbrs])
    used = np.zeros(n, bool)
    out: list[list[int]] = []
    for s in np.nonzero(deg != 2)[0].tolist():
        for n0 in nbrs[s]:
            if deg[n0] == 2 and used[n0]:
                continue
            path, prev, cur = [s], s, n0
            while True:
                path.append(cur)
                if deg[cur] != 2:
                    break
                used[cur] = True
                a, b = nbrs[cur]
                prev, cur = cur, (b if a == prev else a)
            if len(path) == 2 and cur < s:              # two nodes side by side: keep one copy
                continue
            spur = deg[path[0]] == 1 or deg[path[-1]] == 1
            if spur and len(path) < min_spur and (deg[path[0]] > 2 or deg[path[-1]] > 2):
                continue                                # short hair growing out of a junction
            out.append(path)
    for s in np.nonzero((deg == 2) & ~used)[0].tolist():   # closed loops
        if used[s]:
            continue
        path, prev, cur = [s], s, nbrs[s][0]
        used[s] = True
        while cur != s and not used[cur]:
            used[cur] = True
            path.append(cur)
            a, b = nbrs[cur]
            prev, cur = cur, (b if a == prev else a)
        path.append(s)
        out.append(path)
    pts = np.stack([xs, ys], 1).astype(np.float32) + 0.5
    return [pts[p] for p in out], [np.array(p) for p in out], (ys, xs)


def _smooth(p: np.ndarray, closed: bool) -> np.ndarray:
    """Remove the pixel staircase (moving average), keep the end points."""
    if len(p) < 5:
        return p
    k = np.ones(5, np.float32) / 5
    if closed:
        q = np.vstack([p[-2:], p, p[:2]])
        return np.stack([np.convolve(q[:, 0], k, "valid"), np.convolve(q[:, 1], k, "valid")], 1)
    q = np.vstack([p[:1], p[:1], p, p[-1:], p[-1:]])
    s = np.stack([np.convolve(q[:, 0], k, "valid"), np.convolve(q[:, 1], k, "valid")], 1)
    s[0], s[-1] = p[0], p[-1]
    return s


def _bezier(p: np.ndarray, closed: bool, corner_deg: float) -> str:
    """Smooth curve through the points (Catmull-Rom as cubic Beziers); sharp turns stay sharp."""
    n = len(p)
    f = lambda v: ("%.1f" % v).rstrip("0").rstrip(".")
    if n == 2:
        return f"M{f(p[0, 0])},{f(p[0, 1])}L{f(p[1, 0])},{f(p[1, 1])}"
    prv = np.roll(p, 1, 0) if closed else np.vstack([p[:1], p[:-1]])
    nxt = np.roll(p, -1, 0) if closed else np.vstack([p[1:], p[-1:]])
    a, b = p - prv, nxt - p
    cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6)
    tang = (nxt - prv) / 6.0
    tang[cosang < np.cos(np.radians(corner_deg))] = 0      # corner: no smoothing across it
    if not closed:
        tang[0] = tang[-1] = 0
    d = [f"M{f(p[0, 0])},{f(p[0, 1])}"]
    last = n if closed else n - 1
    tlen = np.linalg.norm(tang, axis=1) + 1e-6
    for i in range(last):
        j = (i + 1) % n
        lim = float(np.linalg.norm(p[j] - p[i])) / 3     # handles never longer than 1/3 of the segment
        c1 = p[i] + tang[i] * min(1.0, lim / tlen[i])
        c2 = p[j] - tang[j] * min(1.0, lim / tlen[j])
        d.append(f"C{f(c1[0])},{f(c1[1])} {f(c2[0])},{f(c2[1])} {f(p[j, 0])},{f(p[j, 1])}")
    return "".join(d) + ("Z" if closed else "")


def stroke_paths(thin: np.ndarray, dist: np.ndarray, tol: float = 1.2, corner_deg: float = 55) -> tuple[str, int]:
    """SVG <path> elements (strokes) for the thin line work. Returns (svg text, path count)."""
    from skimage.morphology import skeletonize
    sk = skeletonize(thin)
    polys, ids, (ys, xs) = skeleton_paths(sk, min_spur=float(np.median(dist[sk]) * 5 + 4) if sk.any() else 8)
    out = []
    for p, pid in zip(polys, ids):
        if len(p) < 2:
            continue
        closed = bool(pid[0] == pid[-1]) and len(p) > 8
        width = float(np.median(dist[ys[pid], xs[pid]])) * 2 - 0.5
        if len(p) < max(4.0, width * 1.2):                  # a dot, not a line
            continue
        q = _smooth(p[:-1] if closed else p, closed)
        s = cv2.approxPolyDP(q.reshape(-1, 1, 2).astype(np.float32), tol, closed).reshape(-1, 2)
        if len(s) < 2:
            continue
        out.append(f'<path d="{_bezier(s, closed and len(s) > 2, corner_deg)}" stroke-width="{max(1.5, width):.1f}"/>')
    return "\n".join(out), len(out)
