"""Clean-shape tracer: fit real shapes, do not follow the pixels.

    picture -> true palette -> sub-pixel label map -> planar map (every border stored ONCE)
            -> straight lines / true arcs / circles / few curves, sharp corners -> SVG

Why the result stays clean at deep zoom:
  * an edge pixel that is half one colour, half the other, tells where the edge runs INSIDE the pixel;
  * two colours that touch share one single border, so there are no gaps and no slivers;
  * every border is explained by the fewest lines / arcs / curves that still match the picture.

Method follows the published recipes of Inkvec, vectify, PolyFit and Potrace (ideas only, own code).
Free tools only: NumPy, OpenCV, scikit-image.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# --------------------------------------------------------------------------- 1. palette


def lab_of(rgb) -> np.ndarray:
    """(N,3) RGB -> true CIE Lab (L 0..100)."""
    a = np.ascontiguousarray(np.clip(np.rint(np.asarray(rgb, np.float32)), 0, 255).astype(np.uint8).reshape(1, -1, 3))
    x = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    x[:, 0] *= 100 / 255
    x[:, 1:] -= 128
    return x


def noise_level(rgb: np.ndarray) -> float:
    """~0 for clean artwork, 0.5-3 for JPEG / scans."""
    k = np.ones((3, 3), np.uint8)
    rng = (cv2.dilate(rgb, k).astype(np.int16) - cv2.erode(rgb, k)).max(-1)
    flat = rng <= 28
    if not flat.any():
        return 3.0
    d = np.abs(rgb.astype(np.int16) - cv2.medianBlur(rgb, 3)).max(-1)
    return float(d[flat].mean())


def _seg_residual(px: np.ndarray, pal: np.ndarray, only_with: int | None = None) -> np.ndarray:
    """Distance of every colour to the nearest palette colour or mix of two palette colours."""
    best = np.full(len(px), np.inf, np.float32)
    K = len(pal)
    for i in range(K):
        d = px - pal[i]
        best = np.minimum(best, np.sqrt((d * d).sum(1))) if only_with is None or i == only_with else best
        for j in range(i + 1, K):
            if only_with is not None and only_with not in (i, j):
                continue
            v = pal[j] - pal[i]
            t = np.clip((d @ v) / max(float(v @ v), 1e-6), 0, 1)
            r = d - t[:, None] * v
            best = np.minimum(best, np.sqrt((r * r).sum(1)))
    return best


def find_palette(rgb: np.ndarray, max_colors: int, noise: float) -> np.ndarray:
    """True colours of the artwork: colours of FLAT areas (soft edge pixels cannot become colours),
    plus the peak colour of thin features that have no flat pixel at all (thin lines, small text)."""
    h, w = rgb.shape[:2]
    k = np.ones((3, 3), np.uint8)
    rng = (cv2.dilate(rgb, k).astype(np.int16) - cv2.erode(rgb, k)).max(-1)
    flat = rng <= 6 + 4 * noise
    if flat.mean() < 0.05:
        flat = rng <= np.percentile(rng, 40)
    px = rgb[flat].astype(np.int64)
    keys = ((px[:, 0] >> 3) << 10) | ((px[:, 1] >> 3) << 5) | (px[:, 2] >> 3)
    cnt = np.bincount(keys, minlength=32768).astype(np.float64)
    sums = np.stack([np.bincount(keys, weights=px[:, c], minlength=32768) for c in range(3)], 1)
    idx = np.nonzero(cnt)[0]
    idx = idx[np.argsort(-cnt[idx])]
    merge = 7.0 + 1.5 * noise
    means = sums[idx] / cnt[idx, None]
    labs = lab_of(means)
    cl_sum: list[np.ndarray] = []
    cl_cnt: list[float] = []
    cl_lab: list[np.ndarray] = []
    for n, i in enumerate(idx):
        if cl_lab:
            d = np.linalg.norm(np.asarray(cl_lab) - labs[n], axis=1)
            j = int(d.argmin())
            if d[j] < merge:
                cl_sum[j] += sums[i]
                cl_cnt[j] += cnt[i]
                continue
        if len(cl_lab) >= 4 * max_colors:
            continue
        cl_sum.append(sums[i].copy())
        cl_cnt.append(cnt[i])
        cl_lab.append(labs[n])
    min_px = max(4.0, 0.00002 * h * w)
    order = [j for j in np.argsort(-np.asarray(cl_cnt)) if cl_cnt[j] >= min_px][:max_colors] or [int(np.argmax(cl_cnt))]
    pal = np.asarray([cl_sum[j] / cl_cnt[j] for j in order], np.float32)

    # thin features: colours that are neither a palette colour nor a mix of two
    rest = rgb[~flat].astype(np.float32)
    if len(rest) > 60000:
        rest = rest[np.random.default_rng(1).choice(len(rest), 60000, replace=False)]
    if len(rest):
        res = _seg_residual(rest, pal)
        tau = 26 + 6 * noise
        for _ in range(8):
            if len(pal) >= max_colors:
                break
            un = res > tau
            if int(un.sum()) < 6:
                break
            peak = rest[int(np.argmax(res))]
            near = un & (np.linalg.norm(rest - peak, axis=1) < 14)
            if int(near.sum()) < 3:
                res[int(np.argmax(res))] = 0
                continue
            pal = np.vstack([pal, rest[near].mean(0)])
            res = np.minimum(res, _seg_residual(rest, pal, only_with=len(pal) - 1))
    return pal


# --------------------------------------------------------------------------- 2. sub-pixel label map
def _nearest_lut(pal: np.ndarray) -> np.ndarray:
    g = np.arange(1 << 18, dtype=np.int32)
    c = np.stack([(g >> 12) & 63, (g >> 6) & 63, g & 63], -1).astype(np.float32) * 4 + 2
    best = np.empty(1 << 18, np.int32)
    for s in range(0, 1 << 18, 32768):
        best[s:s + 32768] = ((c[s:s + 32768, None, :] - pal[None]) ** 2).sum(-1).argmin(1)
    return best


def label_fine(rgb: np.ndarray, pal: np.ndarray, S: int, noise: float):
    """Label map at S times the picture size.

    A soft pixel may only take a colour that really exists next to it (the flat areas on both sides,
    or the peak of a thin feature), so blend colours cannot appear as rims, and JPEG dirt cannot make
    specks. Returns labels, and for edge pixels the other label + how much of the pixel is its own."""
    h, w = rgb.shape[:2]
    up = cv2.resize(rgb, (w * S, h * S), interpolation=cv2.INTER_CUBIC) if S > 1 else rgb
    H, W = up.shape[:2]
    upf = up.astype(np.float32)
    K = len(pal)
    q = up >> 2
    hard = _nearest_lut(pal)[(q[..., 0].astype(np.int32) << 12) | (q[..., 1].astype(np.int32) << 6) | q[..., 2]]
    other = np.full((H, W), -1, np.int16)
    fown = np.ones((H, W), np.float32)
    if K < 2:
        return hard.astype(np.int32), other, fown

    d0 = np.sqrt(((upf - pal[hard]) ** 2).sum(-1))
    g = cv2.GaussianBlur(upf, (0, 0), max(0.6, 0.45 * S))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    jxx, jyy, jxy = (gx * gx).sum(-1), (gy * gy).sum(-1), (gx * gy).sum(-1)
    core = (d0 < 18 + 6 * noise) & (np.sqrt(jxx + jyy) < (10.0 + 4 * noise) / S)
    del g, gx, gy, d0
    s2 = max(0.8, 0.5 * S)
    jxx, jyy, jxy = (cv2.GaussianBlur(j, (0, 0), s2) for j in (jxx, jyy, jxy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    del jxx, jyy, jxy

    def seg_res(c, pa, pb):
        """How far colour c is from being a mix of pa and pb, and where on the way from pa to pb it sits."""
        v = pb - pa
        d = c - pa
        t = np.clip((d * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-6), 0, 1)
        r = d - t[..., None] * v
        return np.sqrt((r * r).sum(-1)), t

    R = int(math.ceil(1.75 * S)) + 1
    steps = np.arange(1, R + 1, dtype=np.float32)
    ar = np.arange(R)
    out = hard.copy()
    ys_all, xs_all = np.nonzero(~core)
    tau3 = 34.0 + 10.0 * noise
    CH = 120000
    for s in range(0, len(ys_all), CH):
        ys, xs = ys_all[s:s + CH], xs_all[s:s + CH]
        n = len(ys)
        rows = np.arange(n)
        th = theta[ys, xs]
        nx, ny = np.cos(th), np.sin(th)
        own = hard[ys, xs]
        side_lab, ray = [], []
        for sg in (1.0, -1.0):
            yy = np.clip(np.rint(ys[:, None] + sg * steps[None] * ny[:, None]).astype(np.int32), 0, H - 1)
            xx = np.clip(np.rint(xs[:, None] + sg * steps[None] * nx[:, None]).astype(np.int32), 0, W - 1)
            cp = core[yy, xx]
            found = cp.any(1)
            first = np.where(found, cp.argmax(1), R)
            f1 = np.minimum(first, R - 1)
            side_lab.append(np.where(found, hard[yy[rows, f1], xx[rows, f1]], -1))
            ray.append((yy, xx, ar[None] < first[:, None]))
        A, B = side_lab
        has = (A >= 0) | (B >= 0)
        a0 = np.maximum(np.where(A >= 0, A, B), 0)
        b0 = np.maximum(np.where(B >= 0, B, A), 0)
        p = upf[ys, xs]
        pa, pb = pal[a0], pal[b0]
        r_own, t_own = seg_res(p, pa, pb)
        best = np.where(t_own <= 0.5, a0, b0)
        second = np.where(t_own <= 0.5, b0, a0)
        frac = np.where(t_own <= 0.5, 1 - t_own, t_own)          # share of the pixel that is its own colour
        # a colour that is NOT a mix of the two sides: a thin feature (line, small text) crosses here.
        # Its colour = the most extreme pixel on the way to the flat areas.
        i3 = np.flatnonzero(has & (r_own > tau3))
        if len(i3):
            m = np.arange(len(i3))
            yy = np.concatenate([ys[i3, None], ray[0][0][i3], ray[1][0][i3]], 1)
            xx = np.concatenate([xs[i3, None], ray[0][1][i3], ray[1][1][i3]], 1)
            vv = np.concatenate([np.ones((len(i3), 1), bool), ray[0][2][i3], ray[1][2][i3]], 1)
            res, _ = seg_res(upf[yy, xx], pa[i3, None], pb[i3, None])
            ki = np.where(vv, res, -1.0).argmax(1)
            k = hard[yy[m, ki], xx[m, ki]]
            p3 = p[i3]
            da, db = ((p3 - pa[i3]) ** 2).sum(1), ((p3 - pb[i3]) ** 2).sum(1)
            base = np.where(da <= db, a0[i3], b0[i3])
            _, tk = seg_res(p3, pal[base], pal[k])
            take = (tk > 0.5) & (k != base)
            best[i3] = np.where(take, k, base)
            second[i3] = np.where(take, base, k)
            frac[i3] = np.where(take, tk, 1 - tk)
        two = has & (second != best)
        out[ys, xs] = np.where(has, best, own)
        other[ys, xs] = np.where(two, second, -1)
        fown[ys, xs] = np.where(two, np.clip(frac, 0.5, 1.0), 1.0)
    return out.astype(np.int32), other, fown


def clean_labels(labels: np.ndarray, other: np.ndarray, fown: np.ndarray, min_area: float):
    """Patches smaller than min_area (fine pixels) take the nearest bigger region's colour."""
    from skimage.measure import label as cc_label
    reg = cc_label(labels + 1, connectivity=1)
    area = np.bincount(reg.ravel())
    small = (area < min_area)[reg]
    if small.any() and not small.all():
        _, near = cv2.distanceTransformWithLabels(small.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        good = ~small
        lut = np.zeros(int(near.max()) + 1, labels.dtype)
        lut[near[good]] = labels[good]
        labels = labels.copy()
        labels[small] = lut[near[small]]
        other = other.copy(); other[small] = -1
        fown = fown.copy(); fown[small] = 1.0
        reg = cc_label(labels + 1, connectivity=1)
    return labels, other, fown, reg.astype(np.int32)


# --------------------------------------------------------------------------- 3. planar map
class Chain:
    __slots__ = ("key", "nodes", "ue", "closed", "left", "right", "pts", "prims", "n0", "n1")


def planar_map(reg: np.ndarray, labels: np.ndarray, other: np.ndarray, fown: np.ndarray):
    """Region map -> loops of every region, cut into chains at junctions. Every border between two
    regions is ONE chain, used by both. Chain points are sub-pixel: the crack between two pixels is
    moved to where the two colours are 50 / 50."""
    h, w = reg.shape
    W1 = w + 1
    P = np.zeros((h + 2, w + 2), np.int32)
    P[1:-1, 1:-1] = reg
    Hc = P[:-1, 1:-1] != P[1:, 1:-1]            # (h+1, w)  crack between lattice (i,j)-(i,j+1)
    Vc = P[1:-1, :-1] != P[1:-1, 1:]            # (h, w+1)  crack between lattice (i,j)-(i+1,j)
    deg = np.zeros((h + 1, W1), np.uint8)
    deg[:, :-1] += Hc; deg[:, 1:] += Hc; deg[:-1, :] += Vc; deg[1:, :] += Vc
    hi, hj = np.nonzero(Hc)
    vi, vj = np.nonzero(Vc)
    nH, nV = len(hi), len(vi)
    NH = (h + 1) * w

    # sub-pixel shift of every crack (fine pixels, along the axis across the crack)
    def shift(ia, ja, ib, jb):
        ok = (ia >= 0) & (ja >= 0) & (ib < h) & (jb < w)
        ia_, ja_, ib_, jb_ = np.clip(ia, 0, h - 1), np.clip(ja, 0, w - 1), np.clip(ib, 0, h - 1), np.clip(jb, 0, w - 1)
        la, lb = labels[ia_, ja_], labels[ib_, jb_]
        fa = np.where(other[ia_, ja_] == lb, fown[ia_, ja_], 1.0)
        fb = np.where(other[ib_, jb_] == la, fown[ib_, jb_], 1.0)
        x = (fa - 0.5) / np.maximum(fa + fb - 1.0, 1e-3)
        return np.where(ok, np.clip(x, 0.0, 1.0) - 0.5, 0.0).astype(np.float32)

    shH = shift(hi - 1, hj, hi, hj)             # + = towards the pixel below
    shV = shift(vi, vj - 1, vi, vj)             # + = towards the pixel on the right

    # directed edges: E, W (horizontal cracks), S, N (vertical cracks)
    start = np.concatenate([hi * W1 + hj, hi * W1 + hj + 1, vi * W1 + vj, (vi + 1) * W1 + vj]).astype(np.int64)
    d = np.concatenate([np.zeros(nH, np.int8), np.full(nH, 2, np.int8), np.ones(nV, np.int8), np.full(nV, 3, np.int8)])
    left = np.concatenate([P[hi, hj + 1], P[hi + 1, hj + 1], P[vi + 1, vj + 1], P[vi + 1, vj]])
    right = np.concatenate([P[hi + 1, hj + 1], P[hi, hj + 1], P[vi + 1, vj], P[vi + 1, vj + 1]])
    ue = np.concatenate([hi * w + hj, hi * w + hj, NH + vi * W1 + vj, NH + vi * W1 + vj]).astype(np.int64)
    # midpoint of the crack (fine lattice coords) incl. sub-pixel shift
    mx = np.concatenate([hj + 0.5, hj + 0.5, vj + shV, vj + shV]).astype(np.float32)
    my = np.concatenate([hi + shH, hi + shH, vi + 0.5, vi + 0.5]).astype(np.float32)
    E = len(start)
    key = start * 4 + d
    order = np.argsort(key)
    start, d, left, right, ue, mx, my, key = (a[order] for a in (start, d, left, right, ue, mx, my, key))
    step = np.array([1, W1, -1, -W1], np.int64)
    end = start + step[d]
    ei, ej = end // W1, end % W1
    quad = np.stack([P[ei, ej], P[ei, ej + 1], P[ei + 1, ej + 1], P[ei + 1, ej]], 1)   # NW, NE, SE, SW
    rows = np.arange(E)
    LA = quad[rows, (d + 1) % 4]
    RA = quad[rows, (d + 2) % 4]
    d2 = np.where(LA != left, (d - 1) % 4, np.where(RA != left, d, (d + 1) % 4))
    succ = np.searchsorted(key, end * 4 + d2)

    # cycles of the successor map = boundary loops (list ranking by pointer doubling)
    rounds = int(math.ceil(math.log2(max(E, 2)))) + 1
    rep = np.arange(E)
    nxt = succ.copy()
    for _ in range(rounds):
        rep = np.minimum(rep, rep[nxt])
        nxt = nxt[nxt]
    is_rep = rep == np.arange(E)
    jump = np.where(is_rep, np.arange(E), succ)
    dist = (~is_rep).astype(np.int64)
    for _ in range(rounds):
        dist = dist + dist[jump]
        jump = jump[jump]
    length = np.bincount(rep, minlength=E)[rep]
    pos = (length - dist) % length
    o2 = np.lexsort((pos, rep))
    start, left, right, ue, mx, my, rep = (a[o2] for a in (start, left, right, ue, mx, my, rep))
    bounds = np.flatnonzero(np.r_[True, rep[1:] != rep[:-1], True])
    isj = deg.ravel()[start] >= 3

    chains: dict[int, Chain] = {}
    loops: list[tuple[int, list[tuple[int, bool]]]] = []       # (region, [(chain key, reversed)])
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = int(left[a])
        if r == 0:
            continue
        sl = slice(a, b)
        st, u_, x_, y_, rt, jj = start[sl], ue[sl], mx[sl], my[sl], right[sl], isj[sl]
        n = b - a
        refs: list[tuple[int, bool]] = []
        cuts = np.flatnonzero(jj)
        if len(cuts) == 0:
            segs = [(0, n, True)]
        else:
            if cuts[0] != 0:                                   # rotate so the loop starts at a junction
                k0 = int(cuts[0])
                st, u_, x_, y_, rt = (np.roll(v, -k0) for v in (st, u_, x_, y_, rt))
                cuts = cuts - k0
            segs = [(int(c0), int(c1), False) for c0, c1 in zip(cuts, np.r_[cuts[1:], n])]
        for c0, c1, closed in segs:
            k = int(u_[c0:c1].min())
            ch = chains.get(k)
            if ch is None:
                ch = Chain()
                ch.key, ch.closed, ch.left, ch.right = k, closed, r, int(rt[c0])
                ch.n0 = int(st[c0])
                ch.n1 = int(st[c1 % n]) if not closed else ch.n0
                mid = np.stack([x_[c0:c1], y_[c0:c1]], 1).astype(np.float64)
                if closed:
                    ch.pts = mid
                else:
                    p0 = np.array([[ch.n0 % W1, ch.n0 // W1]], np.float64)
                    p1 = np.array([[ch.n1 % W1, ch.n1 // W1]], np.float64)
                    ch.pts = np.vstack([p0, mid, p1])
                ch.prims = None
                chains[k] = ch
                refs.append((k, False))
            else:
                refs.append((k, ch.left != r if ch.left != ch.right else True))
        loops.append((r, refs))
    return chains, loops, W1


# --------------------------------------------------------------------------- 4. primitives
# ('L', p0, p1) | ('A', p0, p1, c, r, da) | ('C', p0, c1, c2, p1)       (da > 0 = clockwise on screen)
def _unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def p_start(p):
    return p[1]


def p_end(p):
    return p[2] if p[0] != "C" else p[4]


def p_reverse(p):
    if p[0] == "L":
        return ("L", p[2], p[1])
    if p[0] == "A":
        return ("A", p[2], p[1], p[3], p[4], -p[5])
    return ("C", p[4], p[3], p[2], p[1])


def p_set_start(p, v):
    if p[0] == "L":
        return ("L", v, p[2])
    if p[0] == "A":
        return _arc_through(v, p[2], p[3], p[4], p[5])
    return ("C", v, p[2] + (v - p[1]), p[3], p[4])


def p_set_end(p, v):
    if p[0] == "L":
        return ("L", p[1], v)
    if p[0] == "A":
        return _arc_through(p[1], v, p[3], p[4], p[5])
    return ("C", p[1], p[2], p[3] + (v - p[4]), v)


def _arc_through(p0, p1, c, r, da_old):
    """Arc of the same circle between new end points, keeping the direction of travel."""
    a0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
    a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
    sg = 1.0 if da_old >= 0 else -1.0
    da = ((a1 - a0) * sg) % (2 * math.pi)
    if da < 1e-9 and abs(da_old) > math.pi:
        da = 2 * math.pi
    # keep the sweep that is closest to the old one (a nearly full arc must not collapse)
    if abs(da - abs(da_old)) > math.pi and abs(da_old) < math.pi:
        da = da - 2 * math.pi if da > math.pi else da
    return ("A", p0, p1, c, r, sg * da)


def p_tan_start(p):
    if p[0] == "L":
        return _unit(p[2] - p[1])
    if p[0] == "A":
        rv = _unit(p[1] - p[3])
        t = np.array([-rv[1], rv[0]])
        return t if p[5] >= 0 else -t
    v = p[2] - p[1]
    return _unit(v if (v @ v) > 1e-12 else p[4] - p[1])


def p_tan_end(p):
    return -p_tan_start(p_reverse(p))


def p_point_param(p, v):
    """Closest point of the primitive to v -> (parameter 0..1, point)."""
    if p[0] == "L":
        dv = p[2] - p[1]
        t = float(np.clip(((v - p[1]) @ dv) / max(float(dv @ dv), 1e-12), 0, 1))
        return t, p[1] + t * dv
    if p[0] == "A":
        c, r, da = p[3], p[4], p[5]
        a0 = math.atan2(p[1][1] - c[1], p[1][0] - c[0])
        av = math.atan2(v[1] - c[1], v[0] - c[0])
        sg = 1.0 if da >= 0 else -1.0
        dl = ((av - a0) * sg) % (2 * math.pi)
        if dl > abs(da):                                    # outside the arc: nearer end
            dl = abs(da) if dl - abs(da) < 2 * math.pi - dl else 0.0
        a = a0 + sg * dl
        return (dl / abs(da) if abs(da) > 1e-12 else 0.0), c + r * np.array([math.cos(a), math.sin(a)])
    ts = np.linspace(0, 1, 65)
    pts = _bez(np.array(p[1:5]), ts)
    i = int(((pts - v) ** 2).sum(1).argmin())
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, 64)]
    for _ in range(3):
        ts2 = np.linspace(lo, hi, 17)
        pts = _bez(np.array(p[1:5]), ts2)
        i = int(((pts - v) ** 2).sum(1).argmin())
        lo, hi = ts2[max(i - 1, 0)], ts2[min(i + 1, 16)]
    return float(ts2[i]), pts[i]


def p_split(p, t, v):
    """Cut a primitive at parameter t / point v."""
    if p[0] == "L":
        return ("L", p[1], v), ("L", v, p[2])
    if p[0] == "A":
        return ("A", p[1], v, p[3], p[4], p[5] * t), ("A", v, p[2], p[3], p[4], p[5] * (1 - t))
    b0, b1, b2, b3 = p[1:5]
    q0, q1, q2 = b0 + t * (b1 - b0), b1 + t * (b2 - b1), b2 + t * (b3 - b2)
    r0, r1 = q0 + t * (q1 - q0), q1 + t * (q2 - q1)
    s0 = r0 + t * (r1 - r0)
    return ("C", b0, q0, r0, s0), ("C", s0, r1, q2, b3)


def _f(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def p_svg(p) -> str:
    if p[0] == "L":
        return f"L{_f(p[2][0])} {_f(p[2][1])}"
    if p[0] == "A":
        return f"A{_f(p[4])} {_f(p[4])} 0 {1 if abs(p[5]) > math.pi else 0} {1 if p[5] > 0 else 0} {_f(p[2][0])} {_f(p[2][1])}"
    return f"C{_f(p[2][0])} {_f(p[2][1])} {_f(p[3][0])} {_f(p[3][1])} {_f(p[4][0])} {_f(p[4][1])}"


# --------------------------------------------------------------------------- 5. fitting
def _bez(c: np.ndarray, t: np.ndarray) -> np.ndarray:
    mt = 1 - t
    return ((mt ** 3)[:, None] * c[0] + (3 * mt * mt * t)[:, None] * c[1]
            + (3 * mt * t * t)[:, None] * c[2] + (t ** 3)[:, None] * c[3])


def _gen_bezier(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
    a1, a2 = t1[None] * b1[:, None], t2[None] * b2[:, None]
    c00, c01, c11 = float((a1 * a1).sum()), float((a1 * a2).sum()), float((a2 * a2).sum())
    tmp = pts - (p0[None] * (b0 + b1)[:, None] + p3[None] * (b2 + b3)[:, None])
    x0, x1 = float((a1 * tmp).sum()), float((a2 * tmp).sum())
    det = c00 * c11 - c01 * c01
    al, ar_ = ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det) if abs(det) > 1e-12 else (0.0, 0.0)
    seg = float(np.linalg.norm(p3 - p0))
    if al < 1e-6 * seg or ar_ < 1e-6 * seg or al > 3 * seg or ar_ > 3 * seg:
        al = ar_ = seg / 3
    return np.array([p0, p0 + t1 * al, p3 + t2 * ar_, p3])


def _reparam(c, pts, u):
    d1 = 3 * (c[1:] - c[:-1])
    d2 = 2 * (d1[1:] - d1[:-1])
    mt = 1 - u
    B = _bez(c, u)
    B1 = (mt * mt)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u * u)[:, None] * d1[2]
    B2 = mt[:, None] * d2[0] + u[:, None] * d2[1]
    num = ((B - pts) * B1).sum(1)
    den = (B1 * B1).sum(1) + ((B - pts) * B2).sum(1)
    return np.clip(u - num / np.where(np.abs(den) < 1e-12, 1.0, den), 0, 1)


def fit_cubics(pts: np.ndarray, t1, t2, eps: float, depth: int = 0):
    """Schneider's curve fitting: the fewest cubic curves that stay within eps of the points."""
    n = len(pts)
    if n < 2:
        return []
    seg = float(np.linalg.norm(pts[-1] - pts[0]))
    if n == 2 or seg < 1e-9:
        return [("C", pts[0], pts[0] + t1 * seg / 3, pts[-1] + t2 * seg / 3, pts[-1])]
    dl = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    u = dl / dl[-1]
    c = _gen_bezier(pts, u, t1, t2)
    err = ((_bez(c, u) - pts) ** 2).sum(1)
    i, m = int(err.argmax()), float(err.max())
    if m > eps * eps and m < 25 * eps * eps:
        for _ in range(5):
            u = _reparam(c, pts, u)
            c = _gen_bezier(pts, u, t1, t2)
            err = ((_bez(c, u) - pts) ** 2).sum(1)
            i, m = int(err.argmax()), float(err.max())
            if m <= eps * eps:
                break
    if m <= eps * eps or depth > 12 or n < 6:
        return [("C", c[0], c[1], c[2], c[3])]
    i = min(max(i, 2), n - 3)
    k = max(1, min(i, n - 1 - i, max(2, n // 12)))
    tc = _unit(pts[i - k] - pts[i + k])
    return fit_cubics(pts[:i + 1], t1, tc, eps, depth + 1) + fit_cubics(pts[i:], -tc, t2, eps, depth + 1)


def _line_fit(Q):
    c = Q.mean(0)
    d = Q - c
    sxx, syy, sxy = float((d[:, 0] ** 2).sum()), float((d[:, 1] ** 2).sum()), float((d[:, 0] * d[:, 1]).sum())
    th = 0.5 * math.atan2(2 * sxy, sxx - syy)
    dv = np.array([math.cos(th), math.sin(th)])
    if (Q[-1] - Q[0]) @ dv < 0:
        dv = -dv
    dev = np.abs(d[:, 0] * -dv[1] + d[:, 1] * dv[0])
    return c, dv, float(dev.max())


def _circle_fit(Q):
    x, y = Q[:, 0], Q[:, 1]
    xm, ym = x.mean(), y.mean()
    u, v = x - xm, y - ym
    suu, svv, suv = (u * u).sum(), (v * v).sum(), (u * v).sum()
    det = suu * svv - suv * suv
    if abs(det) < 1e-9 * max(suu * svv, 1e-9):
        return None
    b0 = 0.5 * ((u ** 3).sum() + (u * v * v).sum())
    b1 = 0.5 * ((v ** 3).sum() + (v * u * u).sum())
    uc, vc = (b0 * svv - b1 * suv) / det, (b1 * suu - b0 * suv) / det
    r = math.sqrt(uc * uc + vc * vc + (suu + svv) / len(Q))
    cx, cy = xm + uc, ym + vc
    for _ in range(4):                                      # geometric refinement
        dx, dy = x - cx, y - cy
        dd = np.hypot(dx, dy)
        if dd.min() < 1e-9:
            break
        J = np.stack([-dx / dd, -dy / dd, -np.ones_like(dd)], 1)
        try:
            dlt = np.linalg.lstsq(J, -(dd - r), rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        cx, cy, r = cx + dlt[0], cy + dlt[1], r + dlt[2]
        if not math.isfinite(r) or r <= 0 or r > 1e6:
            return None
    dev = float(np.abs(np.hypot(x - cx, y - cy) - r).max())
    return np.array([cx, cy]), float(r), dev


def _arclen(Q):
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) if len(Q) > 1 else 0.0


def _reach(Q, s, test, min_n):
    """Largest e so that test(Q[s:e+1]) holds (gallop + bisect)."""
    n = len(Q)
    lo = s + min_n
    if lo >= n or not test(Q[s:lo + 1]):
        return s
    stepn = min_n
    hi = lo
    while True:
        nx = min(hi + stepn, n - 1)
        if nx == hi:
            return hi
        if test(Q[s:nx + 1]):
            hi = nx
            stepn *= 2
        else:
            bad = nx
            break
    while bad - hi > 1:
        m = (hi + bad) // 2
        if test(Q[s:m + 1]):
            hi = m
        else:
            bad = m
    return hi


def _mk_arc(Q, c, r):
    ang = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    da = float(ang[-1] - ang[0])
    p0 = c + r * np.array([math.cos(ang[0]), math.sin(ang[0])])
    p1 = c + r * np.array([math.cos(ang[-1]), math.sin(ang[-1])])
    return ("A", p0, p1, c, r, da)


def _tokens(Q, eps, sp):
    """Greedy cut of a smooth run of points into lines 'L', arcs 'A' and free bits 'F'."""
    n = len(Q)
    min_n = max(3, int(round(1.0 / sp)))
    line_ok = lambda q: _line_fit(q)[2] <= eps

    def arc_ok(q):
        f = _circle_fit(q)
        return f is not None and f[2] <= eps and f[1] >= 0.75

    out = []
    s = 0
    while s < n - 1:
        eL = _reach(Q, s, line_ok, min_n)
        if eL >= n - 1:
            out.append(("L", s, n - 1))
            break
        eA = _reach(Q, s, arc_ok, max(min_n, int(round(2.0 / sp))))
        lenL, lenA = _arclen(Q[s:eL + 1]), _arclen(Q[s:eA + 1])
        use_arc = False
        if eA > eL and lenA >= 1.25 * lenL + 1.0:
            f = _circle_fit(Q[s:eA + 1])
            use_arc = f is not None and lenA / f[1] >= math.radians(14)
        if use_arc:
            out.append(("A", s, eA)); s = eA
        elif eL > s and lenL >= 2.0:
            out.append(("L", s, eL)); s = eL
        else:
            e = min(s + min_n, n - 1)
            out.append(("F", s, e)); s = e
    return out


def _tangent(Q, at_start: bool, sp: float):
    m = min(len(Q) - 1, max(2, int(round(1.5 / sp))))
    v = (Q[m] - Q[0]) if at_start else (Q[-1 - m] - Q[-1])
    return _unit(v)


def _join(p, q, b):
    """Common vertex of two neighbouring primitives (line / arc), near the data point b."""
    def line_of(z):
        return z[1], _unit(z[2] - z[1])

    if p[0] == "L" and q[0] == "L":
        (a0, da), (b0, db) = line_of(p), line_of(q)
        cr = da[0] * db[1] - da[1] * db[0]
        if abs(cr) < math.sin(math.radians(4)):
            return 0.5 * ((a0 + ((b - a0) @ da) * da) + (b0 + ((b - b0) @ db) * db))
        t = ((b0[0] - a0[0]) * db[1] - (b0[1] - a0[1]) * db[0]) / cr
        v = a0 + t * da
        return v if np.linalg.norm(v - b) < 3.0 else b
    if {p[0], q[0]} == {"L", "A"}:
        ln, ar_ = (p, q) if p[0] == "L" else (q, p)
        a0, da = line_of(ln)
        c, r = ar_[3], ar_[4]
        foot = a0 + ((c - a0) @ da) * da
        dist = float(np.linalg.norm(c - foot))
        if abs(dist - r) <= max(0.3, 0.04 * r) or dist >= r:
            return foot                                       # tangent join
        hl = math.sqrt(max(r * r - dist * dist, 0.0))
        c1, c2 = foot + hl * da, foot - hl * da
        v = c1 if np.linalg.norm(c1 - b) < np.linalg.norm(c2 - b) else c2
        return v if np.linalg.norm(v - b) < 3.0 else b
    if p[0] == "A" and q[0] == "A":
        c1, r1, c2, r2 = p[3], p[4], q[3], q[4]
        dv = c2 - c1
        dd = float(np.linalg.norm(dv))
        if dd < 1e-9:
            return b
        a = (r1 * r1 - r2 * r2 + dd * dd) / (2 * dd)
        h2 = r1 * r1 - a * a
        base = c1 + a * dv / dd
        if h2 <= 0:
            return base
        off = math.sqrt(h2) * np.array([-dv[1], dv[0]]) / dd
        v = base + off if np.linalg.norm(base + off - b) < np.linalg.norm(base - off - b) else base - off
        return v if np.linalg.norm(v - b) < 3.0 else b
    return b


def fit_section(Q: np.ndarray, eps: float, sp: float, trim0: bool, trim1: bool):
    """One smooth run of points (no corner inside) -> primitives from Q[0] to Q[-1]."""
    n = len(Q)
    if n < 2:
        return []
    if n == 2:
        return [("L", Q[0], Q[1])]
    m = int(round(0.6 / sp))
    a = m if trim0 and n > 4 * m else 0
    b = n - m if trim1 and n > 4 * m else n
    Qt = Q[a:b]
    c, dv, dev = _line_fit(Qt)
    if dev <= eps:
        return [("L", c + ((Q[0] - c) @ dv) * dv, c + ((Q[-1] - c) @ dv) * dv)]
    f = _circle_fit(Qt)
    if f is not None and f[2] <= eps and f[1] >= 0.75 and _arclen(Qt) / f[1] >= math.radians(8):
        return [_mk_arc(Q, f[0], f[1])]

    toks = _tokens(Qt, eps, sp)
    toks = [(k, s + a, e + a) for k, s, e in toks]
    toks[0] = (toks[0][0], 0, toks[0][2])
    toks[-1] = (toks[-1][0], toks[-1][1], n - 1)
    # weak pieces become free curve: short lines inside a curve, arcs that are not alone between lines
    kinds = [t[0] for t in toks]
    for i, (k, s, e) in enumerate(toks):
        ln = _arclen(Q[s:e + 1])
        prev_k = kinds[i - 1] if i > 0 else "END"
        next_k = kinds[i + 1] if i + 1 < len(toks) else "END"
        if k == "L" and ln < 3.0 and (prev_k != "END" or next_k != "END"):
            toks[i] = ("F", s, e)
        if k == "A" and not (prev_k in ("L", "END") and next_k in ("L", "END")):
            toks[i] = ("F", s, e)
    merged = []
    for k, s, e in toks:
        if merged and merged[-1][0] == "F" and k == "F":
            merged[-1] = ("F", merged[-1][1], e)
        else:
            merged.append((k, s, e))
    toks = merged
    # lines / arcs from their own points (ends trimmed: the neighbour bends them)
    prims: list = [None] * len(toks)
    for i, (k, s, e) in enumerate(toks):
        seg = Q[s:e + 1]
        tm = max(1, (e - s) // 8)
        core = seg[tm:-tm] if len(seg) > 6 * tm else seg
        if k == "L":
            c, dv, _ = _line_fit(core)
            prims[i] = ("L", c + ((seg[0] - c) @ dv) * dv, c + ((seg[-1] - c) @ dv) * dv)
        elif k == "A":
            f = _circle_fit(core)
            if f is None:
                toks[i] = ("F", s, e)
            else:
                prims[i] = _mk_arc(seg, f[0], f[1])
    # shared vertices between line / arc neighbours
    for i in range(len(toks) - 1):
        if prims[i] is not None and prims[i + 1] is not None:
            v = _join(prims[i], prims[i + 1], Q[toks[i][2]])
            prims[i] = p_set_end(prims[i], v)
            prims[i + 1] = p_set_start(prims[i + 1], v)
    out = []
    for i, (k, s, e) in enumerate(toks):
        if prims[i] is not None:
            out.append(prims[i])
            continue
        seg = Q[s:e + 1].copy()
        if i > 0 and prims[i - 1] is not None:
            seg[0] = p_end(prims[i - 1]); t1 = p_tan_end(prims[i - 1])
        else:
            t1 = _tangent(seg, True, sp)
        if i + 1 < len(toks) and prims[i + 1] is not None:
            seg[-1] = p_start(prims[i + 1]); t2 = -p_tan_start(prims[i + 1])
        else:
            t2 = _tangent(seg, False, sp)
        stepn = max(1, int(round(0.4 / sp)))
        idx = np.unique(np.r_[np.arange(0, len(seg), stepn), len(seg) - 1])
        out.extend(fit_cubics(seg[idx], t1, t2, eps * 1.25))
    return out


def find_corners(P: np.ndarray, closed: bool, sp: float, min_deg: float = 30.0) -> np.ndarray:
    """Indices of sharp corners: the turn is as big at a small scale as at twice that scale."""
    n = len(P)
    k1 = max(3, int(round(1.4 / sp)))
    k2 = 2 * k1
    if n < 2 * k1 + 1:
        return np.zeros(0, np.int64)
    idx = np.arange(n)

    def turn(k):
        if closed:
            a, b = P[(idx - k) % n], P[(idx + k) % n]
        else:
            a, b = P[np.maximum(idx - k, 0)], P[np.minimum(idx + k, n - 1)]
        v1, v2 = P - a, b - P
        cr = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        return np.degrees(np.abs(np.arctan2(cr, (v1 * v2).sum(1))))

    t1, t2 = turn(k1), turn(k2)
    cand = (t1 > min_deg) & (t1 > 0.72 * t2)
    if not closed:
        cand[:k1 // 2 + 1] = False
        cand[n - k1 // 2 - 1:] = False
    out = []
    for i in np.flatnonzero(cand):
        w = (np.arange(i - k1, i + k1 + 1) % n) if closed else np.arange(max(i - k1, 0), min(i + k1 + 1, n))
        if t1[i] >= t1[w].max() - 1e-9 and (not out or (i - out[-1]) > k1 // 2):
            out.append(int(i))
    if closed and len(out) > 1 and (out[0] + n - out[-1]) <= k1 // 2:
        out.pop()
    return np.asarray(out, np.int64)


def fit_polyline(P: np.ndarray, closed: bool, eps: float, sp: float, ends_trim=(True, True)):
    """Points of one (super-)chain -> primitives. Returns (primitives, index of the point where each starts)."""
    n = len(P)
    if closed:
        if n < 8:
            return [("L", P[i], P[(i + 1) % n]) for i in range(n)], list(range(n))
        cor = find_corners(P, True, sp)
        if len(cor) == 0:
            f = _circle_fit(P)
            if f is not None and f[2] <= eps * 1.2:
                return [("O", f[0], f[1])], [0]
            el = _ellipse_fit(P, eps * 1.2)
            if el is not None:
                return [el], [0]
            k1 = max(3, int(round(1.4 / sp)))
            idx = np.arange(n)
            v1, v2 = P - P[(idx - k1) % n], P[(idx + k1) % n] - P
            s0 = int(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))).argmax())
            Q = np.vstack([np.roll(P, -s0, axis=0), P[s0:s0 + 1]])
            prims = fit_section(Q, eps, sp, False, False)
            if len(prims) >= 2:                               # close the seam smoothly
                v = _join(prims[-1], prims[0], Q[0]) if prims[-1][0] != "C" and prims[0][0] != "C" else p_start(prims[0])
                prims[-1] = p_set_end(prims[-1], v)
                prims[0] = p_set_start(prims[0], v)
            return prims, None
        sections = [(int(cor[i]), int(cor[(i + 1) % len(cor)])) for i in range(len(cor))]
        prims_all, first = [], []
        for a, b in sections:
            Q = P[a:b + 1] if b > a else np.vstack([P[a:], P[:b + 1]])
            pr = fit_section(Q, eps, sp, True, True)
            first.append(len(prims_all))
            prims_all.extend(pr)
        first.append(len(prims_all))
        for si in range(len(sections)):                      # sharp corner = where the two sides really meet
            i_prev = first[si + 1] - 1
            i_next = first[(si + 1) % len(sections)]
            b = P[sections[si][1]]
            p, q = prims_all[i_prev], prims_all[i_next]
            v = _join(p, q, b) if p[0] != "C" and q[0] != "C" else (p_end(p) if p[0] != "C" else p_start(q) if q[0] != "C" else b)
            prims_all[i_prev] = p_set_end(p, v)
            prims_all[i_next] = p_set_start(prims_all[i_next], v)
        return prims_all, None
    if n < 3:
        return [("L", P[0], P[-1])], None
    cor = [int(c) for c in find_corners(P, False, sp)]
    cuts = [0] + cor + [n - 1]
    prims_all, first = [], []
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        pr = fit_section(P[a:b + 1], eps, sp, (i > 0) or ends_trim[0], (i < len(cuts) - 2) or ends_trim[1])
        first.append(len(prims_all))
        prims_all.extend(pr)
    for i in range(1, len(cuts) - 1):
        ip, iq = first[i] - 1, first[i]
        p, q = prims_all[ip], prims_all[iq]
        b = P[cuts[i]]
        v = _join(p, q, b) if p[0] != "C" and q[0] != "C" else (p_end(p) if p[0] != "C" else p_start(q) if q[0] != "C" else b)
        prims_all[ip] = p_set_end(p, v)
        prims_all[iq] = p_set_start(q, v)
    return prims_all, None


def _ellipse_fit(P: np.ndarray, eps: float):
    if len(P) < 12:
        return None
    try:
        (cx, cy), (d1, d2), ang = cv2.fitEllipseDirect(P.astype(np.float32))
    except cv2.error:
        return None
    a, b = d1 / 2, d2 / 2
    if not (math.isfinite(a) and math.isfinite(b)) or min(a, b) < 1.0 or min(a, b) / max(a, b) < 0.12:
        return None
    th = math.radians(ang)
    ct, st = math.cos(th), math.sin(th)
    x, y = P[:, 0] - cx, P[:, 1] - cy
    xr, yr = x * ct + y * st, -x * st + y * ct
    F = (xr / a) ** 2 + (yr / b) ** 2 - 1
    gr = 2 * np.sqrt((xr / a ** 2) ** 2 + (yr / b ** 2) ** 2)
    if float(np.abs(F / np.maximum(gr, 1e-9)).max()) > eps:
        return None
    return ("E", np.array([cx, cy]), float(a), float(b), float(ang))


# --------------------------------------------------------------------------- 6. assemble
def _loop_path(prims) -> str:
    if len(prims) == 1 and prims[0][0] == "O":
        c, r = prims[0][1], prims[0][2]
        return (f"M{_f(c[0] - r)} {_f(c[1])}A{_f(r)} {_f(r)} 0 1 1 {_f(c[0] + r)} {_f(c[1])}"
                f"A{_f(r)} {_f(r)} 0 1 1 {_f(c[0] - r)} {_f(c[1])}Z")
    if len(prims) == 1 and prims[0][0] == "E":
        _, c, a, b, ang = prims[0]
        th = math.radians(ang)
        dx, dy = a * math.cos(th), a * math.sin(th)
        return (f"M{_f(c[0] - dx)} {_f(c[1] - dy)}A{_f(a)} {_f(b)} {_f(ang)} 1 1 {_f(c[0] + dx)} {_f(c[1] + dy)}"
                f"A{_f(a)} {_f(b)} {_f(ang)} 1 1 {_f(c[0] - dx)} {_f(c[1] - dy)}Z")
    s = p_start(prims[0])
    return f"M{_f(s[0])} {_f(s[1])}" + "".join(p_svg(p) for p in prims) + "Z"


def trace_clean(rgb: np.ndarray, max_colors: int = 24, eps: float = 0.3, transparent: bool = False,
                detail: float = 1.0):
    """rgb picture -> (svg, palette as hex list, stats)."""
    h, w = rgb.shape[:2]
    big = max(h, w)
    S = 4 if big <= 700 else 3 if big <= 1000 else 2 if big <= 1800 else 1
    noise = noise_level(rgb)
    src = rgb
    if noise > 0.35:                                   # JPEG / scan: calm the dirt, keep the edges
        src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0)
    pal = find_palette(src, max_colors, noise)
    labels, other, fown = label_fine(src, pal, S, noise)
    min_area = (1.0 + 2.5 * min(noise, 2.0)) * S * S / max(detail, 0.1)
    labels, other, fown, reg = clean_labels(labels, other, fown, min_area)
    chains, loops, W1 = planar_map(reg, labels, other, fown)
    sp = 1.0 / S                                       # spacing of chain points in picture pixels
    eps_fit = eps * (1.0 + 0.5 * min(noise, 2.0))
    for ch in chains.values():
        ch.pts = ch.pts / S
        frame = ch.left == 0 or ch.right == 0
        prims, _ = fit_polyline(ch.pts, ch.closed, 1e-6 if frame else eps_fit, sp, (True, True))
        ch.prims = prims
    # region colour + outer loop (largest loop of the region); holes are simply covered by what is inside
    reg_label = np.zeros(int(reg.max()) + 1, np.int32)
    reg_label[reg.ravel()] = labels.ravel()
    best: dict[int, tuple[float, list]] = {}
    for r, refs in loops:
        prims = []
        for k, rev in refs:
            pr = chains[k].prims
            prims.extend([p_reverse(p) for p in reversed(pr)] if rev and pr and pr[0][0] not in "OE" else pr)
        area = _loop_area(refs, chains)
        if r not in best or abs(area) > abs(best[r][0]):
            best[r] = (area, prims)
    pal_u8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    for i, c in enumerate(pal_u8):                      # pure white / black stay pure
        if c.min() >= 251:
            pal_u8[i] = 255
        elif c.max() <= 4:
            pal_u8[i] = 0
    body = []
    n_prim = {"L": 0, "A": 0, "C": 0, "O": 0, "E": 0}
    for r, (area, prims) in sorted(best.items(), key=lambda kv: -abs(kv[1][0])):
        if not prims:
            continue
        col = "#%02x%02x%02x" % tuple(int(v) for v in pal_u8[reg_label[r]])
        for p in prims:
            n_prim[p[0]] += 1
        if len(prims) == 1 and prims[0][0] == "O":
            body.append(f'<circle cx="{_f(prims[0][1][0])}" cy="{_f(prims[0][1][1])}" r="{_f(prims[0][2])}" fill="{col}"/>')
        elif len(prims) == 1 and prims[0][0] == "E":
            _, c, a, b, ang = prims[0]
            body.append(f'<ellipse cx="{_f(c[0])}" cy="{_f(c[1])}" rx="{_f(a)}" ry="{_f(b)}" fill="{col}" '
                        f'transform="rotate({_f(ang)} {_f(c[0])} {_f(c[1])})"/>')
        else:
            body.append(f'<path d="{_loop_path(prims)}" fill="{col}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
           + "\n".join(body) + "\n</svg>\n")
    used = np.bincount(labels.ravel(), minlength=len(pal_u8))
    hexes = ["#%02x%02x%02x" % tuple(int(v) for v in pal_u8[i]) for i in np.argsort(-used) if used[i] > 0]
    stats = {"work": f"{w * S}x{h * S}", "regions": len(best), "lines": n_prim["L"], "arcs": n_prim["A"],
             "curves": n_prim["C"], "circles": n_prim["O"] + n_prim["E"], "noise": round(noise, 2)}
    return svg, hexes, stats


def _loop_area(refs, chains) -> float:
    pts = []
    for k, rev in refs:
        p = chains[k].pts
        pts.append(p[::-1] if rev else p)
    P = np.vstack(pts)
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
