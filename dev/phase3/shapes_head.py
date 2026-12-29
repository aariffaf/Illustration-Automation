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

