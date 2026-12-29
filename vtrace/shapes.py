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
import os
import threading
import time

import cv2
import numpy as np

from . import fastfit as _FF

# --------------------------------------------------------------------------- 1. palette


def lab_of(rgb) -> np.ndarray:
    """(N,3) RGB -> true CIE Lab (L 0..100)."""
    a = np.ascontiguousarray(np.clip(np.rint(np.asarray(rgb, np.float32)), 0, 255).astype(np.uint8).reshape(1, -1, 3))
    x = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    x[:, 0] *= 100 / 255
    x[:, 1:] -= 128
    return x


def noise_level(rgb: np.ndarray) -> float:
    """0 for clean artwork, about 1 for an ordinary JPEG, 2+ for a heavily squeezed one or a scan."""
    k = np.ones((3, 3), np.uint8)
    rng = (cv2.dilate(rgb, k).astype(np.int16) - cv2.erode(rgb, k)).max(-1)
    flat = rng <= 28
    if not flat.any():
        return 3.0
    base = float(np.abs(rgb.astype(np.int16) - cv2.medianBlur(rgb, 3)).max(-1)[flat].mean())
    strong = rng > 80                                  # JPEG dirt sits in a band a few pixels away from every edge;
    if strong.any():                                   # in clean artwork that band is perfectly flat
        dist = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 3)
        ring = (dist >= 2.5) & (dist <= 6)
        if int(ring.sum()) > 200:
            p50, p75 = np.percentile(rng[ring], [50, 75])
            base = max(base, float(p50 + p75) / 16.0)
    return float(min(base, 4.0))


def _seg_residual(px: np.ndarray, pal: np.ndarray, only_with: int | None = None, ext: float = 0.2) -> np.ndarray:
    """Distance of every colour to the nearest palette colour or mix of two palette colours
    (a little beyond both ends too: sharpening and JPEG overshoot)."""
    best = np.full(len(px), np.inf, np.float32)
    K = len(pal)
    for i in range(K):
        d = px - pal[i]
        if only_with is None or i == only_with:
            best = np.minimum(best, np.sqrt((d * d).sum(1)))
        for j in range(i + 1, K):
            if only_with is not None and only_with not in (i, j):
                continue
            v = pal[j] - pal[i]
            t = np.clip((d @ v) / max(float(v @ v), 1e-6), -ext, 1 + ext)
            r = d - t[:, None] * v
            best = np.minimum(best, np.sqrt((r * r).sum(1)))
    return best


def find_palette(rgb: np.ndarray, max_colors: int, noise: float) -> np.ndarray:
    """True colours of the artwork: colours of FLAT areas (soft edge pixels cannot become colours),
    plus the peak colour of thin features that have no flat pixel at all (thin lines, small text)."""
    h, w = rgb.shape[:2]
    dirty = noise > 0.35
    k = np.ones((3, 3), np.uint8)
    rng = (cv2.dilate(rgb, k).astype(np.int16) - cv2.erode(rgb, k)).max(-1)
    flat = rng <= 6 + 5 * noise
    if flat.mean() < 0.05:
        flat = rng <= np.percentile(rng, 40)
    depth = cv2.distanceTransform(flat.astype(np.uint8), cv2.DIST_L2, 3)     # how deep inside a flat area
    px = rgb[flat].astype(np.int64)
    deep = (depth[flat] >= 2.5).astype(np.float64)
    keys = ((px[:, 0] >> 3) << 10) | ((px[:, 1] >> 3) << 5) | (px[:, 2] >> 3)
    cnt = np.bincount(keys, minlength=32768).astype(np.float64)
    dcnt = np.bincount(keys, weights=deep, minlength=32768)
    sums = np.stack([np.bincount(keys, weights=px[:, c], minlength=32768) for c in range(3)], 1)
    idx = np.nonzero(cnt)[0]
    idx = idx[np.argsort(-cnt[idx])]
    merge = 7.0 + 5.0 * min(noise, 2.5)
    labs = lab_of(sums[idx] / cnt[idx, None])
    cl_sum: list[np.ndarray] = []
    cl_cnt: list[float] = []
    cl_deep: list[float] = []
    cl_lab: list[np.ndarray] = []
    for n, i in enumerate(idx):
        if cl_lab:
            d = np.linalg.norm(np.asarray(cl_lab) - labs[n], axis=1)
            j = int(d.argmin())
            if d[j] < merge:
                cl_sum[j] += sums[i]
                cl_cnt[j] += cnt[i]
                cl_deep[j] += dcnt[i]
                continue
        if len(cl_lab) >= 6 * max_colors:
            continue
        cl_sum.append(sums[i].copy())
        cl_cnt.append(cnt[i])
        cl_deep.append(dcnt[i])
        cl_lab.append(labs[n])
    min_px = max(4.0, 0.00002 * h * w)
    order = [j for j in np.argsort(-np.asarray(cl_cnt)) if cl_cnt[j] >= min_px]
    if dirty:      # in a dirty picture a real colour has pixels well inside a flat area; edge dirt does not
        order = [j for j in order if cl_deep[j] >= 6]
    order = order[:max_colors] or [int(np.argmax(cl_cnt))]
    pal = np.asarray([cl_sum[j] / cl_cnt[j] for j in order], np.float32)

    # thin features: colours that are neither a palette colour nor a mix of two.
    # The true colour of a thin feature shows in its MIDDLE (its edge pixels are mixes with what is around it),
    # so only the pixels that stand out most from the flat colour around them are asked (the ridge),
    # and the most distinct colour is taken first (a paler one may be just a thinner piece of the same thing).
    nf = ~flat
    if nf.any() and flat.any():
        _, near_ix = cv2.distanceTransformWithLabels(nf.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        lutc = np.zeros((int(near_ix.max()) + 1, 3), np.float32)
        lutc[near_ix[flat]] = rgb[flat]
        rgbf = rgb.reshape(-1, 3)
        nearf = near_ix.ravel()
        e = np.sqrt(((rgb.astype(np.float32) - lutc[near_ix]) ** 2).sum(-1))
        ridge = nf & (e >= cv2.dilate(e, np.ones((5, 5), np.uint8)) - (2.0 + 4.0 * noise))
        rng_ = np.random.default_rng(1)
        ri = np.flatnonzero(ridge.ravel())
        ai = np.flatnonzero(nf.ravel())
        if len(ri) > 40000:
            ri = rng_.choice(ri, 40000, replace=False)
        if len(ai) > 60000:
            ai = rng_.choice(ai, 60000, replace=False)
        rest, ev, bgr = rgbf[ri].astype(np.float32), e.ravel()[ri], lutc[nearf[ri]]
        allp, bga = rgbf[ai].astype(np.float32), lutc[nearf[ai]]
        if len(rest):
            res = _seg_residual(rest, pal)
            resa = _seg_residual(allp, pal)
            tau = 26 + 30 * noise
            need = 3 + 12 * noise
            rad = 14 + 6 * noise
            for _ in range(14):
                if len(pal) >= max_colors:
                    break
                un = np.flatnonzero(res > tau)
                if len(un) < 2:
                    break
                si = un[np.argsort(ev[un])[int(0.95 * (len(un) - 1))]]
                seed = rest[si]
                ua = allp[resa > tau]
                grp = ua[:0]
                for _ in range(8):                            # walk to where most pixels of this colour are
                    grp = ua[np.linalg.norm(ua - seed, axis=1) < rad]
                    if len(grp) == 0:
                        break
                    new_ = grp.mean(0)
                    if float(np.linalg.norm(new_ - seed)) < 0.5:
                        seed = new_
                        break
                    seed = new_
                if len(grp) < need:
                    res[si] = 0
                    res[np.linalg.norm(rest - rest[si], axis=1) < 0.5 * rad] = 0
                    continue
                if dirty:                                     # JPEG: the pixels of one colour scatter widely around it
                    b0 = bgr[si]
                    v = seed - b0
                    L2 = float(v @ v)
                    same = np.linalg.norm(bga - b0, axis=1) < 12 + 6 * noise
                    if L2 > 400 and int(same.sum()) >= need:
                        dA = allp[same] - b0
                        t = (dA @ v) / L2
                        perp = dA - t[:, None] * v
                        sel = (t >= 0.6) & (np.linalg.norm(perp, axis=1) < 2.5 * rad)
                        if int(sel.sum()) >= need:
                            tq = float(np.percentile(t[sel], 80))
                            top = sel & (t >= 0.85 * tq)
                            seed = np.clip(b0 + tq * v + perp[top].mean(0), 0, 255)
                pal = np.vstack([pal, seed[None].astype(np.float32)])
                res = np.minimum(res, _seg_residual(rest, pal, only_with=len(pal) - 1))
                resa = np.minimum(resa, _seg_residual(allp, pal, only_with=len(pal) - 1))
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
    lut = _nearest_lut(pal)
    fast = _FF.HAVE and up.dtype == np.uint8 and pal.dtype == np.float32
    if fast:
        up = np.ascontiguousarray(up)
        with _PAR:
            hard = _FF.nearest_idx(up, lut)
    else:
        q = up >> 2
        hard = lut[(q[..., 0].astype(np.int32) << 12) | (q[..., 1].astype(np.int32) << 6) | q[..., 2]]
    other = np.full((H, W), -1, np.int16)
    fown = np.ones((H, W), np.float32)
    if K < 2:
        return hard.astype(np.int32), other, fown

    g = cv2.GaussianBlur(upf, (0, 0), max(0.6, 0.45 * S))
    if fast:
        # the limits are compared in single precision, as NumPy does with plain numbers
        lim = [float(v) if isinstance(v, np.floating) else float(np.float32(v))
               for v in (18 + 14 * noise, (10.0 + 10 * noise) / S)]
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        with _PAR:
            core, jxx, jyy, jxy = _FF.label_core(up, hard, np.ascontiguousarray(pal), gx, gy, lim[0], lim[1])
        d0 = None
    else:
        d0 = np.sqrt(((upf - pal[hard]) ** 2).sum(-1))
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        jxx, jyy, jxy = (gx * gx).sum(-1), (gy * gy).sum(-1), (gx * gy).sum(-1)
        core = (d0 < 18 + 14 * noise) & (np.sqrt(jxx + jyy) < (10.0 + 10 * noise) / S)
    extra = 0.0
    if noise > 0.35:      # JPEG: a bright and a dark fringe run along every edge. A strip that thin is not a flat
        extra = 0.75 + 0.5 * min(noise, 2.0)                  # area, whatever colour it comes nearest to
        rf = max(1, int(round(extra * S)))
        ker_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rf + 1, 2 * rf + 1))
        wide = np.zeros((H, W), bool)
        for kk in range(K):
            mk = (hard == kk).astype(np.uint8)
            if mk.any():
                wide |= cv2.morphologyEx(mk, cv2.MORPH_OPEN, ker_o) > 0
        core &= wide
    del g, gx, gy, d0
    s2 = max(0.8, 0.5 * S)
    jxx, jyy, jxy = (cv2.GaussianBlur(j, (0, 0), s2) for j in (jxx, jyy, jxy))

    def seg_res(c, pa, pb):
        """How far colour c is from being a mix of pa and pb, and where on the way from pa to pb it sits."""
        v = pb - pa
        d = c - pa
        t = np.clip((d * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-6), 0, 1)
        r = d - t[..., None] * v
        return np.sqrt((r * r).sum(-1)), t

    # which colours have a flat area close by (a thin tip continues its own shape, not a far-away one)
    k3 = np.ones((3, 3), np.uint8)
    q0 = rgb >> 2
    hard0 = lut[(q0[..., 0].astype(np.int32) << 12) | (q0[..., 1].astype(np.int32) << 6) | q0[..., 2]]
    flat0 = (cv2.dilate(rgb, k3).astype(np.int16) - cv2.erode(rgb, k3)).max(-1) <= 8 + 6 * noise
    D = 4
    hs, ws = -(-h // D), -(-w // D)
    near_k = np.zeros((hs, ws, K), bool)
    ker = np.ones((7, 7), np.uint8)                           # 3 cells of 4 px each way
    pad = np.zeros((hs * D, ws * D), bool)
    for kk in range(K):
        pad[:h, :w] = flat0 & (hard0 == kk)
        if pad.any():
            near_k[..., kk] = cv2.dilate(pad.reshape(hs, D, ws, D).any((1, 3)).astype(np.uint8), ker) > 0
    tmin = 0.25
    marg = 4.0 + 6.0 * noise

    R = int(math.ceil((1.75 + extra) * S)) + 1
    steps = np.arange(1, R + 1, dtype=np.float32)
    ar = np.arange(R)
    out = hard.copy()
    ys_all, xs_all = np.nonzero(~core)
    tau3 = 34.0 + 30.0 * noise
    tolm = 12.0 + 12.0 * noise
    CH = 60000
    for s in range(0, len(ys_all), CH):
        ys, xs = ys_all[s:s + CH], xs_all[s:s + CH]
        n = len(ys)
        rows = np.arange(n)
        th = 0.5 * np.arctan2(2 * jxy[ys, xs], jxx[ys, xs] - jyy[ys, xs])     # edge direction, only where needed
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
            peak = upf[yy[m, ki], xx[m, ki]]
            p3 = p[i3]
            da, db = ((p3 - pa[i3]) ** 2).sum(1), ((p3 - pb[i3]) ** 2).sum(1)
            base = np.where(da <= db, a0[i3], b0[i3])
            # a feature thinner than a pixel never shows its full colour: its strongest pixel is a MIX of the
            # colour around it and its own colour. Take the palette colour that explains that mix.
            pbase = pal[base]
            dpk = peak - pbase
            vK = pal[None] - pbase[:, None]
            tK = np.clip((dpk[:, None] * vK).sum(-1) / np.maximum((vK * vK).sum(-1), 1e-6), 0.0, 1.3)
            rK = np.sqrt(((dpk[:, None] - tK[..., None] * vK) ** 2).sum(-1))
            dK = np.sqrt(((peak[:, None] - pal[None]) ** 2).sum(-1))
            near = near_k[ys[i3] // (S * D), xs[i3] // (S * D)]
            c1 = (rK < 2.0 * tolm) & (tK > tmin) & near       # a colour that exists around here comes first
            c1[m, base] = False
            c2 = (rK < tolm) & (tK > tmin)
            c2[m, base] = False
            cand = np.where(c1.any(1)[:, None], c1, c2)
            sure = cand.any(1)
            rc = np.where(cand, rK, np.inf)                   # the colour that explains the mix best;
            tied = cand & (rK <= rc.min(1)[:, None] + marg)   # if several do: the one nearest to what is seen
            kh = hard[yy[m, ki], xx[m, ki]]
            k = np.where(sure, np.where(tied, dK, np.inf).argmin(1), kh)
            half = np.where(sure, 0.5 * np.clip(tK[m, k], tmin, 1.0), 0.5)     # thinner than a pixel: half its own peak
            _, tk = seg_res(p3, pal[base], pal[k])
            take = (tk > half) & (k != base)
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
    if _FF.HAVE and labels.dtype == np.int32 and other.dtype == np.int16 and fown.dtype == np.float32:
        labels = np.ascontiguousarray(labels)
        reg, area = _FF.regions4(labels)
        small, k = _FF.small_mask(reg, area, float(min_area))
        if 0 < k < small.size:
            _, near = cv2.distanceTransformWithLabels(small, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            labels, other, fown = labels.copy(), np.ascontiguousarray(other).copy(), np.ascontiguousarray(fown).copy()
            _FF.fill_small(labels, other, fown, small, near)
            reg, area = _FF.regions4(labels)
        return labels, other, fown, reg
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
    __slots__ = ("key", "closed", "left", "right", "pts", "good", "prims", "n0", "n1", "frame", "sup")


def planar_map(reg: np.ndarray, labels: np.ndarray, other: np.ndarray, fown: np.ndarray, S: int):
    """Region map -> loops of every region, cut into chains at junctions. Every border between two
    regions is ONE chain, used by both. Points come out in picture pixels."""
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

    def shift(ia, ja, ib, jb):                  # first guess of the edge inside the crack's two pixels
        ok = (ia >= 0) & (ja >= 0) & (ib < h) & (jb < w)
        ia_, ja_, ib_, jb_ = np.clip(ia, 0, h - 1), np.clip(ja, 0, w - 1), np.clip(ib, 0, h - 1), np.clip(jb, 0, w - 1)
        la, lb = labels[ia_, ja_], labels[ib_, jb_]
        fa = np.where(other[ia_, ja_] == lb, fown[ia_, ja_], 1.0)
        fb = np.where(other[ib_, jb_] == la, fown[ib_, jb_], 1.0)
        x = (fa - 0.5) / np.maximum(fa + fb - 1.0, 1e-3)
        return np.where(ok, np.clip(x, 0.0, 1.0) - 0.5, 0.0).astype(np.float32)

    shH = shift(hi - 1, hj, hi, hj)             # + = towards the pixel below
    shV = shift(vi, vj - 1, vi, vj)             # + = towards the pixel on the right

    # directed edges: E, W (horizontal cracks), S, N (vertical cracks); the region on the LEFT owns the edge
    start = np.concatenate([hi * W1 + hj, hi * W1 + hj + 1, vi * W1 + vj, (vi + 1) * W1 + vj]).astype(np.int64)
    d = np.concatenate([np.zeros(nH, np.int8), np.full(nH, 2, np.int8), np.ones(nV, np.int8), np.full(nV, 3, np.int8)])
    left = np.concatenate([P[hi, hj + 1], P[hi + 1, hj + 1], P[vi + 1, vj + 1], P[vi + 1, vj]])
    right = np.concatenate([P[hi + 1, hj + 1], P[hi, hj + 1], P[vi + 1, vj], P[vi + 1, vj + 1]])
    ue = np.concatenate([hi * w + hj, hi * w + hj, NH + vi * W1 + vj, NH + vi * W1 + vj]).astype(np.int64)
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
                ch.frame = ch.right == 0
                ch.n0 = int(st[c0])
                ch.n1 = int(st[c1 % n]) if not closed else ch.n0
                mid = np.stack([x_[c0:c1], y_[c0:c1]], 1).astype(np.float64)
                if closed:
                    pts = mid
                else:
                    p0 = np.array([[ch.n0 % W1, ch.n0 // W1]], np.float64)
                    p1 = np.array([[ch.n1 % W1, ch.n1 // W1]], np.float64)
                    pts = np.vstack([p0, mid, p1])
                ch.pts = pts / S
                ch.prims = ch.sup = ch.good = None
                chains[k] = ch
                refs.append((k, False))
            else:
                refs.append((k, True))
        loops.append((r, refs))
    return chains, loops, W1


# --------------------------------------------------------------------------- 4. exact edge position
def refine_points(chains: dict, img: np.ndarray, reg_col: np.ndarray, sp: float, noise: float):
    """Move every border point onto the true edge.

    A pixel on an edge is a mix of the two colours, and the mix says how much of the pixel each colour
    covers. Adding that share up across the edge gives the place of the edge with no bias (the amount of
    each colour is kept). The same sum gives the true width and middle of a line thinner than two pixels."""
    imgf = np.ascontiguousarray(img, np.float32)
    k = max(1, int(round(1.0 / sp)))
    M, step = 20, 0.25                                  # the profile reaches 5 px to each side
    s = ((np.arange(2 * M + 1) - M) * step).astype(np.float32)
    tolr = 22.0 + 14.0 * noise
    todo = []
    for ch in chains.values():
        n = len(ch.pts)
        ch.good = np.ones(n, bool) if ch.frame else np.zeros(n, bool)
        if not ch.frame and n >= 5:
            todo.append(ch)
    i = 0
    while i < len(todo):
        part, tot = [], 0
        while i < len(todo) and (not part or tot + len(todo[i].pts) <= 150000):
            part.append(todo[i]); tot += len(todo[i].pts); i += 1
        Ps, Ts, CL, CR = [], [], [], []
        for ch in part:
            P = ch.pts
            n = len(P)
            idx = np.arange(n)
            if ch.closed:
                T = P[(idx + k) % n] - P[(idx - k) % n]
            else:
                T = P[np.minimum(idx + k, n - 1)] - P[np.maximum(idx - k, 0)]
            Ps.append(P); Ts.append(T)
            CL.append(np.broadcast_to(reg_col[ch.left], (n, 3)))
            CR.append(np.broadcast_to(reg_col[ch.right], (n, 3)))
        P = np.vstack(Ps)
        T = np.vstack(Ts)
        cL = np.vstack(CL).astype(np.float32)
        cR = np.vstack(CR).astype(np.float32)
        n_all = len(P)
        tn = np.hypot(T[:, 0], T[:, 1])
        tn[tn < 1e-9] = 1.0
        nR = np.stack([-T[:, 1], T[:, 0]], 1) / tn[:, None]          # points into the right-hand region
        hor = np.abs(nR[:, 0]) >= np.abs(nR[:, 1])
        ax = np.zeros_like(nR)
        ax[hor, 0] = np.sign(nR[hor, 0])
        ax[~hor, 1] = np.sign(nR[~hor, 1])
        X = (P[:, 0:1] + s[None] * ax[:, 0:1] - 0.5).astype(np.float32).ravel()
        Y = (P[:, 1:2] + s[None] * ax[:, 1:2] - 0.5).astype(np.float32).ravel()
        tot_s = len(X)
        Wm = 4096
        rows_m = -(-tot_s // Wm)
        mapx = np.zeros(rows_m * Wm, np.float32); mapx[:tot_s] = X
        mapy = np.zeros(rows_m * Wm, np.float32); mapy[:tot_s] = Y
        col = cv2.remap(imgf, mapx.reshape(rows_m, Wm), mapy.reshape(rows_m, Wm), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:tot_s].reshape(n_all, 2 * M + 1, 3)
        v = cR - cL
        vv = np.maximum((v * v).sum(1), 1e-6)
        dcol = col - cL[:, None, :]
        f = (dcol * v[:, None, :]).sum(-1) / vv[:, None]
        rr = dcol - f[..., None] * v[:, None, :]
        res = np.sqrt((rr * rr).sum(-1))
        e = np.full(n_all, np.nan)
        fc = np.clip(f, 0.0, 1.0)
        clean = {Hw: res[:, M - Hw:M + Hw + 1].max(1) <= tolr for Hw in (5, 7, 10)}
        ftol = 0.02 + 0.08 * min(noise, 2.0)
        ltol = 0.12 + 0.08 * min(noise, 2.0)
        for Hw in (10, 7, 5):                 # 1. colour A on one side, colour B on the other (widest clean view)
            lo, hi = M - Hw, M + Hw
            fw = f[:, lo:hi + 1]
            a0, a1 = fw[:, :3].mean(1), fw[:, -3:].mean(1)
            level = (np.abs(fw[:, 0] - fw[:, 2]) <= ftol) & (np.abs(fw[:, -1] - fw[:, -3]) <= ftol) \
                & (np.abs(a0) <= ltol) & (np.abs(a1 - 1.0) <= ltol)
            pure = (np.abs(a0) <= ftol) & (np.abs(a1 - 1.0) <= ftol)
            fn = np.where(level[:, None], (fw - a0[:, None]) / np.maximum(a1 - a0, 0.5)[:, None], fw)
            fn = np.clip(fn, 0.0, 1.0)
            m1 = np.isnan(e) & clean[Hw] & (level | pure)
            e = np.where(m1, s[hi] - step * (fn.sum(1) - 0.5 * (fn[:, 0] + fn[:, -1])), e)
        for Hw in (5, 7, 10):                 # 2./3. one colour is a thin feature: its amount gives the width,
            lo, hi = M - Hw, M + Hw           #       its middle gives the place (narrowest view that holds it)
            fw, sw = fc[:, lo:hi + 1], s[lo:hi + 1]
            fl, fh = fw[:, :2].mean(1), fw[:, -2:].mean(1)
            need = np.isnan(e) & clean[Hw]
            m2 = need & (fl <= 0.07) & (fh <= 0.07) & (fw.max(1) >= 0.12)
            mass = step * fw.sum(1)
            cen = step * (fw * sw[None]).sum(1) / np.maximum(mass, 1e-6)
            e = np.where(m2, cen - 0.5 * mass, e)
            g3 = 1.0 - fw
            m3 = need & ~m2 & (fl >= 0.93) & (fh >= 0.93) & (fw.min(1) <= 0.88)
            mass3 = step * g3.sum(1)
            cen3 = step * (g3 * sw[None]).sum(1) / np.maximum(mass3, 1e-6)
            e = np.where(m3, cen3 + 0.5 * mass3, e)
        for Hb in (12, 14, 16, 18, 20):       # 4. a stroke 2 - 4.5 px wide: look further, but only into the thin side
            need = np.isnan(e)
            if not need.any():
                break
            lo, hi = M - 5, M + Hb            # thin feature on the right-hand side
            fw, sw = fc[:, lo:hi + 1], s[lo:hi + 1]
            m2 = need & (res[:, lo:hi + 1].max(1) <= tolr) & (fw[:, :2].mean(1) <= 0.07) & (fw[:, -2:].mean(1) <= 0.07)                 & (fw.max(1) >= 0.9) & (((fw[:, 1:] >= 0.25) & (fw[:, :-1] < 0.25)).sum(1) == 1)
            mass = step * fw.sum(1)
            cen = step * (fw * sw[None]).sum(1) / np.maximum(mass, 1e-6)
            e = np.where(m2, cen - 0.5 * mass, e)
            lo, hi = M - Hb, M + 5            # thin feature on the left-hand side
            fw, sw = fc[:, lo:hi + 1], s[lo:hi + 1]
            g3 = 1.0 - fw
            m3 = np.isnan(e) & (res[:, lo:hi + 1].max(1) <= tolr) & (fw[:, :2].mean(1) >= 0.93) & (fw[:, -2:].mean(1) >= 0.93)                 & (fw.min(1) <= 0.1) & (((g3[:, 1:] >= 0.25) & (g3[:, :-1] < 0.25)).sum(1) == 1)
            mass3 = step * g3.sum(1)
            cen3 = step * (g3 * sw[None]).sum(1) / np.maximum(mass3, 1e-6)
            e = np.where(m3, cen3 + 0.5 * mass3, e)
        ok = np.isfinite(e) & (np.abs(e) <= 1.0)
        delta = np.where(ok, np.nan_to_num(e) * (ax * nR).sum(1), 0.0)
        Pn = P + delta[:, None] * nR
        o = 0
        for ch in part:
            n = len(ch.pts)
            g, newp = ok[o:o + n].copy(), Pn[o:o + n].copy()
            if not ch.closed:
                m = min(max(1, int(round(1.5 / sp))), n // 3)
                g[:m] = False
                g[n - m:] = False
                newp[0], newp[-1] = ch.pts[0], ch.pts[-1]
            ch.pts, ch.good = newp, g
            o += n


# --------------------------------------------------------------------------- 5. primitives
# ('L', p0, p1) | ('A', p0, p1, centre, r, sweep) | ('C', p0, c1, c2, p1) | ('O', centre, r) | ('E', centre, a, b, angle)
# sweep > 0 = clockwise on screen (y points down)
def _unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _bez_sub(c, ta, tb):
    """The same cubic curve between parameters ta and tb (they may lie outside 0..1: the curve runs on)."""
    def bl(a, b, d):
        q = [c[i] + a * (c[i + 1] - c[i]) for i in range(3)]
        r = [q[i] + b * (q[i + 1] - q[i]) for i in range(2)]
        return r[0] + d * (r[1] - r[0])
    return np.array([bl(ta, ta, ta), bl(ta, ta, tb), bl(ta, tb, tb), bl(tb, tb, tb)])


def _bez(c: np.ndarray, t: np.ndarray) -> np.ndarray:
    mt = 1 - t
    return ((mt ** 3)[:, None] * c[0] + (3 * mt * mt * t)[:, None] * c[1]
            + (3 * mt * t * t)[:, None] * c[2] + (t ** 3)[:, None] * c[3])


def p_start(p):
    return p[1]


def p_end(p):
    return p[2] if p[0] != "C" else p[4]


def p_length(p) -> float:
    if p[0] == "L":
        return float(np.linalg.norm(p[2] - p[1]))
    if p[0] == "A":
        return float(p[4] * abs(p[5]))
    q = _bez(np.array(p[1:5]), np.linspace(0, 1, 9))
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def p_reverse(p):
    if p[0] == "L":
        return ("L", p[2], p[1])
    if p[0] == "A":
        return ("A", p[2], p[1], p[3], p[4], -p[5])
    if p[0] == "C":
        return ("C", p[4], p[3], p[2], p[1])
    return p


def _arc_between(v0, v1, c, r, hint):
    """Arc of circle (c, r) from v0 to v1, turning the way of `hint`, with the sweep closest to it."""
    a0 = math.atan2(v0[1] - c[1], v0[0] - c[0])
    a1 = math.atan2(v1[1] - c[1], v1[0] - c[0])
    sg = 1.0 if hint >= 0 else -1.0
    sw = ((a1 - a0) * sg) % (2 * math.pi)
    want = abs(hint)
    if sw - want > math.pi:
        sw -= 2 * math.pi
    elif want - sw > math.pi:
        sw += 2 * math.pi
    if sw <= 1e-7:
        return ("L", v0, v1)
    return ("A", v0, v1, c, r, sg * sw)


def p_set_start(p, v):
    if p[0] == "L":
        return ("L", v, p[2])
    if p[0] == "A":
        return _arc_between(v, p[2], p[3], p[4], p[5])
    return ("C", v, p[2] + (v - p[1]), p[3], p[4])


def p_set_end(p, v):
    if p[0] == "L":
        return ("L", p[1], v)
    if p[0] == "A":
        return _arc_between(p[1], v, p[3], p[4], p[5])
    return ("C", p[1], p[2], p[3] + (v - p[4]), v)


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
        if dl > abs(da):                                    # outside the arc: the nearer end
            dl = abs(da) if dl - abs(da) < 2 * math.pi - dl else 0.0
        a = a0 + sg * dl
        return (dl / abs(da) if abs(da) > 1e-12 else 0.0), c + r * np.array([math.cos(a), math.sin(a)])
    cc = np.array(p[1:5])
    if _FF.HAVE:
        t, x, y = _FF.cubic_closest(np.ascontiguousarray(cc, np.float64), float(v[0]), float(v[1]))
        return float(t), np.array([x, y])
    ts = np.linspace(0, 1, 65)
    pts = _bez(cc, ts)
    i = int(((pts - v) ** 2).sum(1).argmin())
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, 64)]
    for _ in range(3):
        ts = np.linspace(lo, hi, 17)
        pts = _bez(cc, ts)
        i = int(((pts - v) ** 2).sum(1).argmin())
        lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, 16)]
    return float(ts[i]), pts[i]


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


def _x_ll(a0, da, b0, db):
    cr = da[0] * db[1] - da[1] * db[0]
    if abs(cr) < 1e-9:
        return None
    t = ((b0[0] - a0[0]) * db[1] - (b0[1] - a0[1]) * db[0]) / cr
    return a0 + t * da


def _x_lc(a0, da, c, r, near):
    foot = a0 + float((c - a0) @ da) * da
    d2 = r * r - float((c - foot) @ (c - foot))
    if d2 <= 0:
        return foot
    hl = math.sqrt(d2)
    p1, p2 = foot + hl * da, foot - hl * da
    return p1 if np.linalg.norm(p1 - near) <= np.linalg.norm(p2 - near) else p2


def _x_cc(c1, r1, c2, r2, near):
    dv = c2 - c1
    dd = float(np.linalg.norm(dv))
    if dd < 1e-9:
        return None
    a = (r1 * r1 - r2 * r2 + dd * dd) / (2 * dd)
    h2 = r1 * r1 - a * a
    base = c1 + a * dv / dd
    if h2 <= 0:
        return base
    off = math.sqrt(h2) * np.array([-dv[1], dv[0]]) / dd
    p1, p2 = base + off, base - off
    return p1 if np.linalg.norm(p1 - near) <= np.linalg.norm(p2 - near) else p2


def _carrier_point(p, v):
    """Closest point to v on the endless line / full circle the primitive lies on (curves: on the curve)."""
    if p[0] == "L":
        d = _unit(p[2] - p[1])
        return p[1] + float((v - p[1]) @ d) * d
    if p[0] == "A":
        d = v - p[3]
        nd = float(np.linalg.norm(d))
        return p[3] + (p[4] / nd) * d if nd > 1e-9 else p[1]
    return p_point_param(p, v)[1]


def p_intersect(p, q, near):
    """Where the endless versions of two primitives cross, closest to `near` (None if they never do)."""
    kp, kq = p[0], q[0]
    if kp == "L" and kq == "L":
        return _x_ll(p[1], _unit(p[2] - p[1]), q[1], _unit(q[2] - q[1]))
    if kp == "L" and kq == "A":
        return _x_lc(p[1], _unit(p[2] - p[1]), q[3], q[4], near)
    if kp == "A" and kq == "L":
        return _x_lc(q[1], _unit(q[2] - q[1]), p[3], p[4], near)
    if kp == "A" and kq == "A":
        return _x_cc(p[3], p[4], q[3], q[4], near)
    v = near
    for _ in range(10):
        v = _carrier_point(q, _carrier_point(p, v))
    return v


def _f(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def p_svg(p) -> str:
    if p[0] == "L":
        return f"L{_f(p[2][0])} {_f(p[2][1])}"
    if p[0] == "A":
        r, da = p[4], p[5]
        if abs(da) > 1.97 * math.pi:                          # a full turn needs two half arcs
            a0 = math.atan2(p[1][1] - p[3][1], p[1][0] - p[3][0]) + da / 2
            m = p[3] + r * np.array([math.cos(a0), math.sin(a0)])
            fl = 1 if da > 0 else 0
            return (f"A{_f(r)} {_f(r)} 0 0 {fl} {_f(m[0])} {_f(m[1])}"
                    f"A{_f(r)} {_f(r)} 0 0 {fl} {_f(p[2][0])} {_f(p[2][1])}")
        return f"A{_f(r)} {_f(r)} 0 {1 if abs(da) > math.pi else 0} {1 if da > 0 else 0} {_f(p[2][0])} {_f(p[2][1])}"
    return f"C{_f(p[2][0])} {_f(p[2][1])} {_f(p[3][0])} {_f(p[3][1])} {_f(p[4][0])} {_f(p[4][1])}"


# --------------------------------------------------------------------------- 6. fitting
class Tol:
    def __init__(self, k: float = 1.0, smooth: float = 0.0):
        self.line, self.arc, self.cubic = 0.10 * k, 0.12 * k, 0.16 * k
        self.smooth = smooth                  # noisy picture: half length (px) over which point scatter is averaged


_PAR = threading.Lock()                       # one parallel machine-code call at a time
_TL = threading.local()                       # .rough: how far a point that could not be measured may lie off (px)


def _rough(tol):
    return max(3.0 * tol, getattr(_TL, "rough", 0.0))


def _smooth_run(P, G, hw, wrap=False):
    """Noisy picture (JPEG): average the scatter of the measured points along a smooth run.
    A curve of 2nd degree is laid through every window, so straight stays straight and round stays round;
    where the line bends too tightly for the long window a short one is used."""
    n = len(P)
    if hw < 2 or n < 2 * hw + 3 or int(G.sum()) < max(4, 0.5 * n):
        return P
    from scipy.signal import savgol_filter
    Q = P.copy()
    if not G.all():                                           # points that were not measured: between their neighbours
        idx = np.arange(n)
        gi = idx[G]
        if wrap:
            Q[:, 0] = np.interp(idx, gi, P[G, 0], period=n)
            Q[:, 1] = np.interp(idx, gi, P[G, 1], period=n)
        else:
            Q[:, 0] = np.interp(idx, gi, P[G, 0])
            Q[:, 1] = np.interp(idx, gi, P[G, 1])
    mode = "wrap" if wrap else "interp"
    A = savgol_filter(Q, 2 * hw + 1, 2, axis=0, mode=mode)
    hs = max(2, hw // 3)
    if hs >= hw:
        return A
    B = savgol_filter(Q, 2 * hs + 1, 2, axis=0, mode=mode)
    d = np.linalg.norm(A - B, axis=1)
    d = np.convolve(np.r_[d[-hs:], d, d[:hs]] if wrap else np.pad(d, hs, mode="edge"), np.ones(2 * hs + 1) / (2 * hs + 1), "valid")
    wgt = np.clip((d - 0.10) / 0.12, 0.0, 1.0)[:, None]
    return A * (1.0 - wgt) + B * wgt


def _fit1(pts, t0, t1, eps=0.0, iters=12, mu=0.08):
    """One cubic curve from pts[0] to pts[-1] (see _fit1_py). Runs as machine code when Numba is there."""
    if not _FF.HAVE:
        return _fit1_py(pts, t0, t1, eps, iters, mu)
    h0, h1 = t0 is not None, t1 is not None
    c, e = _FF.fit1(np.ascontiguousarray(pts, np.float64),
                    h0, float(t0[0]) if h0 else 0.0, float(t0[1]) if h0 else 0.0,
                    h1, float(t1[0]) if h1 else 0.0, float(t1[1]) if h1 else 0.0,
                    float(eps), int(iters), float(mu))
    return c, float(e)


def _fit1_py(pts, t0, t1, eps=0.0, iters=12, mu=0.08):
    """One cubic curve from pts[0] to pts[-1]. t0 / t1 = the direction it must leave / arrive with
    (t1 points back into the curve), or None = free. -> (4 control points, largest miss).
    The points may slide along the curve while it is fitted (only the sideways miss counts), which
    finds the true curve in a few rounds. eps > 0: stop as soon as the answer (fits / does not fit) is clear."""
    n = len(pts)
    p0, p3 = pts[0], pts[-1]
    chord = float(np.linalg.norm(p3 - p0))
    a_ = t0 if t0 is not None else _unit(p3 - p0)
    b_ = t1 if t1 is not None else _unit(p0 - p3)
    simple = np.array([p0, p0 + a_ * chord / 3, p3 + b_ * chord / 3, p3])
    if n < 3:
        return simple, 0.0
    cap = 72 if eps > 0 else 160
    if n > cap:
        pts = pts[np.unique(np.linspace(0, n - 1, cap).round().astype(int))]
        n = len(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-9:
        return simple, 0.0
    u = np.r_[0.0, np.cumsum(seg)] / total
    T = np.gradient(pts, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    Nn = np.stack([-T[:, 1], T[:, 0]], 1)
    cols = []                                               # unknowns: (row of the control polygon, direction)
    base = np.array([p0, p0, p3, p3], np.float64)
    if t0 is None:
        cols += [(1, np.array([1.0, 0.0])), (1, np.array([0.0, 1.0]))]
    else:
        cols += [(1, np.asarray(t0, np.float64))]
    if t1 is None:
        cols += [(2, np.array([1.0, 0.0])), (2, np.array([0.0, 1.0]))]
    else:
        cols += [(2, np.asarray(t1, np.float64))]
    m = len(cols)
    best_c, best_e = simple, float(np.sqrt(((_bez(simple, u) - pts) ** 2).sum(1).max()))
    w_t = 1.0                                               # first round: plain fit (points pinned)
    stall = 0
    for it in range(iters):
        mt = 1 - u
        b = [mt ** 3, 3 * u * mt * mt, 3 * u * u * mt, u ** 3]
        r0 = (b[0] + b[1])[:, None] * p0 + (b[2] + b[3])[:, None] * p3 - pts
        An = np.empty((n, m))
        At = np.empty((n, m))
        for j, (row, d) in enumerate(cols):
            An[:, j] = b[row] * (Nn @ d)
            At[:, j] = b[row] * (T @ d)
        rn, rt = (Nn * r0).sum(1), (T * r0).sum(1)
        M = An.T @ An + w_t * (At.T @ At)
        rhs = -(An.T @ rn + w_t * (At.T @ rt))
        try:
            x = np.linalg.solve(M + 1e-12 * np.eye(m), rhs)
        except np.linalg.LinAlgError:
            break
        c = base.copy()
        for j, (row, d) in enumerate(cols):
            c[row] = c[row] + x[j] * d
        if not np.all(np.isfinite(c)):
            break
        okc = not ((t0 is not None and x[0] < 0.01 * total) or (t1 is not None and x[-1] < 0.01 * total)
                   or np.linalg.norm(c[1] - p0) > 2.5 * total or np.linalg.norm(c[2] - p3) > 2.5 * total)
        d1 = 3 * (c[1:] - c[:-1])
        d2 = 2 * (d1[1:] - d1[:-1])
        for _ in range(2):                                  # slide every point to the nearest place on the curve
            mt = 1 - u
            B = _bez(c, u)
            B1 = (mt * mt)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u * u)[:, None] * d1[2]
            B2 = mt[:, None] * d2[0] + u[:, None] * d2[1]
            num = ((B - pts) * B1).sum(1)
            den = (B1 * B1).sum(1) + ((B - pts) * B2).sum(1)
            u = np.clip(u - num / np.where(np.abs(den) < 1e-12, 1.0, den), 0, 1)
            u[0], u[-1] = 0.0, 1.0
            u = np.maximum.accumulate(u)
        mt = 1 - u
        B = _bez(c, u)
        B1 = (mt * mt)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u * u)[:, None] * d1[2]
        e = float(np.sqrt(((B - pts) ** 2).sum(1).max()))
        if okc and float((B1 * T).sum(1).min()) >= 0:       # usable: does not run backwards or loop
            if e < best_e - 1e-4:
                stall = 0
            else:
                stall += 1
            if e < best_e:
                best_c, best_e = c, e
        else:
            stall += 1
        if eps > 0 and (best_e <= eps or (it >= 3 and e > 12 * eps)):
            break
        if stall >= 2 and it >= 3:
            break
        w_t = mu
    return best_c, best_e


def fit_cubics(pts: np.ndarray, t0, t1, eps: float, count_only: bool = False):
    """The fewest cubic curves that stay within eps of the points.
    1. each piece runs as far as it can (its ends free): that gives the fewest pieces;
    2. where two pieces meet they get ONE shared direction (no kink) and are fitted again with it.
    t0 / t1 = fixed directions at the two ends, or None. -> [(curve, first point index, last point index)]"""
    n = len(pts)
    if n < 2:
        return 0 if count_only else []

    def fit(a, b, ta, tb, e_=eps):
        return _fit1(pts[a:b + 1], ta, tb, e_)

    brk = [0]
    i, last = 0, 24
    while i < n - 1 and len(brk) < 500:
        ts = t0 if i == 0 else None
        if n - 1 - i < 4 or fit(i, n - 1, ts, t1)[1] <= eps:
            break
        lo, hi = None, None
        stepn = max(4, min(last, n - 2 - i))
        j = min(i + stepn, n - 2)
        while True:
            if fit(i, j, ts, None)[1] > eps:
                hi = j
                break
            lo = j
            if j >= n - 2:
                break
            stepn *= 2
            j = min(i + stepn, n - 2)
        if lo is None:                                        # the first try was too long: halve it
            b = hi
            while b - i > 4:
                mid = i + (b - i) // 2
                if fit(i, mid, ts, None)[1] <= eps:
                    lo = mid
                    break
                b = mid
            hi = b if lo is not None else None
        if lo is None:
            if ts is not None:                                # the fixed direction cannot be kept here
                t0 = None
                continue
            lo = min(i + 4, n - 2)
        elif hi is not None:
            a, b = lo, hi
            while b - a > max(1, (a - i) // 16):
                mid = (a + b) // 2
                if fit(i, mid, ts, None)[1] <= eps:
                    a = mid
                else:
                    b = mid
            lo = a
        if n - 1 - lo < max(3, 0.12 * (n - 1 - i)) and lo - i > 10:      # do not leave a stub at the end
            lo = i + int(0.6 * (n - 1 - i))
        brk.append(lo)
        last = lo - i
        i = lo
    brk.append(n - 1)
    K = len(brk) - 1
    if count_only:
        return K
    free = [fit(brk[k], brk[k + 1], t0 if k == 0 else None, t1 if k == K - 1 else None, 0.0)[0] for k in range(K)]
    if K == 1:
        c = free[0]
        return [(("C", c[0], c[1], c[2], c[3]), 0, n - 1)]

    def tan_of(c, t):
        d1 = 3 * (c[1:] - c[:-1])
        v = (1 - t) ** 2 * d1[0] + 2 * (1 - t) * t * d1[1] + t * t * d1[2]
        return _unit(v) if float(np.linalg.norm(v)) > 1e-9 else _unit(c[3] - c[0])

    dirs = [_unit(tan_of(free[k - 1], 1.0) + tan_of(free[k], 0.0)) for k in range(1, K)]
    out = []

    def emit(a, b, ta, tb, cf, depth):
        c, e = fit(a, b, ta, tb, 0.0)
        if e > 1.6 * eps and b - a >= 12 and depth < 2:       # the shared directions cost too much: one more piece
            mid = (a + b) // 2
            tm = tan_of(cf, p_point_param(("C", cf[0], cf[1], cf[2], cf[3]), pts[mid])[0])
            emit(a, mid, ta, -tm, fit(a, mid, None, None, 0.0)[0], depth + 1)
            emit(mid, b, tm, tb, fit(mid, b, None, None, 0.0)[0], depth + 1)
            return
        out.append((("C", c[0], c[1], c[2], c[3]), a, b))

    for k in range(K):
        emit(brk[k], brk[k + 1], t0 if k == 0 else dirs[k - 1], t1 if k == K - 1 else -dirs[k], free[k], 0)
    return out


def _use(g, n):
    """Fit on the exactly measured points when there are enough of them."""
    return g is not None and int(g.sum()) >= max(4, 0.5 * n)


_NOG = np.zeros(0, np.bool_)


def _f8(a):
    return np.ascontiguousarray(a, np.float64)


def _b1(g):
    return _NOG if g is None else np.ascontiguousarray(g, np.bool_)


def _ok(dev, g, tol):
    if not _FF.HAVE or len(dev) == 0:
        return _ok_py(dev, g, tol)
    return bool(_FF.ok(_f8(dev), _b1(g), g is not None, float(tol), float(_rough(tol))))


def _ok_py(dev, g, tol):
    """Exactly measured points must lie within tol (a few strays up to 3 tol); points that could not be
    measured only roughly."""
    if _use(g, len(dev)):
        d = dev[g]
        if float(d.max()) > 3.0 * tol:
            return False
        if not g.all() and float(dev[~g].max()) > _rough(tol):
            return False
        return float(d.max()) <= tol or (len(d) >= 50 and float(np.partition(d, int(0.98 * len(d)))[int(0.98 * len(d))]) <= tol)
    if float(dev.max()) > _rough(tol):
        return False
    return float(dev.max()) <= (tol if g is None else 2.2 * tol)


def _line_fit(Q, g=None):
    if not _FF.HAVE or len(Q) == 0:
        return _line_fit_py(Q, g)
    cx, cy, vx, vy, dev = _FF.line_fit(_f8(Q), _b1(g), g is not None)
    return np.array([cx, cy]), np.array([vx, vy]), dev


def _line_fit_py(Q, g=None):
    """-> point on the line, direction, distance of every point"""
    F = Q[g] if _use(g, len(Q)) else Q
    c = F.mean(0)
    d = F - c
    sxx, syy, sxy = float((d[:, 0] ** 2).sum()), float((d[:, 1] ** 2).sum()), float((d[:, 0] * d[:, 1]).sum())
    th = 0.5 * math.atan2(2 * sxy, sxx - syy)
    dv = np.array([math.cos(th), math.sin(th)])
    if (Q[-1] - Q[0]) @ dv < 0:
        dv = -dv
    return c, dv, np.abs((Q[:, 0] - c[0]) * -dv[1] + (Q[:, 1] - c[1]) * dv[0])


def _circle_fit(Q, g=None):
    if not _FF.HAVE or len(Q) == 0:
        return _circle_fit_py(Q, g)
    found, cx, cy, r, dev = _FF.circle_fit(_f8(Q), _b1(g), g is not None)
    return (np.array([cx, cy]), float(r), dev) if found else None


def _circle_fit_py(Q, g=None):
    """-> centre, radius, distance of every point (None if the points do not bend)"""
    F = Q[g] if _use(g, len(Q)) else Q
    x, y = F[:, 0], F[:, 1]
    xm, ym = x.mean(), y.mean()
    u, v = x - xm, y - ym
    suu, svv, suv = (u * u).sum(), (v * v).sum(), (u * v).sum()
    det = suu * svv - suv * suv
    if abs(det) < 1e-9 * max(suu * svv, 1e-9):
        return None
    b0 = 0.5 * ((u ** 3).sum() + (u * v * v).sum())
    b1 = 0.5 * ((v ** 3).sum() + (v * u * u).sum())
    uc, vc = (b0 * svv - b1 * suv) / det, (b1 * suu - b0 * suv) / det
    r = math.sqrt(uc * uc + vc * vc + (suu + svv) / len(F))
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
        if not math.isfinite(r) or r <= 0 or r > 1e5:
            return None
    return np.array([cx, cy]), float(r), np.abs(np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - r)


def _ellipse_fit(P: np.ndarray, g, eps: float):
    if len(P) < 12:
        return None
    F = P[g] if _use(g, len(P)) else P
    try:
        (cx, cy), (d1, d2), ang = cv2.fitEllipseDirect(F.astype(np.float32))
    except cv2.error:
        return None
    a, b = d1 / 2, d2 / 2
    if not (math.isfinite(a) and math.isfinite(b)) or min(a, b) < 1.0 or min(a, b) / max(a, b) < 0.12:
        return None
    th = math.radians(ang)
    ct, st = math.cos(th), math.sin(th)
    x, y = P[:, 0] - cx, P[:, 1] - cy
    xr, yr = x * ct + y * st, -x * st + y * ct
    Fv = (xr / a) ** 2 + (yr / b) ** 2 - 1
    gr = 2 * np.sqrt((xr / a ** 2) ** 2 + (yr / b ** 2) ** 2)
    if not _ok(np.abs(Fv / np.maximum(gr, 1e-9)), g, eps):
        return None
    return ("E", np.array([cx, cy]), float(a), float(b), float(ang))


def _arclen(Q):
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) if len(Q) > 1 else 0.0


def _reach(n, s, test, min_n):
    """Largest e < n so that test(s, e) holds (gallop + bisect)."""
    lo = s + min_n
    if lo >= n or not test(s, lo):
        return s
    stepn = min_n
    hi = lo
    while True:
        nx = min(hi + stepn, n - 1)
        if nx == hi:
            return hi
        if test(s, nx):
            hi = nx
            stepn *= 2
        else:
            bad = nx
            break
    while bad - hi > 1:
        m = (hi + bad) // 2
        if test(s, m):
            hi = m
        else:
            bad = m
    return hi


def _gss(f, lo, hi, it=30):
    g = 0.6180339887498949
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(it):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def find_corners(P: np.ndarray, closed: bool, sp: float, min_deg: float = 30.0):
    """Sharp corners: the turn is as big at a small scale as at twice that scale (a round bend is not).
    -> (indices, turn in degrees)."""
    n = len(P)
    k1 = max(3, int(round(1.4 / sp)))
    k2 = 2 * k1
    if n < 2 * k1 + 1:
        return np.zeros(0, np.int64), np.zeros(0)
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
    if not closed:                                # the last pixels before a junction are a mix of three colours
        m = min(max(k1, int(round(2.5 / sp))), n // 3)
        cand[:m] = False
        cand[n - m:] = False
    out = []
    for i in np.flatnonzero(cand):
        w = (np.arange(i - k1, i + k1 + 1) % n) if closed else np.arange(max(i - k1, 0), min(i + k1 + 1, n))
        if t1[i] >= t1[w].max() - 1e-9 and (not out or (i - out[-1]) > k1):
            out.append(int(i))
    if closed and len(out) > 1 and (out[0] + n - out[-1]) <= k1:
        out.pop()
    out = np.asarray(out, np.int64)
    return out, np.maximum(t1[out], t2[out]) if len(out) else np.zeros(0)


def _trim_of(turn_deg: float) -> float:
    """How far from a corner the pixels round it off (a sharper corner is rounded over a longer stretch)."""
    alpha = math.radians(max(180.0 - turn_deg, 6.0) / 2)
    return float(min(max(0.75 + 0.25 / math.tan(alpha), 1.0), 3.0))


def _line_runs(seg, gs, cum, ia, ib, tl, sp):
    """Truly straight stretches inside a smooth run of points: [[first, last, point, direction]], in order."""
    n = len(seg)
    min_n = max(4, int(round(1.5 / sp)))
    stepn = max(1, int(round(1.0 / sp)))
    Lmin = 4.0
    if _FF.HAVE:
        cands = [(int(s), int(e)) for s, e in _FF.line_cands(_f8(seg), _b1(gs), _f8(cum), int(ia), int(ib), min_n, stepn,
                                                              Lmin, float(tl), float(_rough(tl)))]
    else:
        ok = lambda a, b: _ok(_line_fit(seg[a:b + 1], gs[a:b + 1])[2], gs[a:b + 1], tl)
        cands = []
        s = ia
        while s < ib - min_n:
            e = _reach(ib + 1, s, ok, min_n)
            if e > s and cum[e] - cum[s] >= Lmin:
                cands.append((s, e))
                s = e
            else:
                s += stepn
    runs = []
    for s, e in cands:
        m = max(1, (e - s) // 7)
        inner, gi = seg[s + m:e - m + 1], gs[s + m:e - m + 1]
        c, dv, _ = _line_fit(inner, gi)
        nrm = np.array([-dv[1], dv[0]])
        ii = inner[gi] if _use(gi, len(inner)) else inner
        if len(ii) >= 6:                                      # a chord of a gentle curve is not a line
            u = (ii - c) @ dv
            g = float(np.polyfit(u / max(float(np.abs(u).max()), 1e-6), (ii - c) @ nrm, 2)[0])
            if abs(g) > max(0.03, 0.4 * tl):
                continue
        dist = np.abs((seg - c) @ nrm)
        mid = (s + e) // 2
        bad = np.flatnonzero(((dist > tl) & gs) | (dist > _rough(tl)))
        lo_b, hi_b = bad[bad < mid], bad[bad > mid]
        lo = int(lo_b.max()) + 1 if len(lo_b) else 0
        hi = int(hi_b.min()) - 1 if len(hi_b) else n - 1
        if cum[hi] - cum[lo] < Lmin:
            continue
        cut = int(0.15 * (hi - lo))                           # the middle of a true line is dead straight;
        mi, mg = seg[lo + cut:hi - cut + 1], gs[lo + cut:hi - cut + 1]      # a gentle curve bends there too
        mm = mi[mg] if _use(mg, len(mi)) else mi
        if len(mm) >= 8:
            c2, dv2, _ = _line_fit(mm)
            u = (mm - c2) @ dv2
            g2 = float(np.polyfit(u / max(float(np.abs(u).max()), 1e-6), (mm - c2) @ np.array([-dv2[1], dv2[0]]), 2)[0])
            if abs(g2) > max(0.03, 0.3 * tl):
                continue
        runs.append([lo, hi, c, dv])
    out = []
    for r in runs:
        if out:
            p = out[-1]
            if r[0] <= p[1] + stepn:                          # touching or overlapping
                cr = abs(float(p[3][0] * r[3][1] - p[3][1] * r[3][0]))
                gg = gs[p[0]:r[1] + 1]
                c2, dv2, dev2 = _line_fit(seg[p[0]:r[1] + 1], gg)
                if cr < math.sin(math.radians(1.5)) and _ok(dev2, gg, 1.3 * tl):
                    out[-1] = [p[0], r[1], c2, dv2]
                    continue
                if r[0] < p[1]:
                    mid = (r[0] + p[1]) // 2
                    p[1] = mid
                    r[0] = mid
        if r[1] - r[0] >= 2:
            out.append(r)
    return out


def _fillet(g1, g2, pts, gp, c0, r0, ta):
    """Arc between two lines that touches both exactly (a rounded corner). None if the data says otherwise."""
    (a1, d1), (a2, d2) = g1, g2
    n1, n2 = np.array([-d1[1], d1[0]]), np.array([-d2[1], d2[0]])
    o1, o2 = float(n1 @ a1), float(n2 @ a2)
    s1, s2 = float(n1 @ c0) - o1, float(n2 @ c0) - o2
    lim = max(0.35, 0.06 * r0)
    if abs(abs(s1) - r0) > lim or abs(abs(s2) - r0) > lim:
        return None
    sg1, sg2 = (1.0 if s1 >= 0 else -1.0), (1.0 if s2 >= 0 else -1.0)
    F = pts[gp] if _use(gp, len(pts)) else pts

    def err(c, r, X=F):
        return np.abs(np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]) - r)

    cr = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cr) > 0.08:
        Ninv = np.linalg.inv(np.array([n1, n2]))
        ca, cb = Ninv @ np.array([o1, o2]), Ninv @ np.array([sg1, sg2])
        r = _gss(lambda rr: float((err(ca + rr * cb, rr) ** 2).sum()), 0.5 * r0, 1.8 * r0)
        c = ca + r * cb
    else:                                                     # parallel lines: half their distance apart
        r = 0.5 * (abs(s1) + abs(s2))
        base = c0 + (sg1 * r - s1) * n1
        t = _gss(lambda tt: float((err(base + tt * d1, r) ** 2).sum()), -max(r0, 1.0), max(r0, 1.0))
        c = base + t * d1
    if r < 0.5 or not _ok(err(c, r, pts), gp, 1.5 * ta):
        return None
    return (c, float(r))


def _gap(seg, gs, i0, i1, ta):
    pts, gp = seg[i0:i1 + 1], gs[i0:i1 + 1]
    if len(pts) >= 5:
        f = _circle_fit(pts, gp)
        if f is not None and _ok(f[2], gp, ta) and f[1] >= 0.6 and _arclen(pts) / f[1] >= math.radians(12):
            return ["A", i0, i1, (f[0], f[1])]
    return ["F", i0, i1, None]


def _arc_runs(seg, gs, cum, ia, ib, ta, sp, lines):
    """Round ends (of a thick stroke) and tight round bends inside a smooth run: true circle arcs.
    -> [[first, last, centre, radius]]"""
    n = len(seg)
    k = max(2, int(round(1.5 / sp)))
    if ib - ia < 3 * k:
        return []
    free = np.zeros(n, bool)
    free[ia:ib + 1] = True
    for lo, hi, _, _ in lines:
        free[lo:hi + 1] = False
    idx = np.arange(n)
    a, b = seg[np.maximum(idx - k, 0)], seg[np.minimum(idx + k, n - 1)]
    v1, v2 = seg - a, b - seg
    turn = np.abs(np.degrees(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
    turn[~free] = 0.0
    turn[:k] = 0.0
    turn[n - k:] = 0.0
    stepn = max(1, int(round(0.5 / sp)))

    def fit(lo, hi):
        f = _circle_fit(seg[lo:hi + 1], gs[lo:hi + 1])
        if f is None or not (1.0 <= f[1] <= 30.0) or not _ok(f[2], gs[lo:hi + 1], ta):
            return None
        return f

    out = []
    for _ in range(12):
        i = int(turn.argmax())
        if turn[i] < 12.0:                                    # 12 degrees over 1.5 px: radius below 7 px
            break
        lo, hi = max(i - k, ia), min(i + k, ib)
        f = fit(lo, hi)
        if f is None:
            turn[max(i - stepn, 0):i + stepn + 1] = 0.0
            continue
        while True:
            moved = False
            if hi + stepn <= ib and free[hi + stepn]:
                g = fit(lo, hi + stepn)
                if g is not None:
                    hi, f, moved = hi + stepn, g, True
            if lo - stepn >= ia and free[lo - stepn]:
                g = fit(lo - stepn, hi)
                if g is not None:
                    lo, f, moved = lo - stepn, g, True
            if not moved:
                break
        turn[max(lo - k, 0):hi + k + 1] = 0.0
        if (cum[hi] - cum[lo]) / f[1] >= math.radians(80) and cum[hi] - cum[lo] >= 2.5:
            out.append([lo, hi, f[0], f[1]])
            free[lo:hi + 1] = False
    return sorted(out, key=lambda r: r[0])


def _n_cubics(seg, gs, i0, i1, eps, sp):
    """How many cubic curves this stretch of points needs."""
    k = max(1, int(round(1.0 / sp)))
    if i1 - i0 > 6 * k:                                       # not the pixels right at its ends
        i0, i1 = i0 + k, i1 - k
    pts, g = seg[i0:i1 + 1], gs[i0:i1 + 1]
    if _use(g, len(pts)):
        pts = pts[g]
    pts = pts[::max(1, int(round(0.4 / sp)))]
    return max(1, fit_cubics(pts, None, None, eps, count_only=True)) if len(pts) >= 2 else 1


def analyse_section(Q, G, a, b, tr0, tr1, tol, sp, soft0=False, soft1=False):
    """One smooth run of points Q[a..b] (no corner inside) -> elements [kind, first, last, geometry]:
    'L' exact line (point, direction), 'A' exact arc (centre, radius), 'F' free curve.
    soft0 / soft1: that end is a junction, where the last few pixels are a mix of three colours."""
    seg, gs = Q[a:b + 1], G[a:b + 1]
    n = len(seg)
    if n < 2:
        return []
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    total = float(cum[-1])
    if n < 5 or total < 1.5:
        return [["L", a, b, (seg[0], _unit(seg[-1] - seg[0]))]]
    t0, t1 = tr0, tr1
    if t0 + t1 > 0 and total < 2.5 * (t0 + t1):
        sc = total / (2.5 * (t0 + t1))
        t0, t1 = t0 * sc, t1 * sc
    ia = int(np.searchsorted(cum, t0))
    ib = int(np.searchsorted(cum, total - t1, side="right")) - 1
    if ib - ia < 3:
        ia, ib = 0, n - 1
    core, gc = seg[ia:ib + 1], gs[ia:ib + 1]
    tl, ta = tol.line, tol.arc
    c, dv, dev = _line_fit(core, gc)
    if _ok(dev, gc, tl):
        return [["L", a, b, (c, dv)]]
    f = _circle_fit(core, gc)
    if f is not None and _ok(f[2], gc, ta) and f[1] >= 0.6:
        if total * total / (8 * f[1]) < 0.75 * tl:            # so flat that it is a straight line
            return [["L", a, b, (c, dv)]]
        return [["A", a, b, (f[0], f[1])]]
    lines = _line_runs(seg, gs, cum, ia, ib, tl, sp)
    runs = [["L", lo, hi, (c, dv)] for lo, hi, c, dv in lines]
    runs += [["A", lo, hi, (c, r)] for lo, hi, c, r in _arc_runs(seg, gs, cum, ia, ib, ta, sp, lines)]
    runs.sort(key=lambda r: r[1])
    els = []
    pos = 0
    for kind, s, e, geo in runs:
        s = max(s, pos)
        if e - s < 2:
            continue
        lim = (t0 + 1.0) if not els else 1.2
        glen = cum[s] - cum[pos]
        if not els and soft0 and kind == "L" and glen < 6.0 and gs[pos:s + 1].mean() < 0.6:
            lim = 6.0
        if glen > lim:
            els.append(_gap(seg, gs, pos, s, ta))
        else:
            s = pos
        els.append([kind, s, e, geo])
        pos = e
    if not els:
        return [["F", a, b, None]]
    glen = total - cum[pos]
    if glen > t1 + 1.0 and not (soft1 and els[-1][0] == "L" and glen < 6.0 and gs[pos:].mean() < 0.6):
        els.append(_gap(seg, gs, pos, n - 1, ta))
    else:
        els[-1][2] = n - 1
    # a straight piece inside a curve is kept only if it saves curves (a gentle S-bend is not a line)
    j = 0
    while j < len(els):
        E = els[j]
        pv = els[j - 1] if j > 0 else None
        nx = els[j + 1] if j + 1 < len(els) else None
        fp, fn_ = pv is not None and pv[0] == "F", nx is not None and nx[0] == "F"
        if E[0] == "L" and (fp or fn_) and (pv is None or fp) and (nx is None or fn_):
            i0 = pv[1] if fp else E[1]
            i1 = nx[2] if fn_ else E[2]
            sep = 1 + (_n_cubics(seg, gs, pv[1], pv[2], tol.cubic, sp) if fp else 0) \
                + (_n_cubics(seg, gs, nx[1], nx[2], tol.cubic, sp) if fn_ else 0)
            if _n_cubics(seg, gs, i0, i1, 0.6 * tol.cubic, sp) < sep:
                j0 = j - 1 if fp else j
                els[j0:(j + 2 if fn_ else j + 1)] = [["F", i0, i1, None]]
                j = max(j0 - 1, 0)
                continue
        j += 1
    for j in range(1, len(els) - 1):                          # arc between two lines: a true rounded corner
        if els[j][0] == "A" and els[j - 1][0] == "L" and els[j + 1][0] == "L":
            i0, i1 = els[j][1], els[j][2]
            fl = _fillet(els[j - 1][3], els[j + 1][3], seg[i0:i1 + 1], gs[i0:i1 + 1], els[j][3][0], els[j][3][1], ta)
            if fl is not None:
                els[j][3] = fl
    for E in els:
        E[1] += a
        E[2] += a
    return els


def _carrier_proj(E, b):
    if E[0] == "L":
        c, dv = E[3]
        return c + float((b - c) @ dv) * dv
    if E[0] == "A":
        c, r = E[3]
        d = b - c
        nd = float(np.linalg.norm(d))
        return c + (r / nd) * d if nd > 1e-9 else b
    return b


def _same_line(g1, g2, tl):
    (c1, d1), (c2, d2) = g1, g2
    if float(d1 @ d2) < math.cos(math.radians(1.5)):
        return False
    return abs(float((c2 - c1) @ np.array([-d1[1], d1[0]]))) <= 1.5 * tl


def _end_carrier(Q, G, E, at_end, trim, sp):
    """A free curve where it leaves a corner, as a straight line or a circle (the pixels right at the
    corner are ignored). -> an element like the exact ones."""
    seg, gs = Q[E[1]:E[2] + 1], G[E[1]:E[2] + 1]
    if at_end:
        seg, gs = seg[::-1], gs[::-1]
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    a = int(np.searchsorted(cum, trim))
    b = int(np.searchsorted(cum, trim + 3.0))
    if b - a < 4:
        a, b = 0, min(len(seg) - 1, 4)
    part, gp = seg[a:b + 1], gs[a:b + 1]
    if at_end:
        part, gp = part[::-1], gp[::-1]
    if len(part) < 2:
        return ["L", E[1], E[2], (Q[E[2] if at_end else E[1]], np.array([1.0, 0.0]))]
    c, dv, dev = _line_fit(part, gp)
    if len(part) >= 8:
        f = _circle_fit(part, gp)
        if f is not None and 1.0 <= f[1] <= 150.0:
            w = gp if _use(gp, len(part)) else np.ones(len(part), bool)
            if float(dev[w].max()) > 0.03 and float(f[2][w].max()) < 0.5 * float(dev[w].max()):
                return ["A", E[1], E[2], (f[0], f[1])]
    return ["L", E[1], E[2], (c, dv)]


def _touch(geo, car):
    """Point of the exact element `geo` where the curve next to it (known as the line / circle `car` near
    the join) touches it smoothly. None if the two do not touch."""
    if geo[0] == "L" and car[0] == "A":
        (a0, da), (c, r) = geo[3], car[3]
        foot = a0 + float((c - a0) @ da) * da
        return foot if abs(float(np.linalg.norm(c - foot)) - r) <= max(0.25, 0.08 * r) else None
    if geo[0] == "A" and car[0] == "L":
        (c, r), (a0, da) = geo[3], car[3]
        foot = a0 + float((c - a0) @ da) * da
        dist = float(np.linalg.norm(c - foot))
        return c + r * (foot - c) / dist if dist > 1e-9 and abs(dist - r) <= max(0.25, 0.08 * r) else None
    if geo[0] == "A" and car[0] == "A":
        (c, r), (c2, r2) = geo[3], car[3]
        d = float(np.linalg.norm(c2 - c))
        if d < 1e-9:
            return None
        lim = max(0.25, 0.08 * min(r, r2))
        if abs(d - (r + r2)) <= lim:                          # the circles touch from outside
            return c + r * (c2 - c) / d
        if abs(d - abs(r2 - r)) <= lim:                       # one lies inside the other
            return c - r * (c2 - c) / d if r2 > r else c + r * (c2 - c) / d
    return None


def _x_carriers(A1, A2, b):
    """Where two exact elements (line / circle) cross, near b."""
    if A1[0] == "L" and A2[0] == "L":
        return _x_ll(A1[3][0], A1[3][1], A2[3][0], A2[3][1])
    if A1[0] == "A" and A2[0] == "A":
        return _x_cc(A1[3][0], A1[3][1], A2[3][0], A2[3][1], b)
    ln, ar_ = (A1, A2) if A1[0] == "L" else (A2, A1)
    return _x_lc(ln[3][0], ln[3][1], ar_[3][0], ar_[3][1], b)


def _el_vertex(E1, E2, b, corner, tr, sp, Q, G):
    """Where element E1 ends and E2 starts, near data point b. -> (end of E1, start of E2); they differ
    only when the two do not meet (two sides of a thin bar): then a short straight piece joins them."""
    k1, k2 = E1[0], E2[0]
    if k1 == "F" or k2 == "F":
        if corner:
            A1 = _end_carrier(Q, G, E1, True, tr, sp) if k1 == "F" else E1
            A2 = _end_carrier(Q, G, E2, False, tr, sp) if k2 == "F" else E2
            v = _x_carriers(A1, A2, b)
            if v is not None and np.all(np.isfinite(v)) and np.linalg.norm(v - b) < 2.5:
                return v, v
        if k1 == "F" and k2 == "F":
            return b, b
        geo = E2 if k1 == "F" else E1
        if not corner:
            car = _end_carrier(Q, G, E1 if k1 == "F" else E2, k1 == "F", 1.0, sp)
            v = _touch(geo, car)
            if v is not None and np.linalg.norm(v - b) < 3.0:
                return v, v
        v = _carrier_proj(geo, b)
        return v, v
    if k1 == "L" and k2 == "L":
        (a0, da), (b0, db) = E1[3], E2[3]
        cr = da[0] * db[1] - da[1] * db[0]
        pa, pb = _carrier_proj(E1, b), _carrier_proj(E2, b)
        if abs(cr) < math.sin(math.radians(4)):
            if float(da @ db) < 0 and np.linalg.norm(pa - pb) > 0.2:      # the path turns back: end of a thin bar
                return pa, pb
            v = 0.5 * (pa + pb)
            return v, v
        v = _x_ll(a0, da, b0, db)
        if v is not None and np.linalg.norm(v - b) < 3.5:
            return v, v
        return pa, pb
    if k1 == "A" and k2 == "A":
        v = _x_cc(E1[3][0], E1[3][1], E2[3][0], E2[3][1], b)
    else:
        ln, ar_ = (E1, E2) if k1 == "L" else (E2, E1)
        a0, da = ln[3]
        c, r = ar_[3]
        foot = a0 + float((c - a0) @ da) * da
        dist = float(np.linalg.norm(c - foot))
        if (not corner and abs(dist - r) <= max(0.3, 0.05 * r)) or dist >= r:
            v = foot                                           # the line touches the arc
        else:
            v = _x_lc(a0, da, c, r, b)
    if v is not None and np.linalg.norm(v - b) < 3.5:
        return v, v
    return _carrier_proj(E1, b), _carrier_proj(E2, b)


def _data_sweep(Q, i0, i1, c):
    seg = Q[i0:i1 + 1]
    ang = np.unwrap(np.arctan2(seg[:, 1] - c[1], seg[:, 0] - c[0]))
    return float(ang[-1] - ang[0])


def _el_tangent(E, v, Q):
    """Direction of travel of a line / arc element at point v."""
    if E[0] == "L":
        return E[3][1]
    c, _ = E[3]
    rv = _unit(v - c)
    t = np.array([-rv[1], rv[0]])
    return t if _data_sweep(Q, E[1], E[2], c) >= 0 else -t


def _dir_at(P, i, sp):
    """Direction of travel of a closed line at point i (from the points 2.5 px either side)."""
    N = len(P)
    k = min(max(3, int(round(2.5 / sp))), (N - 1) // 2)
    W = P[np.arange(i - k, i + k + 1) % N]
    t = np.arange(-k, k + 1, dtype=np.float64)
    coef = np.linalg.lstsq(np.stack([np.ones_like(t), t, t * t], 1), W, rcond=None)[0]
    return _unit(coef[1])


def _build(Q, G, els, corners, trims, cyclic, seam_corner, tol, sp):
    """Elements -> primitives that share exact end points. -> [[primitive, first index, last index], ...]"""
    N = len(Q) - 1 if cyclic else len(Q)          # cyclic: Q repeats its first point at the end
    K = len(els)
    if K == 0:
        return []
    ix = (lambda i: i % N) if cyclic else (lambda i: i)
    if cyclic and K >= 2 and not seam_corner and els[0][0] == "L" and els[-1][0] == "L" \
            and _same_line(els[-1][3], els[0][3], tol.line):
        els = els[1:-1] + [["L", els[-1][1], els[0][2] + N, els[-1][3]]]      # one line across the seam
        K -= 1
    Vs, Ve = [None] * K, [None] * K
    for j in range(1, K):
        i = els[j][1]
        Ve[j - 1], Vs[j] = _el_vertex(els[j - 1], els[j], Q[i], ix(i) in corners, trims.get(ix(i), 1.0), sp, Q, G)
    if cyclic:
        i = els[0][1]
        if K == 1 and not (seam_corner and els[0][0] == "F"):
            Vs[0] = Ve[0] = _carrier_proj(els[0], Q[i])
        else:
            Ve[K - 1], Vs[0] = _el_vertex(els[-1], els[0], Q[i], seam_corner or ix(i) in corners,
                                          trims.get(ix(i), 1.0), sp, Q, G)
    else:
        Vs[0], Ve[K - 1] = _carrier_proj(els[0], Q[0]), _carrier_proj(els[-1], Q[-1])
    out = []
    for j, E in enumerate(els):
        v0, v1 = Vs[j], Ve[j]
        kind, i0, i1 = E[0], E[1], E[2]
        if kind == "L":
            if np.linalg.norm(v1 - v0) > 1e-4:
                out.append([("L", v0, v1), i0, i1])
        elif kind == "A":
            c, r = E[3]
            out.append([_arc_between(v0, v1, c, r, _data_sweep(Q, i0, i1, c)), i0, i1])
        else:
            prev = els[j - 1] if j > 0 else (els[-1] if cyclic and K > 1 else None)
            nxt = els[j + 1] if j + 1 < K else (els[0] if cyclic and K > 1 else None)
            c0 = (ix(i0) in corners) or (j == 0 and (seam_corner if cyclic else True))
            c1 = (ix(i1) in corners) or (j == K - 1 and (seam_corner if cyclic else True))
            seg = Q[i0:i1 + 1]
            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
            ta_ = trims.get(ix(i0), 0.0) if c0 else 0.0
            tb_ = trims.get(ix(i1), 0.0) if c1 else 0.0
            if cum[-1] < 2.5 * (ta_ + tb_):
                ta_ = tb_ = 0.0
            keep = (cum >= ta_) & (cum <= cum[-1] - tb_)
            gk = G[i0:i1 + 1] & keep
            if int(gk.sum()) >= max(4, 0.5 * int(keep.sum())):
                keep = gk
            kidx = np.flatnonzero(keep)[::max(1, int(round(0.4 / sp)))]
            if len(kidx):
                pk = seg[kidx]
                kidx = kidx[(np.linalg.norm(pk - v0, axis=1) > 0.25) & (np.linalg.norm(pk - v1, axis=1) > 0.25)]
            if len(kidx) and not c0 and prev is not None and prev[0] != "F":     # nothing behind the touching point
                d0 = _el_tangent(prev, v0, Q)
                nb = int(np.argmax(((seg[kidx] - v0) @ d0) > 0.25)) if np.any(((seg[kidx] - v0) @ d0) > 0.25) else len(kidx)
                kidx = kidx[min(nb, max(len(kidx) - 2, 0)):]
            if len(kidx) and not c1 and nxt is not None and nxt[0] != "F":
                d1_ = _el_tangent(nxt, v1, Q)
                ahead = ((v1 - seg[kidx]) @ d1_) > 0.25
                ne = len(kidx) - int(np.argmax(ahead[::-1])) if np.any(ahead) else 0
                kidx = kidx[:max(ne, min(2, len(kidx)))]
            # an open end is a junction: the curve is fitted to the well measured points and run on to the end
            open0 = (not cyclic) and j == 0 and len(kidx) >= 6
            open1 = (not cyclic) and j == K - 1 and len(kidx) >= 6
            data = np.vstack(([] if open0 else [v0[None]]) + [seg[kidx]] + ([] if open1 else [v1[None]]))
            qi = np.r_[np.full(0 if open0 else 1, i0), i0 + kidx, np.full(0 if open1 else 1, i1)].astype(np.int64)
            tan0 = tan1 = None                                # free at a corner / at an open end
            if cyclic and K == 1 and not seam_corner:
                tan0 = _dir_at(Q[:N], 0, sp)
                tan1 = -tan0
            else:
                if prev is not None and not c0 and prev[0] != "F":
                    tan0 = _el_tangent(prev, v0, Q)
                if nxt is not None and not c1 and nxt[0] != "F":
                    tan1 = -_el_tangent(nxt, v1, Q)
            kf = 1.0 if G[i0:i1 + 1].mean() >= 0.5 else 2.2
            cubs = fit_cubics(data, tan0, tan1, tol.cubic * kf)
            for n_, (cb, da, db) in enumerate(cubs):
                cc = np.array(cb[1:5])
                if open0 and n_ == 0:
                    L = p_length(("C", cc[0], cc[1], cc[2], cc[3]))
                    if L > 1e-6:
                        cc = _bez_sub(cc, -min(float(np.linalg.norm(cc[0] - v0)), 3.0, L) / L, 1.0)
                if open1 and n_ == len(cubs) - 1:
                    L = p_length(("C", cc[0], cc[1], cc[2], cc[3]))
                    if L > 1e-6:
                        cc = _bez_sub(cc, 0.0, 1.0 + min(float(np.linalg.norm(cc[3] - v1)), 3.0, L) / L)
                out.append([("C", cc[0], cc[1], cc[2], cc[3]), int(qi[da]) if n_ else i0,
                            int(qi[db]) if n_ < len(cubs) - 1 else i1])
        if j + 1 < K or (cyclic and K > 1):                   # thin bar end: join the two sides
            nv = Vs[(j + 1) % K]
            if nv is not None and np.linalg.norm(nv - v1) > 1e-4:
                out.append([("L", v1, nv), i1, i1])
    return out


def fit_polyline(P, G, closed, tol, sp, end_trim=1.0, whole=2, nocorner=None):
    """Points of one border line -> primitives [[primitive, first index, last index], ...].
    whole: 2 = a closed line may become a circle / ellipse, 1 = circle only, 0 = neither.
    nocorner: points that cannot be a corner (the line runs straight on through a junction there)."""
    N = len(P)
    hw = int(round(tol.smooth / sp)) if tol.smooth > 0 else 0
    km = max(1, int(round(1.0 / sp)))                         # the points next to a corner stay as they are

    def corners():
        cor, ang = find_corners(P, closed, sp)
        if nocorner is not None and len(cor):
            keep = ~nocorner[cor]
            cor, ang = cor[keep], ang[keep]
        return cor, ang

    def calm(Q_, G_, br_):
        """Noisy picture: average the scatter of the points along every stretch between two corners."""
        if not hw:
            return Q_
        Q_ = Q_.copy()
        for a_, b_ in zip(br_[:-1], br_[1:]):
            if b_ - a_ > 2 * km + 2 * hw + 3:
                Q_[a_ + km:b_ - km + 1] = _smooth_run(Q_[a_ + km:b_ - km + 1], G_[a_ + km:b_ - km + 1], hw)
        return Q_

    if not closed:
        if N < 3 or _arclen(P) < 0.8:
            return [[("L", P[0], P[-1]), 0, N - 1]]
        cor, ang = corners()
        br = [0] + [int(c) for c in cor] + [N - 1]
        tr = [end_trim] + [_trim_of(a) for a in ang] + [end_trim]
        P = calm(P, G, br)
        els = []
        for i in range(len(br) - 1):
            els += analyse_section(P, G, br[i], br[i + 1], tr[i], tr[i + 1], tol, sp,
                                   soft0=i == 0, soft1=i == len(br) - 2)
        return _build(P, G, els, set(br[1:-1]), dict(zip(br, tr)), False, False, tol, sp)
    per = _arclen(np.vstack([P, P[:1]]))
    if N < 8 or per < 3.0:                                    # a dot
        c = P.mean(0)
        x, y = P[:, 0], P[:, 1]
        area = 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
        return [[("O", c, max(math.sqrt(area / math.pi), 0.05)), 0, N]]
    Pw = _smooth_run(P, G, hw, wrap=True) if hw else P
    if whole:
        f = _circle_fit(Pw, G)
        if f is not None and _ok(f[2], G, tol.arc):
            return [[("O", f[0], f[1]), 0, N]]
        if whole > 1:
            el = _ellipse_fit(Pw, G, tol.arc)
            if el is not None:
                return [[el, 0, N]]
    cor, ang = corners()
    if len(cor) == 0:
        P = Pw
        rot = 0
        if not G.all() and G.any():                           # start where the points are well measured
            k = max(2, int(round(1.5 / sp)))
            run = np.convolve(np.r_[G[-k:], G, G[:k]].astype(np.float64), np.ones(2 * k + 1), "valid")
            rot = int(run.argmax())
        roll = lambda r: (np.vstack([np.roll(P, -r, 0), P[r:r + 1]]), np.r_[np.roll(G, -r), G[r:r + 1]])
        Q, Gq = roll(rot)
        els = analyse_section(Q, Gq, 0, N, 0.0, 0.0, tol, sp)
        lines = [E for E in els if E[0] == "L"]
        if lines and len(els) > 1:                            # start in the middle of the longest straight side
            Eb = max(lines, key=lambda E: E[2] - E[1])
            rot = (rot + (Eb[1] + Eb[2]) // 2) % N
            Q, Gq = roll(rot)
            els = analyse_section(Q, Gq, 0, N, 0.0, 0.0, tol, sp)
        prims = _build(Q, Gq, els, set(), {}, True, False, tol, sp)
    else:
        rot = int(cor[0])
        Q = np.vstack([np.roll(P, -rot, 0), P[rot:rot + 1]])
        Gq = np.r_[np.roll(G, -rot), G[rot:rot + 1]]
        br = [int(c) - rot for c in cor] + [N]
        tr = [_trim_of(a) for a in ang] + [_trim_of(ang[0])]
        Q = calm(Q, Gq, br)
        els = []
        for i in range(len(br) - 1):
            els += analyse_section(Q, Gq, br[i], br[i + 1], tr[i], tr[i + 1], tol, sp)
        prims = _build(Q, Gq, els, set(b % N for b in br), {b % N: t for b, t in zip(br, tr)}, True, True, tol, sp)
    for it in prims:
        it[1] += rot
        it[2] += rot
    return prims


def _frame_prims(P, closed, w, h):
    """The picture's own border: exact straight lines between the picture's corners."""
    n = len(P)
    verts = []                                    # (index of the first point after the corner, corner)
    last_dir = None
    for i in range(n if closed else n - 1):
        a, b = P[i], P[(i + 1) % n]
        dx, dy = abs(b[0] - a[0]) > 1e-9, abs(b[1] - a[1]) > 1e-9
        if not dx and not dy:
            continue
        if dx and dy:                             # the border turns between these two points
            on_h = abs(a[1]) < 1e-9 or abs(a[1] - h) < 1e-9
            verts.append((i + 1, np.array([b[0], a[1]]) if on_h else np.array([a[0], b[1]])))
            last_dir = "v" if on_h else "h"
            continue
        cur = "h" if dx else "v"
        if last_dir is not None and cur != last_dir:
            verts.append((i, a.copy()))
        last_dir = cur
    if closed:
        if len(verts) < 3:
            return None
        return [[("L", verts[j][1], verts[(j + 1) % len(verts)][1]), verts[j][0],
                 verts[(j + 1) % len(verts)][0] + (n if j + 1 == len(verts) else 0)] for j in range(len(verts))]
    vs = [(0, P[0])] + verts + [(n - 1, P[-1])]
    return [[("L", vs[j][1], vs[j + 1][1]), vs[j][0], vs[j + 1][0]] for j in range(len(vs) - 1)
            if np.linalg.norm(vs[j + 1][1] - vs[j][1]) > 1e-9]


# --------------------------------------------------------------------------- 7. lines that run through junctions
def link_chains(chains: dict, sp: float):
    """Junctions and the border pieces that meet there. Several junctions less than a pixel apart are ONE
    meeting point (many shapes meeting in a point always break up like that on a pixel grid); the tiny
    pieces between them are dropped. At every junction the two pieces that carry on straight are paired."""
    small = max(0.8, 1.5 * sp)
    root: dict[int, int] = {}

    def find(a):
        while root.get(a, a) != a:
            root[a] = root.get(root[a], root[a])
            a = root[a]
        return a

    tiny = set()
    for ch in chains.values():
        if ch.closed or ch.frame or ch.n0 == ch.n1:
            continue
        if _arclen(ch.pts) < small:
            tiny.add(ch.key)
            ra, rb = find(ch.n0), find(ch.n1)
            if ra != rb:
                root[max(ra, rb)] = min(ra, rb)
    ends: dict[int, list] = {}
    for ch in chains.values():
        if ch.closed or ch.key in tiny:
            continue
        ends.setdefault(find(ch.n0), []).append((ch.key, 0))
        ends.setdefault(find(ch.n1), []).append((ch.key, 1))
    partner = {}
    m_near, m_far = max(1, int(round(0.5 / sp))), max(2, int(round(2.5 / sp)))
    for node, lst in ends.items():
        dirs = []
        for key, e in lst:
            P = chains[key].pts
            b = min(len(P) - 1, m_far)
            a = min(m_near, b - 1) if b > 1 else 0
            dirs.append(_unit(P[b] - P[a]) if e == 0 else _unit(P[-1 - b] - P[-1 - a]))
        cand = []
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                ci, cj = chains[lst[i][0]], chains[lst[j][0]]
                if ci is cj or ci.frame != cj.frame:
                    continue
                dev = math.degrees(math.acos(max(-1.0, min(1.0, -float(dirs[i] @ dirs[j])))))
                if dev < 22.0:
                    cand.append((dev, i, j))
        used = set()
        for dev, i, j in sorted(cand):
            if i in used or j in used:
                continue
            used.add(i); used.add(j)
            partner[lst[i]] = lst[j]
            partner[lst[j]] = lst[i]
    return ends, partner, tiny


def build_supers(chains: dict, partner: dict, tiny: set, sp: float):
    """Chains linked through junctions -> one long line each, fitted once."""
    supers = []
    seen = set(tiny)
    for key, ch in chains.items():
        if key in seen:
            continue
        seen.add(key)
        if ch.closed:
            supers.append(dict(seq=[(key, False)], closed=True, single=True))
            continue
        seq = [(key, False)]
        closed = False
        while True:                                           # forward
            k, rev = seq[-1]
            nxt = partner.get((k, 0 if rev else 1))
            if nxt is None:
                break
            k2, e2 = nxt
            if k2 == seq[0][0] and len(seq) > 1 and e2 == (1 if seq[0][1] else 0):
                closed = True
                break
            if k2 in seen:
                break
            seen.add(k2)
            seq.append((k2, e2 == 1))
        if not closed:
            while True:                                       # backward
                k, rev = seq[0]
                prv = partner.get((k, 1 if rev else 0))
                if prv is None:
                    break
                k2, e2 = prv
                if k2 in seen:
                    break
                seen.add(k2)
                seq.insert(0, (k2, e2 == 0))
        supers.append(dict(seq=seq, closed=closed, single=False))
    jz = max(1, int(round(0.75 / sp)))
    for si, sup in enumerate(supers):
        pts, good, idx = [], [], []
        n = 0
        frame = chains[sup["seq"][0][0]].frame
        for m, (k, rev) in enumerate(sup["seq"]):
            ch = chains[k]
            ch.sup = (si, m)
            P = ch.pts[::-1] if rev else ch.pts
            Gd = ch.good[::-1] if rev else ch.good
            start = 0
            if m > 0:
                P, Gd = P[1:], Gd[1:]
                start = n - 1
            pts.append(P); good.append(Gd)
            n += len(P)
            idx.append([start, n - 1])
        P, Gd = np.vstack(pts).copy(), np.concatenate(good).copy()
        if sup["single"]:
            idx[0][1] = len(P)
        elif sup["closed"]:
            P, Gd = P[:-1], Gd[:-1]                           # the last point is the first one again
            idx[-1][1] = len(P)
        N = len(P)
        if not frame and not sup["single"]:                   # the pixels right at a junction are a mix of 3 colours
            qs = [idx[m][0] for m in range(1, len(idx))] + ([0] if sup["closed"] else [])
            for q in qs:
                if sup["closed"]:
                    if N < 4 * jz + 2:
                        continue
                    a, b = P[(q - jz) % N].copy(), P[(q + jz) % N].copy()
                    for t in range(-jz + 1, jz):
                        P[(q + t) % N] = a + (b - a) * ((t + jz) / (2 * jz))
                else:
                    lo, hi = max(q - jz, 0), min(q + jz, N - 1)
                    if hi - lo < 2:
                        continue
                    a, b = P[lo].copy(), P[hi].copy()
                    for t in range(lo + 1, hi):
                        P[t] = a + (b - a) * ((t - lo) / (hi - lo))
        sup.update(P=P, G=Gd, idx=idx, frame=frame, bound={}, J={})
    return supers


def _poly_fallback(P, closed):
    """Safety net: plain straight pieces through the points."""
    eps = 0.35
    app = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), eps, closed).reshape(-1, 2).astype(np.float64)
    if closed:
        if len(app) < 3:
            return []
        return [[("L", app[i], app[(i + 1) % len(app)]), 0, len(P)] for i in range(len(app))]
    if len(app) < 2:
        app = np.vstack([P[0], P[-1]])
    return [[("L", app[i], app[i + 1]), 0, len(P) - 1] for i in range(len(app) - 1)]


def _ellipse_cubics(el, P):
    """An ellipse that other lines cut into pieces: the same ellipse as four (eight) smooth curves."""
    _, c, a, b, ang = el
    th = math.radians(ang)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    x, y = P[:, 0], P[:, 1]
    sg = 1.0 if float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) >= 0 else -1.0
    loc = R.T @ (P[0] - c)
    f0 = math.atan2(loc[1] / b, loc[0] / a)
    n = 4 if max(a, b) < 400 else 8
    dphi = sg * 2 * math.pi / n
    kap = 4.0 / 3.0 * math.tan(dphi / 4)
    pt = lambda f: c + R @ np.array([a * math.cos(f), b * math.sin(f)])
    dv = lambda f: R @ np.array([-a * math.sin(f), b * math.cos(f)])
    N = len(P)
    out = []
    for q in range(n):
        fa, fb = f0 + q * dphi, f0 + (q + 1) * dphi
        pa, pb = pt(fa), pt(fb)
        out.append([("C", pa, pa + kap * dv(fa), pb - kap * dv(fb), pb), int(round(q * N / n)), int(round((q + 1) * N / n))])
    return out


def fit_supers(supers, tol, sp, w, h):
    fails = 0
    jz = max(2, int(round(1.5 / sp)))
    for sup in supers:
        P, Gd, closed = sup["P"], sup["G"], sup["closed"]
        N = len(P)
        prims = None
        try:
            if sup["frame"]:
                prims = _frame_prims(P, closed, w, h)
            if prims is None:
                t = Tol(1e-5) if sup["frame"] else tol
                mask = None
                if not sup["single"]:                          # a line that runs straight on has no corner there
                    mask = np.zeros(N, bool)
                    for q in [ix[0] for ix in sup["idx"][1:]] + ([0] if closed else []):
                        if closed:
                            mask[np.arange(q - jz, q + jz + 1) % N] = True
                        else:
                            mask[max(q - jz, 0):q + jz + 1] = True
                prims = fit_polyline(P, Gd, closed, t, sp, nocorner=mask)
        except Exception:
            prims = None
        if prims is None or (not prims and len(P) > 12):
            fails += 1
            prims = _poly_fallback(P, closed)
        if not sup["single"] and len(prims) == 1 and prims[0][0][0] == "O":      # circle cut by other lines
            _, c, r = prims[0][0]
            x, y = P[:, 0], P[:, 1]
            sg = 1.0 if float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) >= 0 else -1.0
            p0 = c + r * _unit(P[0] - c)
            prims = [[("A", p0, p0, c, r, sg * 2 * math.pi), 0, len(P)]]
        elif not sup["single"] and len(prims) == 1 and prims[0][0][0] == "E":
            prims = _ellipse_cubics(prims[0][0], P)
        sup["prims"] = prims
    return fails


def _near_prims(sup, q, margin):
    N = len(sup["P"])
    out = []
    for it in sup["prims"]:
        i0, i1 = it[1] - margin, it[2] + margin
        if sup["closed"]:
            if i0 <= q <= i1 or i0 <= q + N <= i1 or i0 <= q - N <= i1:
                out.append(it)
        elif i0 <= q <= i1:
            out.append(it)
    return out or list(sup["prims"])


def _cut_super(sup, q, J, margin):
    """Make point J (near point index q) a vertex of the super-chain's primitives; remember what starts there."""
    prims = sup["prims"]
    if not prims:
        return

    def closest(items):
        best = None
        for it in items:
            t, pt = p_point_param(it[0], J)
            d = float(np.linalg.norm(pt - J))
            if best is None or d < best[0]:
                best = (d, it, t)
        return best

    best = closest(_near_prims(sup, q, margin))
    if best[0] > 1.0:
        b2 = closest(prims)
        if b2[0] < best[0] - 0.5:
            best = b2
    _, it, t = best
    k = next(i for i, x in enumerate(prims) if x is it)
    L = p_length(it[0])
    if t * L < 0.03:
        after = it
        before = prims[k - 1] if k > 0 else (prims[-1] if sup["closed"] else None)
    elif (1 - t) * L < 0.03:
        before = it
        after = prims[k + 1] if k + 1 < len(prims) else (prims[0] if sup["closed"] else None)
    else:
        a, b = p_split(it[0], t, J)
        N = len(sup["P"])
        est = it[1] + t * (it[2] - it[1])
        cands = [q + sft for sft in ((0, N, -N) if sup["closed"] else (0,)) if it[1] <= q + sft <= it[2]]
        mid = min(cands, key=lambda v: abs(v - est)) if cands else int(round(est))
        after = [b, mid, it[2]]
        it[0], it[2] = a, mid
        prims.insert(k + 1, after)
        before = it
    if before is not None and before is not after:
        before[0] = p_set_end(before[0], J)
    if after is not None and after is not before:
        after[0] = p_set_start(after[0], J)
    sup["bound"][q] = after
    sup["J"][q] = J


def resolve_junctions(chains, supers, ends, sp, S, W1):
    """One exact point per junction: where the fitted lines really cross."""
    margin = max(2, int(round(2.0 / sp)))
    endJ = {}
    for node, lst in ends.items():
        npos = np.mean([chains[k].pts[0 if e == 0 else -1] for k, e in lst], axis=0)
        thr, stems = [], []
        for key, e in lst:
            si, m = chains[key].sup
            sup = supers[si]
            rev = sup["seq"][m][1]
            first_side = (e == 0) != rev
            q = sup["idx"][m][0] if first_side else sup["idx"][m][1]
            tip = (not sup["closed"]) and ((m == 0 and first_side) or (m == len(sup["seq"]) - 1 and not first_side))
            if tip:
                stems.append((si, 0 if first_side else 1))
            else:
                if sup["closed"]:
                    q %= len(sup["P"])
                if (si, q) not in thr:
                    thr.append((si, q))

        def tip_prim(st):
            pr = supers[st[0]]["prims"]
            return pr[0][0] if st[1] == 0 else pr[-1][0]

        J = None
        if thr:
            c1 = _near_prims(supers[thr[0][0]], thr[0][1], margin)
            if len(thr) > 1:
                oth = [it[0] for it in _near_prims(supers[thr[1][0]], thr[1][1], margin)]
            else:
                oth = [tip_prim(st) for st in stems[:1] if supers[st[0]]["prims"]]
            best = None
            for it in c1:
                for o in oth:
                    v = p_intersect(it[0], o, npos)
                    if v is None or not np.all(np.isfinite(v)):
                        continue
                    on = float(np.linalg.norm(p_point_param(it[0], v)[1] - v))
                    d = float(np.linalg.norm(v - npos)) + 4.0 * on
                    if best is None or d < best[0]:
                        best = (d, v)
            if best is not None and best[0] < 2.5:
                J = best[1]
            else:
                bb = None
                for it in c1:
                    pt = p_point_param(it[0], npos)[1]
                    d = float(np.linalg.norm(pt - npos))
                    if bb is None or d < bb[0]:
                        bb = (d, pt)
                J = bb[1] if bb is not None and bb[0] < 2.5 else npos
        else:
            A, rhs = np.zeros((2, 2)), np.zeros(2)
            for st in stems:
                if not supers[st[0]]["prims"]:
                    continue
                p = tip_prim(st)
                a0 = p_start(p) if st[1] == 0 else p_end(p)
                d = p_tan_start(p) if st[1] == 0 else p_tan_end(p)
                Mx = np.eye(2) - np.outer(d, d)
                A += Mx
                rhs += Mx @ a0
            J = npos
            if abs(np.linalg.det(A)) > 0.05:
                v = np.linalg.solve(A, rhs)
                if np.all(np.isfinite(v)) and np.linalg.norm(v - npos) < 2.5:
                    J = v
        first = True
        for si, q in thr:
            _cut_super(supers[si], q, J, margin)
            if first and supers[si]["J"].get(q) is not None:
                J = supers[si]["J"][q]
            first = False
        for si, which in stems:
            pr = supers[si]["prims"]
            if not pr:
                continue
            if which == 0:
                pr[0][0] = p_set_start(pr[0][0], J)
            else:
                pr[-1][0] = p_set_end(pr[-1][0], J)
            supers[si]["J"][("tip", which)] = J
        for key, e in lst:
            endJ[(key, e)] = J
    return endJ


def _solo(ch, tol, sp, Ja, Jb):
    """A border piece fitted on its own (when its share of a longer line cannot be used)."""
    try:
        pr = [it[0] for it in fit_polyline(ch.pts, ch.good, False, tol, sp)]
    except Exception:
        pr = []
    if not pr:
        pr = [("L", ch.pts[0], ch.pts[-1])]
    if Ja is not None:
        pr[0] = p_set_start(pr[0], Ja)
    if Jb is not None:
        pr[-1] = p_set_end(pr[-1], Jb)
    return pr


def _fits(out, ch, Ja, Jb):
    """Does this piece of a longer line really run from one end of the border piece to the other?"""
    if not out:
        return False
    if Ja is not None and float(np.linalg.norm(p_start(out[0]) - Ja)) > 0.05:
        return False
    if Jb is not None and float(np.linalg.norm(p_end(out[-1]) - Jb)) > 0.05:
        return False
    L0 = _arclen(ch.pts)
    L1 = sum(p_length(p) for p in out)
    return abs(L1 - L0) <= 0.25 * L0 + 2.0


def chain_prims(chains, supers, endJ, tol, sp):
    """Hand every chain its own piece of the fitted line (in the chain's own direction)."""
    solo = 0
    for sup in supers:
        prims, seq, idx = sup["prims"], sup["seq"], sup["idx"]
        if sup["single"]:
            chains[seq[0][0]].prims = [it[0] for it in prims]
            continue
        N = len(sup["P"])

        def pos_of(q):
            obj = sup["bound"].get(q % N if sup["closed"] else q)
            if obj is None:
                return None
            return next((i for i, x in enumerate(prims) if x is obj), None)

        for m, (k, rev) in enumerate(seq):
            if sup["closed"]:
                a, b = pos_of(idx[m][0]), pos_of(idx[m][1])
                if a is None or b is None:
                    sel = None
                elif b > a:
                    sel = prims[a:b]
                elif a == b:
                    sel = [] if (idx[m][1] - idx[m][0]) < N / 2 else prims[a:] + prims[:a]
                else:
                    sel = prims[a:] + prims[:b]
            else:
                a = 0 if m == 0 else pos_of(idx[m][0])
                b = len(prims) if m == len(seq) - 1 else pos_of(idx[m][1])
                sel = None if a is None or b is None or b < a else prims[a:b]
            ch = chains[k]
            Ja, Jb = endJ.get((k, 0)), endJ.get((k, 1))
            out = None
            if sel:
                out = [it[0] for it in sel]
                if rev:
                    out = [p_reverse(p) for p in reversed(out)]
            if out is None or not _fits(out, ch, Ja, Jb):      # safety net: this piece on its own
                out = _solo(ch, tol, sp, Ja, Jb)
                solo += 1
            ch.prims = out
    return solo


# --------------------------------------------------------------------------- 8. output
def _merge_prims(prims):
    """Pieces of the same straight line / the same circle that follow each other become one piece."""
    out = []
    for p in prims:
        if out:
            a = out[-1]
            if a[0] == "L" and p[0] == "L":
                d1, d2 = a[2] - a[1], p[2] - p[1]
                l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
                if l1 > 1e-9 and l2 > 1e-9 and abs(float(d1[0] * d2[1] - d1[1] * d2[0])) <= 2e-3 * l1 * l2 \
                        and float(d1 @ d2) > 0:
                    out[-1] = ("L", a[1], p[2])
                    continue
            if a[0] == "A" and p[0] == "A" and (a[5] > 0) == (p[5] > 0) and abs(a[4] - p[4]) <= 1e-3 * a[4] + 1e-6 \
                    and float(np.linalg.norm(a[3] - p[3])) <= 1e-3 * a[4] + 1e-6:
                out[-1] = ("A", a[1], p[2], a[3], a[4], a[5] + p[5])
                continue
        out.append(p)
    return out


def _loop_prims(refs, chains):
    prims = []
    for k, rev in refs:
        pr = chains[k].prims or []
        prims.extend([p_reverse(p) for p in reversed(pr)] if rev else pr)
    if len(prims) > 1:
        prims = _merge_prims(prims)
        if len(prims) > 1:                                    # also across the start of the loop
            j = _merge_prims([prims[-1], prims[0]])
            if len(j) == 1:
                prims = [j[0]] + prims[1:-1]
        if len(prims) == 1 and prims[0][0] == "A" and abs(prims[0][5]) > 1.97 * math.pi:
            prims = [("O", prims[0][3], prims[0][4])]
    return prims


def _subpath(prims) -> str:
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
    body = prims[:-1] if len(prims) > 2 and prims[-1][0] == "L" else prims       # Z draws the last straight side
    return f"M{_f(s[0])} {_f(s[1])}" + "".join(p_svg(p) for p in body) + "Z"


def _loop_area(refs, chains) -> float:
    pts = []
    for k, rev in refs:
        p = chains[k].pts
        pts.append(p[::-1] if rev else p)
    P = np.vstack(pts)
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def _open_holes(loops, best, chains, reg_label, bg):
    """Transparent background: for each drawn region, the see-through islands that lie inside it (directly, or
    behind other shapes sitting in the same hole). Only the islands are cut out, the shapes around them still
    overlap, so no hairline appears between them. -> {region: [outer loop of an island, ...]}"""
    adj: dict[int, set] = {}
    for ch in chains.values():
        if ch.left > 0 and ch.right > 0:
            adj.setdefault(ch.left, set()).add(ch.right)
            adj.setdefault(ch.right, set()).add(ch.left)
    out: dict[int, list] = {}
    for r, refs in loops:
        if reg_label[r] == bg or refs is best[r][1]:
            continue
        todo = [chains[k].left if rev else chains[k].right for k, rev in refs]
        seen = set()
        while todo:
            q = todo.pop()
            if q <= 0 or q == r or q in seen:
                continue
            seen.add(q)
            if reg_label[q] == bg:                           # an island: cut it out, do not look behind it
                if q in best:
                    out.setdefault(r, []).append(best[q][1])
                continue
            todo.extend(adj.get(q, ()))
    return out


def trace_clean(rgb: np.ndarray, max_colors: int = 24, transparent: bool = False, detail: float = 1.0,
                debug: dict | None = None):
    """rgb picture -> (svg, palette as hex list, stats)."""
    T = {}
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    big = max(h, w)
    S = 4 if big <= 700 else 3 if big <= 1000 else 2 if big <= 1800 else 1
    noise = noise_level(rgb)
    src = rgb
    if noise > 0.35:                                   # JPEG / scan: calm the dirt, keep the edges
        src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0)
    pal = find_palette(src, max_colors, noise)
    T["palette"] = time.perf_counter() - t0; t0 = time.perf_counter()
    labels, other, fown = label_fine(src, pal, S, noise)
    min_area = (1.0 + 6.0 * min(noise, 2.5)) * S * S / max(detail, 0.1)
    labels, other, fown, reg = clean_labels(labels, other, fown, min_area)
    T["label"] = time.perf_counter() - t0; t0 = time.perf_counter()
    chains, loops, W1 = planar_map(reg, labels, other, fown, S)
    T["map"] = time.perf_counter() - t0; t0 = time.perf_counter()
    sp = 1.0 / S                                       # spacing of border points in picture pixels
    reg_label = np.zeros(int(reg.max()) + 1, np.int32)
    reg_label[reg.ravel()] = labels.ravel()
    refine_points(chains, rgb, pal[reg_label].astype(np.float32), sp, noise)
    T["edge"] = time.perf_counter() - t0; t0 = time.perf_counter()
    ends, partner, tiny = link_chains(chains, sp)
    for k in tiny:
        chains[k].prims = []
    supers = build_supers(chains, partner, tiny, sp)
    dirty = noise > 0.35
    tol = Tol(1.0 + 1.5 * min(noise, 2.0), (min(0.75 + 0.75 * noise, 2.5) if dirty else 0.0) * 0.0)      # averaging along runs: tried, made more wrong patches (kept for later work)
    _TL.rough = 0.3 + 0.45 * min(noise, 2.0) if dirty else 0.0
    fails = fit_supers(supers, tol, sp, w, h)
    endJ = resolve_junctions(chains, supers, ends, sp, S, W1)
    fails += chain_prims(chains, supers, endJ, tol, sp)
    T["fit"] = time.perf_counter() - t0; t0 = time.perf_counter()
    if debug is not None:
        debug.update(chains=chains, supers=supers, loops=loops, reg=reg, labels=labels, pal=pal, S=S)

    # every region is drawn as its outer line, big ones first; what lies in a hole is drawn on top of it
    best: dict[int, tuple[float, list]] = {}
    for r, refs in loops:
        area = _loop_area(refs, chains)
        if r not in best or abs(area) > abs(best[r][0]):
            best[r] = (area, refs)
    pal_u8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    for i, c in enumerate(pal_u8):                      # pure white / black stay pure
        if c.min() >= 251:
            pal_u8[i] = 255
        elif c.max() <= 4:
            pal_u8[i] = 0
    bg, holes = -1, {}
    if transparent:                 # background = the colour on most of the picture's edge; all of it becomes see-through
        edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        bg = int(np.bincount(edge, minlength=len(pal_u8)).argmax())
        holes = _open_holes(loops, best, chains, reg_label, bg)
    body = []
    n_prim = {"L": 0, "A": 0, "C": 0, "O": 0, "E": 0}
    for r, (area, refs) in sorted(best.items(), key=lambda kv: -abs(kv[1][0])):
        if reg_label[r] == bg:
            continue
        prims = _loop_prims(refs, chains)
        if not prims:
            continue
        col = "#%02x%02x%02x" % tuple(int(v) for v in pal_u8[reg_label[r]])
        for p in prims:
            n_prim[p[0]] += 1
        inner = [q for q in (_loop_prims(rf, chains) for rf in holes.get(r, ())) if q]
        if inner:                                           # drawn with its holes left open
            for q in inner:
                for p in q:
                    n_prim[p[0]] += 1
            d_all = _subpath(prims) + "".join(_subpath(q) for q in inner)
            body.append(f'<path d="{d_all}" fill="{col}" fill-rule="evenodd"/>')
        elif len(prims) == 1 and prims[0][0] == "O":
            body.append(f'<circle cx="{_f(prims[0][1][0])}" cy="{_f(prims[0][1][1])}" r="{_f(prims[0][2])}" fill="{col}"/>')
        elif len(prims) == 1 and prims[0][0] == "E":
            _, c, a, b, ang = prims[0]
            body.append(f'<ellipse cx="{_f(c[0])}" cy="{_f(c[1])}" rx="{_f(a)}" ry="{_f(b)}" fill="{col}" '
                        f'transform="rotate({_f(ang)} {_f(c[0])} {_f(c[1])})"/>')
        else:
            body.append(f'<path d="{_subpath(prims)}" fill="{col}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
           + "\n".join(body) + "\n</svg>\n")
    T["write"] = time.perf_counter() - t0
    used = np.bincount(labels.ravel(), minlength=len(pal_u8))
    if bg >= 0:
        used[bg] = 0
    hexes = ["#%02x%02x%02x" % tuple(int(v) for v in pal_u8[i]) for i in np.argsort(-used) if used[i] > 0]
    stats = {"work": f"{w * S}x{h * S}", "regions": len(best) if bg < 0 else sum(1 for r in best if reg_label[r] != bg), "lines": n_prim["L"], "arcs": n_prim["A"],
             "curves": n_prim["C"], "circles": n_prim["O"] + n_prim["E"], "noise": round(noise, 2),
             "fallbacks": fails, "steps": {k: round(v, 2) for k, v in T.items()}}
    return svg, hexes, stats
