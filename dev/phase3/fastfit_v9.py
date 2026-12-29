"""Machine-code versions of the engine's hottest maths (compiled once by Numba, then kept on disk).

If Numba is missing the engine uses its plain NumPy versions instead (same results, slower).
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
    HAVE = True
except Exception:                                   # pragma: no cover - Numba not installed
    HAVE = False
    prange = range

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]


@njit(cache=True, nogil=True)
def fit1(P, has0, t0x, t0y, has1, t1x, t1y, eps, iters, mu):
    """One cubic curve through the points P (n, 2), first to last. has0 / has1: the direction at that end is
    fixed (t0 / t1; t1 points back into the curve). -> (4 control points, largest miss).
    Same method as shapes._fit1_py (points may slide along the curve, only the sideways miss counts)."""
    n0 = P.shape[0]
    p0x, p0y, p3x, p3y = P[0, 0], P[0, 1], P[n0 - 1, 0], P[n0 - 1, 1]
    chord = np.sqrt((p3x - p0x) ** 2 + (p3y - p0y) ** 2)
    ax, ay, bx, by = t0x, t0y, t1x, t1y
    if not has0:
        if chord > 1e-12:
            ax, ay = (p3x - p0x) / chord, (p3y - p0y) / chord
        else:
            ax, ay = 0.0, 0.0
    if not has1:
        if chord > 1e-12:
            bx, by = (p0x - p3x) / chord, (p0y - p3y) / chord
        else:
            bx, by = 0.0, 0.0
    best = np.empty((4, 2))
    best[0, 0], best[0, 1] = p0x, p0y
    best[1, 0], best[1, 1] = p0x + ax * chord / 3, p0y + ay * chord / 3
    best[2, 0], best[2, 1] = p3x + bx * chord / 3, p3y + by * chord / 3
    best[3, 0], best[3, 1] = p3x, p3y
    if n0 < 3:
        return best, 0.0
    cap = 72 if eps > 0 else 160
    if n0 > cap:
        idx = np.empty(cap, np.int64)
        k = 0
        step = (n0 - 1) / (cap - 1)
        for q in range(cap):
            v = n0 - 1 if q == cap - 1 else int(np.rint(q * step))
            if k == 0 or v != idx[k - 1]:
                idx[k] = v
                k += 1
        n = k
        px, py = np.empty(n), np.empty(n)
        for i in range(n):
            px[i], py[i] = P[idx[i], 0], P[idx[i], 1]
    else:
        n = n0
        px, py = np.empty(n), np.empty(n)
        for i in range(n):
            px[i], py[i] = P[i, 0], P[i, 1]
    u = np.empty(n)
    u[0] = 0.0
    total = 0.0
    for i in range(1, n):
        total += np.sqrt((px[i] - px[i - 1]) ** 2 + (py[i] - py[i - 1]) ** 2)
        u[i] = total
    if total < 1e-9:
        return best, 0.0
    for i in range(n):
        u[i] /= total
    tx, ty = np.empty(n), np.empty(n)
    for i in range(n):
        if i == 0:
            dx, dy = px[1] - px[0], py[1] - py[0]
        elif i == n - 1:
            dx, dy = px[n - 1] - px[n - 2], py[n - 1] - py[n - 2]
        else:
            dx, dy = 0.5 * (px[i + 1] - px[i - 1]), 0.5 * (py[i + 1] - py[i - 1])
        nn = np.sqrt(dx * dx + dy * dy)
        if nn < 1e-12:
            nn = 1e-12
        tx[i], ty[i] = dx / nn, dy / nn
    # unknowns: (row of the control polygon, direction)
    crow = np.empty(4, np.int64)
    cdx, cdy = np.empty(4), np.empty(4)
    m = 0
    if has0:
        crow[m], cdx[m], cdy[m] = 1, t0x, t0y
        m += 1
    else:
        crow[m], cdx[m], cdy[m] = 1, 1.0, 0.0
        crow[m + 1], cdx[m + 1], cdy[m + 1] = 1, 0.0, 1.0
        m += 2
    if has1:
        crow[m], cdx[m], cdy[m] = 2, t1x, t1y
        m += 1
    else:
        crow[m], cdx[m], cdy[m] = 2, 1.0, 0.0
        crow[m + 1], cdx[m + 1], cdy[m + 1] = 2, 0.0, 1.0
        m += 2
    # error of the plain start curve
    best_e = 0.0
    for i in range(n):
        t = u[i]
        mt = 1 - t
        b0, b1, b2, b3 = mt * mt * mt, 3 * t * mt * mt, 3 * t * t * mt, t * t * t
        ex = b0 * best[0, 0] + b1 * best[1, 0] + b2 * best[2, 0] + b3 * best[3, 0] - px[i]
        ey = b0 * best[0, 1] + b1 * best[1, 1] + b2 * best[2, 1] + b3 * best[3, 1] - py[i]
        d = ex * ex + ey * ey
        if d > best_e:
            best_e = d
    best_e = np.sqrt(best_e)
    w_t = 1.0                                               # first round: plain fit (points pinned)
    stall = 0
    M = np.empty((4, 5))
    x = np.empty(4)
    c = np.empty((4, 2))
    an, at = np.empty(4), np.empty(4)
    for it in range(iters):
        for a in range(m):
            for b in range(m + 1):
                M[a, b] = 0.0
        for i in range(n):
            t = u[i]
            mt = 1 - t
            b0, b1, b2, b3 = mt * mt * mt, 3 * t * mt * mt, 3 * t * t * mt, t * t * t
            rx = (b0 + b1) * p0x + (b2 + b3) * p3x - px[i]
            ry = (b0 + b1) * p0y + (b2 + b3) * p3y - py[i]
            nx, ny = -ty[i], tx[i]
            rn = nx * rx + ny * ry
            rt = tx[i] * rx + ty[i] * ry
            for a in range(m):
                bb = b1 if crow[a] == 1 else b2
                an[a] = bb * (nx * cdx[a] + ny * cdy[a])
                at[a] = bb * (tx[i] * cdx[a] + ty[i] * cdy[a])
            for a in range(m):
                for b in range(m):
                    M[a, b] += an[a] * an[b] + w_t * at[a] * at[b]
                M[a, m] -= an[a] * rn + w_t * at[a] * rt
        for a in range(m):
            M[a, a] += 1e-12
        # solve the small system (Gauss with pivoting)
        ok = True
        for a in range(m):
            piv = a
            big = abs(M[a, a])
            for r in range(a + 1, m):
                if abs(M[r, a]) > big:
                    big = abs(M[r, a])
                    piv = r
            if big < 1e-300:
                ok = False
                break
            if piv != a:
                for b in range(m + 1):
                    tmp = M[a, b]
                    M[a, b] = M[piv, b]
                    M[piv, b] = tmp
            for r in range(a + 1, m):
                f = M[r, a] / M[a, a]
                if f != 0.0:
                    for b in range(a, m + 1):
                        M[r, b] -= f * M[a, b]
        if not ok:
            break
        for a in range(m - 1, -1, -1):
            sacc = M[a, m]
            for b in range(a + 1, m):
                sacc -= M[a, b] * x[b]
            x[a] = sacc / M[a, a]
        c[0, 0], c[0, 1] = p0x, p0y
        c[1, 0], c[1, 1] = p0x, p0y
        c[2, 0], c[2, 1] = p3x, p3y
        c[3, 0], c[3, 1] = p3x, p3y
        for a in range(m):
            c[crow[a], 0] += x[a] * cdx[a]
            c[crow[a], 1] += x[a] * cdy[a]
        fin = True
        for a in range(4):
            if not (np.isfinite(c[a, 0]) and np.isfinite(c[a, 1])):
                fin = False
        if not fin:
            break
        okc = True
        if has0 and x[0] < 0.01 * total:
            okc = False
        if has1 and x[m - 1] < 0.01 * total:
            okc = False
        if np.sqrt((c[1, 0] - p0x) ** 2 + (c[1, 1] - p0y) ** 2) > 2.5 * total:
            okc = False
        if np.sqrt((c[2, 0] - p3x) ** 2 + (c[2, 1] - p3y) ** 2) > 2.5 * total:
            okc = False
        d10x, d10y = 3 * (c[1, 0] - c[0, 0]), 3 * (c[1, 1] - c[0, 1])
        d11x, d11y = 3 * (c[2, 0] - c[1, 0]), 3 * (c[2, 1] - c[1, 1])
        d12x, d12y = 3 * (c[3, 0] - c[2, 0]), 3 * (c[3, 1] - c[2, 1])
        d20x, d20y = 2 * (d11x - d10x), 2 * (d11y - d10y)
        d21x, d21y = 2 * (d12x - d11x), 2 * (d12y - d11y)
        for _ in range(2):                                  # slide every point to the nearest place on the curve
            run = 0.0
            for i in range(n):
                t = u[i]
                mt = 1 - t
                b0, b1, b2, b3 = mt * mt * mt, 3 * t * mt * mt, 3 * t * t * mt, t * t * t
                ex = b0 * c[0, 0] + b1 * c[1, 0] + b2 * c[2, 0] + b3 * c[3, 0] - px[i]
                ey = b0 * c[0, 1] + b1 * c[1, 1] + b2 * c[2, 1] + b3 * c[3, 1] - py[i]
                gx = mt * mt * d10x + 2 * mt * t * d11x + t * t * d12x
                gy = mt * mt * d10y + 2 * mt * t * d11y + t * t * d12y
                hx = mt * d20x + t * d21x
                hy = mt * d20y + t * d21y
                num = ex * gx + ey * gy
                den = gx * gx + gy * gy + ex * hx + ey * hy
                if abs(den) < 1e-12:
                    den = 1.0
                v = t - num / den
                if v < 0.0:
                    v = 0.0
                elif v > 1.0:
                    v = 1.0
                if i == 0:
                    v = 0.0
                elif i == n - 1:
                    v = 1.0
                if v < run:
                    v = run
                run = v
                u[i] = v
        e = 0.0
        mind = 1e300
        for i in range(n):
            t = u[i]
            mt = 1 - t
            b0, b1, b2, b3 = mt * mt * mt, 3 * t * mt * mt, 3 * t * t * mt, t * t * t
            ex = b0 * c[0, 0] + b1 * c[1, 0] + b2 * c[2, 0] + b3 * c[3, 0] - px[i]
            ey = b0 * c[0, 1] + b1 * c[1, 1] + b2 * c[2, 1] + b3 * c[3, 1] - py[i]
            d = ex * ex + ey * ey
            if d > e:
                e = d
            gx = mt * mt * d10x + 2 * mt * t * d11x + t * t * d12x
            gy = mt * mt * d10y + 2 * mt * t * d11y + t * t * d12y
            dd = gx * tx[i] + gy * ty[i]
            if dd < mind:
                mind = dd
        e = np.sqrt(e)
        if okc and mind >= 0:                               # usable: does not run backwards or loop
            if e < best_e - 1e-4:
                stall = 0
            else:
                stall += 1
            if e < best_e:
                best_e = e
                for a in range(4):
                    best[a, 0], best[a, 1] = c[a, 0], c[a, 1]
        else:
            stall += 1
        if eps > 0 and (best_e <= eps or (it >= 3 and e > 12 * eps)):
            break
        if stall >= 2 and it >= 3:
            break
        w_t = mu
    return best, best_e


@njit(cache=True, nogil=True)
def _use(g, has_g, n):
    """Fit on the exactly measured points when there are enough of them. -> (use them?, how many)"""
    if not has_g:
        return False, 0
    k = 0
    for i in range(n):
        if g[i]:
            k += 1
    return k >= max(4.0, 0.5 * n), k


@njit(cache=True, nogil=True)
def ok(dev, g, has_g, tol, rough):
    """Same rule as shapes._ok_py: exactly measured points within tol (a few strays up to 3 tol),
    the others only roughly."""
    n = dev.shape[0]
    use, k = _use(g, has_g, n)
    if use:
        dmax, omax = -1.0, -1.0
        for i in range(n):
            if g[i]:
                if dev[i] > dmax:
                    dmax = dev[i]
            elif dev[i] > omax:
                omax = dev[i]
        if dmax > 3.0 * tol:
            return False
        if k < n and omax > rough:
            return False
        if dmax <= tol:
            return True
        if k >= 50:
            d = np.empty(k)
            j = 0
            for i in range(n):
                if g[i]:
                    d[j] = dev[i]
                    j += 1
            d.sort()
            return d[int(0.98 * k)] <= tol
        return False
    mx = -1.0
    for i in range(n):
        if dev[i] > mx:
            mx = dev[i]
    if mx > rough:
        return False
    return mx <= (2.2 * tol if has_g else tol)


@njit(cache=True, nogil=True)
def line_fit(Q, g, has_g):
    """-> point on the line (x, y), direction (x, y), distance of every point. Same as shapes._line_fit_py."""
    n = Q.shape[0]
    dev = np.empty(n)
    if n == 0:
        return 0.0, 0.0, 1.0, 0.0, dev
    use, k = _use(g, has_g, n)
    sx, sy, cnt = 0.0, 0.0, 0
    for i in range(n):
        if (not use) or g[i]:
            sx += Q[i, 0]
            sy += Q[i, 1]
            cnt += 1
    cx, cy = sx / cnt, sy / cnt
    sxx, syy, sxy = 0.0, 0.0, 0.0
    for i in range(n):
        if (not use) or g[i]:
            dx, dy = Q[i, 0] - cx, Q[i, 1] - cy
            sxx += dx * dx
            syy += dy * dy
            sxy += dx * dy
    th = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    vx, vy = np.cos(th), np.sin(th)
    if (Q[n - 1, 0] - Q[0, 0]) * vx + (Q[n - 1, 1] - Q[0, 1]) * vy < 0:
        vx, vy = -vx, -vy
    for i in range(n):
        dev[i] = abs((Q[i, 0] - cx) * -vy + (Q[i, 1] - cy) * vx)
    return cx, cy, vx, vy, dev


@njit(cache=True, nogil=True)
def circle_fit(Q, g, has_g):
    """-> (found?, centre x, y, radius, distance of every point). Same as shapes._circle_fit_py."""
    n = Q.shape[0]
    dev = np.empty(n)
    use, k = _use(g, has_g, n)
    m = k if use else n
    if m < 1:
        return False, 0.0, 0.0, 0.0, dev
    x, y = np.empty(m), np.empty(m)
    j = 0
    for i in range(n):
        if (not use) or g[i]:
            x[j], y[j] = Q[i, 0], Q[i, 1]
            j += 1
    xm, ym = 0.0, 0.0
    for i in range(m):
        xm += x[i]
        ym += y[i]
    xm /= m
    ym /= m
    suu, svv, suv, s3u, suvv, s3v, svuu = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for i in range(m):
        u, v = x[i] - xm, y[i] - ym
        suu += u * u
        svv += v * v
        suv += u * v
        s3u += u * u * u
        suvv += u * v * v
        s3v += v * v * v
        svuu += v * u * u
    det = suu * svv - suv * suv
    if abs(det) < 1e-9 * max(suu * svv, 1e-9):
        return False, 0.0, 0.0, 0.0, dev
    b0 = 0.5 * (s3u + suvv)
    b1 = 0.5 * (s3v + svuu)
    uc, vc = (b0 * svv - b1 * suv) / det, (b1 * suu - b0 * suv) / det
    r = np.sqrt(uc * uc + vc * vc + (suu + svv) / m)
    cx, cy = xm + uc, ym + vc
    J = np.empty((m, 3))
    rhs = np.empty(m)
    rcond = 2.220446049250313e-16 * max(m, 3)
    for _ in range(4):                                      # geometric refinement
        small = False
        for i in range(m):
            dx, dy = x[i] - cx, y[i] - cy
            dd = np.sqrt(dx * dx + dy * dy)
            if not (dd >= 1e-9):
                small = True
                break
            J[i, 0], J[i, 1], J[i, 2] = -dx / dd, -dy / dd, -1.0
            rhs[i] = -(dd - r)
        if small or not np.isfinite(r):
            break
        dlt = np.linalg.lstsq(J, rhs, rcond)[0]
        cx, cy, r = cx + dlt[0], cy + dlt[1], r + dlt[2]
        if not np.isfinite(r) or r <= 0 or r > 1e5 or not (np.isfinite(cx) and np.isfinite(cy)):
            return False, 0.0, 0.0, 0.0, dev
    for i in range(n):
        dev[i] = abs(np.sqrt((Q[i, 0] - cx) ** 2 + (Q[i, 1] - cy) ** 2) - r)
    return True, cx, cy, r, dev


@njit(cache=True, nogil=True)
def _line_ok(seg, gs, a, b, tol, rough):
    Q, g = seg[a:b + 1], gs[a:b + 1]
    cx, cy, vx, vy, dev = line_fit(Q, g, True)
    return ok(dev, g, True, tol, rough)


@njit(cache=True, nogil=True)
def line_cands(seg, gs, cum, ia, ib, min_n, stepn, lmin, tol, rough):
    """Candidate straight stretches inside seg[ia..ib] (the search loop of shapes._line_runs): rows (first, last)."""
    out = np.empty((max(1, ib - ia + 1), 2), np.int64)
    k = 0
    n = ib + 1
    s = ia
    while s < ib - min_n:
        e = s                                               # largest e so that s..e is a line (gallop + bisect)
        lo = s + min_n
        if lo < n and _line_ok(seg, gs, s, lo, tol, rough):
            step = min_n
            hi = lo
            bad = -1
            while True:
                nx = min(hi + step, n - 1)
                if nx == hi:
                    break
                if _line_ok(seg, gs, s, nx, tol, rough):
                    hi = nx
                    step *= 2
                else:
                    bad = nx
                    break
            while bad >= 0 and bad - hi > 1:
                mid = (hi + bad) // 2
                if _line_ok(seg, gs, s, mid, tol, rough):
                    hi = mid
                else:
                    bad = mid
            e = hi
        if e > s and cum[e] - cum[s] >= lmin:
            out[k, 0], out[k, 1] = s, e
            k += 1
            s = e
        else:
            s += stepn
    return out[:k]


@njit(cache=True, nogil=True)
def cubic_closest(c, vx, vy):
    """Closest point of a cubic curve (4 control points) to (vx, vy) -> (parameter, x, y).
    Same search as shapes.p_point_param: 65 samples, then three rounds of 17 around the best one."""
    lo, hi = 0.0, 1.0
    num = 65
    bt, bx, by = 0.0, c[0, 0], c[0, 1]
    for rnd in range(4):
        step = (hi - lo) / (num - 1)
        bi = 0
        bd = np.inf
        for i in range(num):
            t = hi if i == num - 1 else i * step + lo
            mt = 1 - t
            b0, b1, b2, b3 = mt * mt * mt, 3 * mt * mt * t, 3 * mt * t * t, t * t * t
            x = b0 * c[0, 0] + b1 * c[1, 0] + b2 * c[2, 0] + b3 * c[3, 0]
            y = b0 * c[0, 1] + b1 * c[1, 1] + b2 * c[2, 1] + b3 * c[3, 1]
            d = (x - vx) * (x - vx) + (y - vy) * (y - vy)
            if d < bd:
                bd, bi, bt, bx, by = d, i, t, x, y
        i0, i1 = max(bi - 1, 0), min(bi + 1, num - 1)
        nlo = i0 * step + lo
        nhi = hi if i1 == num - 1 else i1 * step + lo
        lo, hi = nlo, nhi
        num = 17
    return bt, bx, by


@njit(cache=True, nogil=True, parallel=True)
def nearest_idx(up, lut):
    """Palette index of every pixel (64 x 64 x 64 colour table)."""
    H, W = up.shape[0], up.shape[1]
    out = np.empty((H, W), np.int32)
    for i in prange(H):
        for j in range(W):
            out[i, j] = lut[((np.int64(up[i, j, 0]) >> 2) << 12) | ((np.int64(up[i, j, 1]) >> 2) << 6)
                            | (np.int64(up[i, j, 2]) >> 2)]
    return out


@njit(cache=True, nogil=True, parallel=True)
def label_core(up, hard, pal, sx, sy, thr_d, thr_g):
    """Per pixel: is it a flat area of its nearest palette colour (near that colour, no slope)?
    Also the products of the slopes (for the edge direction). Same single-precision maths, in the same order,
    as the NumPy lines in shapes.label_fine. sx / sy = Sobel slopes of the blurred picture (not yet scaled)."""
    H, W = up.shape[0], up.shape[1]
    core = np.empty((H, W), np.bool_)
    jxx = np.empty((H, W), np.float32)
    jyy = np.empty((H, W), np.float32)
    jxy = np.empty((H, W), np.float32)
    e = np.float32(0.125)
    for i in prange(H):
        for j in range(W):
            k = hard[i, j]
            d0 = np.float32(up[i, j, 0]) - pal[k, 0]
            d1 = np.float32(up[i, j, 1]) - pal[k, 1]
            d2 = np.float32(up[i, j, 2]) - pal[k, 2]
            dd = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            x0, x1, x2 = sx[i, j, 0] * e, sx[i, j, 1] * e, sx[i, j, 2] * e
            y0, y1, y2 = sy[i, j, 0] * e, sy[i, j, 1] * e, sy[i, j, 2] * e
            a = x0 * x0 + x1 * x1 + x2 * x2
            b = y0 * y0 + y1 * y1 + y2 * y2
            c = x0 * y0 + x1 * y1 + x2 * y2
            jxx[i, j], jyy[i, j], jxy[i, j] = a, b, c
            core[i, j] = (np.float64(dd) < thr_d) and (np.float64(np.sqrt(a + b)) < thr_g)
    return core, jxx, jyy, jxy


@njit(cache=True, nogil=True)
def _root(parent, a):
    r = a
    while parent[r] != r:
        r = parent[r]
    while parent[a] != r:                                   # shorten the way for next time
        nx = parent[a]
        parent[a] = r
        a = nx
    return r


@njit(cache=True, nogil=True)
def regions4(lab):
    """Connected regions of equal label (touching by a side). Numbered 1, 2, ... in reading order of each region's
    first pixel (the same numbering scikit-image gives). -> (region map, area of every region)."""
    H, W = lab.shape
    reg = np.empty((H, W), np.int32)
    cap = max(1024, (H * W) // 8)
    parent = np.empty(cap + 1, np.int32)
    n = 0
    for i in range(H):
        for j in range(W):
            v = lab[i, j]
            up = i > 0 and lab[i - 1, j] == v
            left = j > 0 and lab[i, j - 1] == v
            if up and left:
                a, b = reg[i - 1, j], reg[i, j - 1]
                if a != b:
                    a, b = _root(parent, a), _root(parent, b)
                    if a < b:
                        parent[b] = a
                    elif b < a:
                        parent[a] = b
                        a = b
                reg[i, j] = a
            elif up:
                reg[i, j] = reg[i - 1, j]
            elif left:
                reg[i, j] = reg[i, j - 1]
            else:
                n += 1
                if n > cap:                                 # more first-pass numbers than expected: make room
                    cap *= 2
                    bigger = np.empty(cap + 1, np.int32)
                    bigger[:n] = parent[:n]
                    parent = bigger
                parent[n] = n
                reg[i, j] = n
    newid = np.zeros(n + 1, np.int32)
    cnt = 0
    for i in range(H):
        for j in range(W):
            r = _root(parent, reg[i, j])
            if newid[r] == 0:
                cnt += 1
                newid[r] = cnt
            reg[i, j] = newid[r]
    area = np.zeros(cnt + 1, np.int64)
    for i in range(H):
        for j in range(W):
            area[reg[i, j]] += 1
    return reg, area


@njit(cache=True, nogil=True)
def small_mask(reg, area, min_area):
    """1 where the pixel's region is smaller than min_area. -> (mask, how many such pixels)"""
    H, W = reg.shape
    out = np.empty((H, W), np.uint8)
    k = 0
    for i in range(H):
        for j in range(W):
            if area[reg[i, j]] < min_area:
                out[i, j] = 1
                k += 1
            else:
                out[i, j] = 0
    return out, k


@njit(cache=True, nogil=True)
def fill_small(labels, other, fown, small, near):
    """Small patches take the label of the nearest pixel outside them (near = that pixel's number). In place."""
    H, W = labels.shape
    mx = 0
    for i in range(H):
        for j in range(W):
            if near[i, j] > mx:
                mx = near[i, j]
    lut = np.zeros(mx + 1, labels.dtype)
    for i in range(H):
        for j in range(W):
            if small[i, j] == 0:
                lut[near[i, j]] = labels[i, j]
    for i in range(H):
        for j in range(W):
            if small[i, j] != 0:
                labels[i, j] = lut[near[i, j]]
                other[i, j] = -1
                fown[i, j] = 1.0


def warm_up():
    """Compile (or load from disk) before the first real picture."""
    if HAVE:
        P = np.array([[0.0, 0.0], [1.0, 0.4], [2.0, 0.6], [3.0, 0.5], [4.0, 0.0], [5.0, -0.7], [6.0, -1.6]])
        g = np.ones(len(P), np.bool_)
        fit1(P, False, 0.0, 0.0, False, 0.0, 0.0, 0.0, 12, 0.08)
        fit1(P, True, 1.0, 0.0, True, -1.0, 0.0, 0.1, 12, 0.08)
        d = line_fit(P, g, True)[4]
        ok(d, g, True, 0.1, 0.3)
        circle_fit(P, g, True)
        cum = np.arange(len(P), dtype=np.float64)
        line_cands(P, g, cum, 0, len(P) - 1, 4, 1, 4.0, 0.1, 0.3)
        cubic_closest(np.ascontiguousarray(P[:4]), 1.0, 1.0)
        up = np.zeros((4, 4, 3), np.uint8)
        hard = nearest_idx(up, np.zeros(1 << 18, np.int32))
        f = np.zeros((4, 4, 3), np.float32)
        label_core(up, hard, np.zeros((2, 3), np.float32), f, f, 18.0, 2.5)
        lab = np.zeros((4, 4), np.int32)
        lab[1, 1] = 1
        reg, area = regions4(lab)
        sm, k = small_mask(reg, area, 2.0)
        fill_small(lab, np.zeros((4, 4), np.int16), np.ones((4, 4), np.float32), sm, np.ones((4, 4), np.int32))
