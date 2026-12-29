import numpy as np, math


def _unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _bez(c, t):
    mt = 1 - t
    return ((mt ** 3)[:, None] * c[0] + (3 * mt * mt * t)[:, None] * c[1]
            + (3 * mt * t * t)[:, None] * c[2] + (t ** 3)[:, None] * c[3])


def _fit1(pts, t0, t1, eps=0.0, iters=12, mu=0.08):
    """One cubic curve from pts[0] to pts[-1]. t0 / t1 = the direction it must leave / arrive with
    (t1 points back into the curve), or None = free. -> (4 control points, largest miss).
    The points may slide along the curve while it is fitted (only the sideways miss counts), which
    finds the true curve in a few rounds."""
    n = len(pts)
    p0, p3 = pts[0], pts[-1]
    chord = float(np.linalg.norm(p3 - p0))
    a_ = t0 if t0 is not None else _unit(p3 - p0)
    b_ = t1 if t1 is not None else _unit(p0 - p3)
    simple = np.array([p0, p0 + a_ * chord / 3, p3 + b_ * chord / 3, p3])
    if n < 3:
        return simple, 0.0
    if n > 160:
        pts = pts[np.unique(np.linspace(0, n - 1, 160).round().astype(int))]
        n = len(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-9:
        return simple, 0.0
    u = np.r_[0.0, np.cumsum(seg)] / total
    T = np.gradient(pts, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    Nn = np.stack([-T[:, 1], T[:, 0]], 1)
    # unknowns: the two inner control points, or only how far they sit along a fixed direction
    cols = []                                               # (row of the control polygon, direction)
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
    for it in range(iters):
        b = [(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3]
        r0 = (b[0] + b[1])[:, None] * p0 + (b[2] + b[3])[:, None] * p3 - pts
        An = np.empty((n, m)); At = np.empty((n, m))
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
        okc = True
        if t0 is not None and x[0] < 0.01 * total:
            okc = False
        if t1 is not None and x[-1] < 0.01 * total:
            okc = False
        if np.linalg.norm(c[1] - p0) > 2.5 * total or np.linalg.norm(c[2] - p3) > 2.5 * total:
            okc = False
        if not okc:
            break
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
        mt = 1 - u
        B = _bez(c, u)
        B1 = (mt * mt)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u * u)[:, None] * d1[2]
        if float((B1 * T).sum(1).min()) < 0 or np.any(np.diff(u) < -1e-9):   # must not run backwards or loop
            break
        e = float(np.sqrt(((B - pts) ** 2).sum(1).max()))
        improved = e < best_e - 1e-4
        if e < best_e:
            best_c, best_e = c, e
        if best_e <= 0.35 * eps or (it >= 3 and not improved) or (it >= 2 and e > 30 * max(eps, 0.02)):
            break
        w_t = mu
    return best_c, best_e
