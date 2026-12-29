"""merge2.py : SECOND MERGE - remove the 'contour-line strips'.
After the first merge, a smooth panel (a car door, a petal) is still cut into long strips, one per shade, because one
low-order colour formula cannot fit a long curved strip. A human draws the panel as ONE shape with ONE gradient.
Rule: two neighbours join when
  (1) their shared border is NOT a real edge in the picture (the picture is smooth across it), and
  (2) the union is still drawn well by ONE gradient: the best 1-D colour profile (many stops) along one of 12
      directions, or a radial profile, fits the union about as well as the two parts fit on their own.
Greedy, calmest borders first."""
import heapq
import numpy as np
import cv2

DIRS = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, np.pi, 12, endpoint=False)]


def profile_rms(px, py, C, bins=40):
    """RMS (per channel) of the best 1-D piecewise-linear profile along one of DIRS (bins-wide, = a gradient with
    many stops). Cheap: per-bin means, then error vs linear interpolation of the bin means."""
    best = np.inf
    n = len(C)
    if n < 20:
        return float(np.sqrt(((C - C.mean(0)) ** 2).mean()))
    for d in DIRS:
        t = px * d[0] + py * d[1]
        t0, t1 = t.min(), t.max()
        span = max(t1 - t0, 1e-6)
        nb = int(np.clip(span / 2.5, 2, bins))
        u = (t - t0) / span * (nb - 1)
        k = np.clip(np.floor(u).astype(int), 0, nb - 2)
        a = u - k
        # least squares for node colours with linear (hat) interpolation = what an SVG gradient does
        W = np.zeros((nb, nb))
        np.add.at(W, (k, k), (1 - a) ** 2); np.add.at(W, (k + 1, k + 1), a ** 2)
        np.add.at(W, (k, k + 1), (1 - a) * a); np.add.at(W, (k + 1, k), (1 - a) * a)
        rhs = np.zeros((nb, 3))
        np.add.at(rhs, k, (1 - a)[:, None] * C); np.add.at(rhs, k + 1, a[:, None] * C)
        W += 1e-6 * n / nb * np.eye(nb)
        nodes = np.linalg.solve(W, rhs)
        pred = (1 - a)[:, None] * nodes[k] + a[:, None] * nodes[k + 1]
        e = float(np.sqrt(((C - pred) ** 2).mean()))
        if e < best:
            best = e
    return best


def merge2(lab, img, edge_img, calm_step=9.0, slack=1.5, max_px=250000):
    """lab: region map after the first merge; img: the colours fitted (calmed picture); edge_img: picture used to
    decide whether a border is a real edge (lightly smoothed original). -> new lab, number of joins"""
    h, w = lab.shape
    R = int(lab.max()) + 1
    f = lab.ravel()
    order = np.argsort(f, kind="stable")
    bounds = np.searchsorted(f[order], np.arange(R + 1))
    pix = [order[bounds[r]:bounds[r + 1]] for r in range(R)]
    C = img.reshape(-1, 3).astype(np.float64)
    E = edge_img.reshape(-1, 3).astype(np.float64)
    X = (np.arange(h * w) % w).astype(np.float64) + 0.5
    Y = (np.arange(h * w) // w).astype(np.float64) + 0.5
    # border: per neighbouring pair, sum of picture steps across it and its length
    P = np.arange(h * w).reshape(h, w)
    step, length = {}, {}
    for pa, pb in ((P[:, :-1], P[:, 1:]), (P[:-1], P[1:])):
        a_, b_ = pa.ravel(), pb.ravel()
        m = f[a_] != f[b_]
        la, lb = f[a_][m], f[b_][m]
        s = np.abs(E[a_[m]] - E[b_[m]]).sum(1)
        key = np.minimum(la, lb).astype(np.int64) * (R + 1) + np.maximum(la, lb)
        u, inv = np.unique(key, return_inverse=True)
        ss = np.bincount(inv, weights=s); cc = np.bincount(inv)
        for k_, s_, c_ in zip(u.tolist(), ss.tolist(), cc.tolist()):
            step[k_] = step.get(k_, 0.0) + s_; length[k_] = length.get(k_, 0) + c_
    nb = [dict() for _ in range(R)]
    for k_, L in length.items():
        a, b = divmod(k_, R + 1)
        nb[a][b] = [step[k_], L]; nb[b][a] = nb[a][b]
    own = np.array([profile_rms(X[p], Y[p], C[p]) for p in pix])
    parent = np.arange(R); ver = np.zeros(R, np.int64)

    def cand(a, b):
        s, L = nb[a][b]
        if L < 3 or s / L > calm_step:                     # a real edge (or a touch at one pixel): never join
            return None
        na, nb_ = len(pix[a]), len(pix[b])
        if na + nb_ > max_px:
            return None
        u = np.concatenate([pix[a], pix[b]])
        e = profile_rms(X[u], Y[u], C[u])
        lim = np.sqrt((own[a] ** 2 * na + own[b] ** 2 * nb_) / (na + nb_)) + slack
        if e > lim:
            return None
        return (s / L, e)

    heap = []
    for a in range(R):
        for b in nb[a]:
            if a < b:
                c = cand(a, b)
                if c is not None:
                    heap.append((c[0], a, b, 0, 0, c[1]))
    heapq.heapify(heap)
    joins = 0
    while heap:
        _, a, b, va, vb, e = heapq.heappop(heap)
        if parent[a] != a or parent[b] != b or ver[a] != va or ver[b] != vb:
            continue
        pix[a] = np.concatenate([pix[a], pix[b]]); pix[b] = pix[b][:0]
        own[a] = e
        parent[b] = a; ver[a] += 1; joins += 1
        for k_, sl in nb[b].items():
            if k_ == a:
                continue
            if k_ in nb[a]:
                nb[a][k_] = [nb[a][k_][0] + sl[0], nb[a][k_][1] + sl[1]]
            else:
                nb[a][k_] = list(sl)
            nb[k_][a] = nb[a][k_]
            nb[k_].pop(b, None)
        nb[a].pop(b, None); nb[b] = {}
        for k_ in list(nb[a]):
            c = cand(a, k_)
            if c is not None:
                lo, hi = min(a, k_), max(a, k_)
                heapq.heappush(heap, (c[0], lo, hi, ver[lo], ver[hi], c[1]))
    for i in range(R):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
    u, inv = np.unique(parent[lab], return_inverse=True)
    return inv.reshape(h, w), joins
