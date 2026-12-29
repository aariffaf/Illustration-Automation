"""refit.py : SEAM-FREE gradients. All gradient stop colours of all regions are solved TOGETHER (one sparse least-squares):
    data  : every pixel's vector colour = the picture's colour                       (weight 1)
    seams : across every border between two regions, the vector's colour STEP = the picture's step   (weight LAM)
            -> where the picture is smooth the two gradients meet at the same colour (no visible line);
               where the picture has a real edge, the edge stays.
Shapes, gradient directions and stop positions stay as fitted; only colours move (and flat regions of >= 30 px get a
linear gradient so they can take part). Stops are linear in the unknowns, so this is exact, not iterative."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

LAM = 3.0
MU = 1e-3


def _plane_dir(px, py, C):
    n = len(C)
    A = np.stack([np.ones(n), px - px.mean(), py - py.mean()], 1)
    beta, *_ = np.linalg.lstsq(A, C, rcond=None)
    _, _, vt = np.linalg.svd(beta[1:].T)
    return vt[0]


def refit(lab, target, fills, lam=LAM):
    """lab (h, w) region ids 0..R-1, target (h, w, 3) colours, fills (list of fit_fill dicts) -> new fills, info"""
    h, w = lab.shape
    R = len(fills)
    f = lab.ravel()
    order = np.argsort(f, kind="stable")
    bounds = np.searchsorted(f[order], np.arange(R + 1))
    ys, xs = np.divmod(order, w)
    T = target.reshape(-1, 3).astype(np.float64)
    # per region: stop positions + a function pixel -> t ; unknown offset
    i0 = np.zeros(h * w, np.int64); i1 = np.zeros(h * w, np.int64); a1 = np.zeros(h * w)
    new, off, x0 = [], 0, []
    for r in range(R):
        s0, s1 = bounds[r], bounds[r + 1]
        idx = order[s0:s1]
        px, py = xs[s0:s1] + 0.5, ys[s0:s1] + 0.5
        F = dict(fills[r])
        n = s1 - s0
        if F["kind"] == "flat" and n >= 30:
            d = _plane_dir(px, py, T[idx])
            t = px * d[0] + py * d[1]
            t0, t1 = np.percentile(t, 1), np.percentile(t, 99)
            if t1 - t0 >= 2:
                pos = [0.0, 0.5, 1.0] if n >= 400 else [0.0, 1.0]
                F = {"kind": "linear", "d": d, "t0": t0, "t1": t1, "stops": [(p, F["color"]) for p in pos]}
        if F["kind"] == "flat":
            i0[idx] = i1[idx] = off; a1[idx] = 0.0
            x0.append(np.asarray(F["color"], float)); F["_n"] = 1
        else:
            if F["kind"] == "linear":
                tn = (px * F["d"][0] + py * F["d"][1] - F["t0"]) / max(F["t1"] - F["t0"], 1e-9)
            else:
                tn = np.hypot(px - F["c"][0], py - F["c"][1]) / max(F["r"], 1e-9)
            tn = np.clip(tn, 0, 1)
            pos = np.array([s[0] for s in F["stops"]])
            if len(pos) == 2 and n >= 400:          # room for a bend
                F["stops"] = [F["stops"][0], (0.5, (np.asarray(F["stops"][0][1]) + np.asarray(F["stops"][1][1])) / 2), F["stops"][1]]
                pos = np.array([0.0, 0.5, 1.0])
            j = np.clip(np.searchsorted(pos, tn, side="right") - 1, 0, len(pos) - 2)
            a = (tn - pos[j]) / np.maximum(pos[j + 1] - pos[j], 1e-9)
            i0[idx] = off + j; i1[idx] = off + j + 1; a1[idx] = np.clip(a, 0, 1)
            x0.extend(np.asarray(s[1], float) for s in F["stops"]); F["_n"] = len(pos)
        F["_off"] = off; off += F["_n"]
        new.append(F)
    n_unk = off
    N = h * w
    rows = np.arange(N)
    # data rows: colour(p) = (1-a) x[i0] + a x[i1]
    D = sp.csr_matrix((np.r_[1 - a1, a1], (np.r_[rows, rows], np.r_[i0, i1])), shape=(N, n_unk))
    # seam rows: colour(p) - colour(q) = target(p) - target(q) for neighbours in different regions
    pairs = []
    P = np.arange(N).reshape(h, w)
    for pa, pb in ((P[:, :-1], P[:, 1:]), (P[:-1], P[1:])):
        m = lab.ravel()[pa.ravel()] != lab.ravel()[pb.ravel()]
        pairs.append(np.stack([pa.ravel()[m], pb.ravel()[m]], 1))
    pq = np.concatenate(pairs)
    p, q = pq[:, 0], pq[:, 1]
    M = len(pq)
    rr = np.arange(M)
    S = sp.csr_matrix((lam * np.r_[1 - a1[p], a1[p], -(1 - a1[q]), -a1[q]],
                       (np.r_[rr, rr, rr, rr], np.r_[i0[p], i1[p], i0[q], i1[q]])), shape=(M, n_unk))
    X0 = np.array(x0)
    AtA = (D.T @ D + S.T @ S + MU * N / n_unk * sp.identity(n_unk)).tocsc()
    rhs = D.T @ T + S.T @ (lam * (T[p] - T[q])) + MU * N / n_unk * X0
    X = np.column_stack([spsolve(AtA, rhs[:, c]) for c in range(3)])
    X = np.clip(X, 0, 255)
    for F in new:
        o, k = F.pop("_off"), F.pop("_n")
        if F["kind"] == "flat":
            F["color"] = X[o]
        else:
            F["stops"] = [(float(F["stops"][i][0]), X[o + i]) for i in range(k)]
    before = np.abs(T[p] - T[q]).mean()
    return new, {"unknowns": n_unk, "seam_pairs": M}
