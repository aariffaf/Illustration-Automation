"""regrad.py : HYBRID PROTOTYPE (outside the app) — shapes with gradient fills instead of bands of flat colour.

    picture -> texture-calmed copy -> fine colour patches (many, like today)
            -> MERGE neighbours when ONE smooth colour slope explains both  (boundary vs transition;
               the SGLIVE idea "a ramp is not an edge", done with exact moment sums instead of a renderer loop)
            -> per region: best of flat / linear gradient / radial gradient, stops fitted to the pixels
            -> outlines traced once from the region map (VTracer, as the app does) -> SVG with <linearGradient> /
               <radialGradient> fills

usage: regrad.py [crop-filter] [T=4] [K=40] [tag=regrad]
  T  allowed extra colour error per pixel (RGB levels) when two regions are joined under one slope
  K  colours of the first fine split
"""
import heapq, json, math, os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2, vtracer, re
from PIL import Image
from skimage.measure import label as cc_label
from vtrace import engine

CROPS = r"C:\Aariff\Vector_Tracer\samples\botanical\crops"
OUT = r"C:\Aariff\Vector_Tracer\dev\grad\out"
INK_T = 0.42       # soft-mask level of the ink paths (lower = fuller lines)
AMIN = 12          # crumbs smaller than this many px join a neighbour (unless strongly different)
SPECK = 22.0        # RGB levels: a crumb this different from its neighbour is a real detail (ink), not noise
from numba import njit


@njit(cache=True)
def _mode_filter(lab, r):
    """each pixel takes the most common label around it (radius r): ragged pixel steps on borders go away."""
    h, w = lab.shape
    out = lab.copy()
    buf = np.empty((2 * r + 1) ** 2, np.int64)
    for y in range(h):
        for x in range(w):
            k = 0
            same = True
            c = lab[y, x]
            for dy in range(-r, r + 1):
                yy = min(max(y + dy, 0), h - 1)
                for dx in range(-r, r + 1):
                    xx = min(max(x + dx, 0), w - 1)
                    v = lab[yy, xx]
                    buf[k] = v; k += 1
                    if v != c:
                        same = False
            if same:
                continue
            best, bc = c, 0
            for i in range(k):
                cnt = 0
                for j in range(k):
                    if buf[j] == buf[i]:
                        cnt += 1
                if cnt > bc or (cnt == bc and buf[i] == c):
                    bc, best = cnt, buf[i]
            out[y, x] = best
    return out


def smooth_borders(lab, r=1, passes=3, up=2):  # passes: P['border_passes']
    """2x finer map + 3x3 majority vote: pixel steps on borders round off; a line 1 px wide (2 px here) survives."""
    big = cv2.resize(lab.astype(np.int32), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST).astype(np.int64)
    for _ in range(passes):
        big = _mode_filter(big, r)
    return big


# ------------------------------------------------------------------ 0. ink lines = their own layer
def ink_mask(rgb, strength=30, width=7, min_px=20):
    """thin dark lines (engraved outlines, veins drawn in ink): darker than their surroundings within `width` px."""
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k)
    m = (bh > strength).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[cc]


def fill_from_sides(rgb, mask):
    """line pixels take the colour of the nearest pixel outside the line: a clean split in the middle, no blends."""
    if not mask.any():
        return rgb
    _, near = cv2.distanceTransformWithLabels(mask.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    good = ~mask
    flat = rgb.reshape(-1, 3)
    lut = np.zeros((int(near.max()) + 1, 3), np.uint8)
    lut[near[good]] = flat[good.ravel()]
    out = rgb.copy()
    out[mask] = lut[near[mask]]
    return out


def ink_layer(rgb, mask, up, groups=3):
    """mask -> a few dark compound paths, one per ink colour (k-means), traced at up x."""
    if not mask.any():
        return "", 0
    h, w = mask.shape
    px = rgb[mask].astype(np.float32)
    k = int(min(groups, max(1, len(px) // 200)))
    _, lbl, cent = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2,
                              cv2.KMEANS_PP_CENTERS)
    lm = np.full((h, w), -1, np.int32)
    lm[mask] = lbl.ravel()
    out, n = [], 0
    for g in np.argsort(-cent.sum(1)):          # lighter inks first, darkest on top
        m1 = (lm == g).astype(np.float32)
        soft = cv2.resize(cv2.GaussianBlur(m1, (0, 0), 0.5), (w * up, h * up), interpolation=cv2.INTER_LINEAR)
        v = np.where(soft > INK_T, 0, 255).astype(np.uint8)
        cfg = vtracer.Config(clustering="bw", mode="spline", filter_speckle=4, corner_threshold=60,
                             length_threshold=6.0, splice_threshold=45, path_precision=2)
        svg = cfg.convert_pixels(np.dstack([v, v, v, np.full_like(v, 255)]).tobytes(), w * up, h * up)
        for p_ in re.findall(r"<path [^>]*/>", svg):
            out.append(re.sub(r'fill="#[0-9a-fA-F]{6}"', f'fill="{hexc(cent[g])}"', p_)); n += 1
    return "\n".join(out), n


# ------------------------------------------------------------------ 1. calm the print texture, keep edges
def calm(rgb, passes=2, sc=18):
    s = rgb
    for _ in range(passes):
        s = cv2.bilateralFilter(s, 7, sc, 4)
    return s


# ------------------------------------------------------------------ 2. fine split (what the app does today)
def fine_split(sm, K, mde=2.5, pre=6, parts=None):
    pal = engine.pick_palette(engine.to_lab(sm), K, mde)
    lab = engine.assign(sm, pal)
    if pre > 0:
        lab = engine.remove_specks(lab, len(pal), pre)          # crumbs of < 6 px join a neighbour first (speed)
    if parts is not None:       # STEP 1 parts (MobileSAM): a patch never spans two parts
        lab = lab.astype(np.int64) * (int(parts.max()) + 1) + parts
    reg = cc_label(lab + 1, connectivity=1, background=0) - 1
    return reg.astype(np.int64)


# ------------------------------------------------------------------ 3. merge by "one smooth slope fits both"
DEG = 1     # colour model of the merge test: 1 = flat slope a+bx+cy (proto); 2 = curved (quadratic) ramp
MONO = lambda d: [(i, k - i) for k in range(0, d + 1) for i in range(k, -1, -1)]   # x^i y^j, i+j <= d


class Moments:
    """per region sums for an exact least-squares fit of colour = polynomial of degree DEG in x, y (each channel).
    DEG 1 stores exactly what the first prototype stored (n Sx Sy Sxx Sxy Syy)."""

    def __init__(self, reg, img, S):
        n = int(reg.max()) + 1
        h, w = reg.shape
        yy, xx = np.mgrid[0:h, 0:w]
        X, Y = (xx / S).ravel(), (yy / S).ravel()
        f = reg.ravel()
        C = img.reshape(-1, 3).astype(np.float64)
        bc = lambda v: np.bincount(f, weights=v, minlength=n)
        self.n = np.bincount(f, minlength=n).astype(np.float64)
        self.G = np.stack([self.n if (i, j) == (0, 0) else bc(X ** i * Y ** j) for i, j in MONO(2 * DEG)], 1)
        basis = MONO(DEG)
        self.B = np.stack([np.stack([bc(X ** i * Y ** j * C[:, c]) for i, j in basis], 1) for c in range(3)], 2)
        self.Q = np.stack([bc(C[:, c] ** 2) for c in range(3)], 1).sum(1)


def _gram_index(deg):
    mono = {e: k for k, e in enumerate(MONO(2 * deg))}
    basis = MONO(deg)
    return np.array([[mono[(a[0] + b[0], a[1] + b[1])] for b in basis] for a in basis])


_GI = {1: _gram_index(1), 2: _gram_index(2)}


def gram(g, deg=None):
    deg = deg or DEG
    G = g[_GI[deg]]
    return G + 1e-7 * max(g[0], 1.0) * np.eye(len(G))


def fit(g, B, Q):
    """-> (beta (nb x 3), SSE). Small regions fall back to the mean colour (DEG 2: to the flat slope below 30 px)."""
    nb = B.shape[0]
    beta = np.zeros((nb, 3))
    if g[0] < 6:
        beta[0] = B[0] / max(g[0], 1e-9)
    elif DEG == 2 and g[0] < 30:
        beta[:3] = np.linalg.solve(gram(g, 1), B[:3])
    else:
        beta = np.linalg.solve(gram(g), B)
    return beta, Q - (B * beta).sum()


def sse_under(g, B, Q, beta):
    G = gram(g)
    return Q - 2 * (B * beta).sum() + (beta * (G @ beta)).sum()


def merge_regions(reg, img, T, a_min, parts=None):
    h, w = reg.shape
    M = Moments(reg, img, max(h, w))
    n = len(M.n)
    G, B, Q = M.G.copy(), M.B.copy(), M.Q.copy()
    own = np.zeros(n)
    for i in range(n):
        own[i] = fit(G[i], B[i], Q[i])[1]
    # neighbours + shared border length
    pairs = np.concatenate([np.stack([reg[:, :-1].ravel(), reg[:, 1:].ravel()], 1),
                            np.stack([reg[:-1].ravel(), reg[1:].ravel()], 1)])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs.sort(1)
    up, cnt = np.unique(pairs, axis=0, return_counts=True)
    nb = [dict() for _ in range(n)]
    for (a, b), c in zip(up, cnt):
        nb[a][b] = c; nb[b][a] = c
    ver = np.zeros(n, np.int64)
    parent = np.arange(n)
    rp = np.zeros(n, np.int64)
    if parts is not None:
        rp[reg.ravel()] = parts.ravel()       # every patch lies in one part (fine_split made sure)
    T2 = T * T
    SPECK2 = SPECK * SPECK

    def cost(a, b):
        gU, BU, QU = G[a] + G[b], B[a] + B[b], Q[a] + Q[b]
        beta, sU = fit(gU, BU, QU)
        small = min(G[a][0], G[b][0]) < a_min
        if rp[a] != rp[b] and not small:
            return None             # two different objects (petals, feathers) are never joined; crumbs may cross
        for r in (a, b):
            ex = sse_under(G[r], B[r], Q[r], beta) - own[r]
            lim = T2
            if small and G[r][0] < a_min:
                lim = SPECK2        # a crumb joins unless it is strongly different (ink line pieces stay)
            if ex / (3 * G[r][0]) > lim:
                return None
        return sU - own[a] - own[b]

    heap = []
    for a in range(n):
        for b in nb[a]:
            if a < b:
                c = cost(a, b)
                if c is not None:
                    heap.append((c, a, b, 0, 0))
    heapq.heapify(heap)
    merges = 0
    while heap:
        c, a, b, va, vb = heapq.heappop(heap)
        if parent[a] != a or parent[b] != b or ver[a] != va or ver[b] != vb:
            continue
        # b goes into a
        G[a] += G[b]; B[a] += B[b]; Q[a] += Q[b]
        own[a] = fit(G[a], B[a], Q[a])[1]
        parent[b] = a
        ver[a] += 1
        for k, L in nb[b].items():
            if k == a:
                continue
            nb[a][k] = nb[a].get(k, 0) + L
            nb[k][a] = nb[k].get(a, 0) + L
            nb[k].pop(b, None)
        nb[a].pop(b, None)
        nb[b] = {}
        merges += 1
        for k in nb[a]:
            cc = cost(a, k)
            if cc is not None:
                heapq.heappush(heap, (cc, min(a, k), max(a, k), ver[min(a, k)], ver[max(a, k)]))
    # resolve parents
    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
    lab = parent[reg]
    u, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(h, w), merges


# ------------------------------------------------------------------ 4. a gradient per region
def stops_from_profile(t, C, t0, t1, tol=3.0, max_stops=8):
    """1-D colour profile along t -> few stops (Douglas-Peucker on the colour curve)."""
    span = max(t1 - t0, 1e-6)
    nb = int(np.clip(span / 3, 2, 48))
    k = np.clip(((t - t0) / span * nb).astype(int), 0, nb - 1)
    cnt = np.bincount(k, minlength=nb)
    prof = np.stack([np.bincount(k, weights=C[:, c], minlength=nb) for c in range(3)], 1)
    ok = cnt > 0
    centres = (np.arange(nb) + 0.5) / nb
    if ok.sum() < 2:
        m = C.mean(0)
        return [(0.0, m), (1.0, m)]
    prof = prof[ok] / cnt[ok, None]
    xs = centres[ok]
    xs[0], xs[-1] = 0.0, 1.0            # stretch ends to the gradient's ends

    def dp(i, j, out, tl):
        if j <= i + 1:
            return
        a, b = prof[i], prof[j]
        tt = (xs[i + 1:j] - xs[i]) / max(xs[j] - xs[i], 1e-9)
        lin = a + (b - a) * tt[:, None]
        err = np.abs(prof[i + 1:j] - lin).max(1)
        m = int(err.argmax())
        if err[m] > tl:
            dp(i, i + 1 + m, out, tl); out.append(i + 1 + m); dp(i + 1 + m, j, out, tl)

    tl = tol
    while True:
        mids = []
        dp(0, len(xs) - 1, mids, tl)
        if len(mids) + 2 <= max_stops:
            break
        tl *= 1.5
    idx = [0] + sorted(mids) + [len(xs) - 1]
    return [(float(xs[i]), prof[i]) for i in idx]


def eval_stops(tn, stops):
    xs = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops])
    tn = np.clip(tn, 0, 1)
    return np.stack([np.interp(tn, xs, cs[:, c]) for c in range(3)], 1)


MANY_DIRS = False   # set by run(): P["dirs"]
MAX_STOPS = 8       # set by run(): P["stops"]


def fit_fill(px, py, C):
    """-> dict(kind=flat|linear|radial, ...), SSE"""
    mean = C.mean(0)
    best = ({"kind": "flat", "color": mean}, float(((C - mean) ** 2).sum()))
    n = len(C)
    if n < 40:
        return best
    # linear: direction of steepest colour change from the plane fit
    A = np.stack([np.ones(n), px - px.mean(), py - py.mean()], 1)
    beta, *_ = np.linalg.lstsq(A, C, rcond=None)
    Mx = beta[1:].T                     # 3 channels x 2
    _, s, vt = np.linalg.svd(Mx)
    dirs = [vt[0]]
    if MANY_DIRS and n >= 200:      # a curved ramp (light-dark-light) has no steepest slope: try 16 directions too
        dirs += [np.array([np.cos(a_), np.sin(a_)]) for a_ in np.linspace(0, np.pi, 16, endpoint=False)]
    lin = None
    for d in dirs:
        t = px * d[0] + py * d[1]
        t0, t1 = np.percentile(t, 1), np.percentile(t, 99)
        if t1 - t0 < 4:
            continue
        st = stops_from_profile(t, C, t0, t1, max_stops=MAX_STOPS)
        pred = eval_stops((t - t0) / (t1 - t0), st)
        e = float(((C - pred) ** 2).sum())
        if lin is None or e < lin[1]:
            lin = ({"kind": "linear", "d": d, "t0": t0, "t1": t1, "stops": st}, e)
    if lin is not None and lin[1] < best[1] * 0.85:
        best = lin
    # radial: centre from a bowl fitted to brightness
    Yl = C @ np.array([0.3, 0.59, 0.11])
    cx0, cy0 = px.mean(), py.mean()
    sc = max(px.std(), py.std(), 1.0)
    xr, yr = (px - cx0) / sc, (py - cy0) / sc
    A2 = np.stack([xr * xr + yr * yr, xr, yr, np.ones(n)], 1)
    q, *_ = np.linalg.lstsq(A2, Yl, rcond=None)
    if abs(q[0]) > 1e-3:
        cx, cy = cx0 + (-q[1] / (2 * q[0])) * sc, cy0 + (-q[2] / (2 * q[0])) * sc
        bw, bh = px.max() - px.min(), py.max() - py.min()
        if px.min() - 0.5 * bw <= cx <= px.max() + 0.5 * bw and py.min() - 0.5 * bh <= cy <= py.max() + 0.5 * bh:
            r = np.hypot(px - cx, py - cy)
            r1 = np.percentile(r, 99)
            if r1 >= 4:
                st = stops_from_profile(r, C, 0.0, r1, max_stops=MAX_STOPS)
                pred = eval_stops(r / r1, st)
                e = float(((C - pred) ** 2).sum())
                if e < best[1] * (0.85 if best[0]["kind"] == "flat" else 0.9):
                    best = ({"kind": "radial", "c": (cx, cy), "r": r1, "stops": st}, e)
    return best


# ------------------------------------------------------------------ 5. outlines + SVG
def hexc(c):
    c = np.clip(np.round(c), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def build_svg(lab, fills, w, h, up=1, lt=3.5, fspk=2):
    R = int(lab.max()) + 1
    W, H = w * up, h * up
    rng = np.random.default_rng(7)
    grid = rng.permutation(32 ** 3)[:R]                       # well separated id colours (step 8 per channel)
    idcol = np.stack([(grid >> 10) & 31, (grid >> 5) & 31, grid & 31], 1).astype(np.uint8) * 8 + 4
    img = idcol[lab]
    cfg = vtracer.Config(clustering="color-cluster", hierarchical="stacked", mode="spline", filter_speckle=fspk,
                         color_precision=8, layer_difference=1, corner_threshold=60, length_threshold=lt,
                         splice_threshold=45, path_precision=2)
    svg = cfg.convert_pixels(np.dstack([img, np.full((H, W), 255, np.uint8)]).tobytes(), W, H)
    key = {tuple(c): i for i, c in enumerate(idcol.astype(int))}
    keys = np.array(list(key.keys()))
    defs, used = [], {}

    def region_of(hx):
        c = np.array([int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)])
        j = int(((keys - c) ** 2).sum(1).argmin())
        return key[tuple(keys[j])]

    def repl(m):
        path = m.group(0)
        hx = re.search(r'fill="(#[0-9a-fA-F]{6})"', path).group(1)
        rid = region_of(hx)
        tx = re.search(r'transform="translate\(([-\d.]+),([-\d.]+)\)"', path)
        ox, oy = (float(tx.group(1)), float(tx.group(2))) if tx else (0.0, 0.0)
        f = fills[rid]
        if f["kind"] == "flat":
            fill = hexc(f["color"])
        else:
            gid = f"g{rid}"
            if gid not in used:
                used[gid] = 1
                stops = "".join(f'<stop offset="{o:.3f}" stop-color="{hexc(c)}"/>' for o, c in f["stops"])
                if f["kind"] == "linear":
                    d = f["d"]
                    x1, y1 = d[0] * f["t0"] * up, d[1] * f["t0"] * up
                    x2, y2 = d[0] * f["t1"] * up, d[1] * f["t1"] * up
                    # t = x*d0 + y*d1; the line from (x1,y1) to (x2,y2) runs along d with t0..t1 at its ends
                    defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{x1:.2f}" y1="{y1:.2f}" '
                                f'x2="{x2:.2f}" y2="{y2:.2f}">{stops}</linearGradient>')
                else:
                    cx, cy = f["c"][0] * up, f["c"][1] * up
                    defs.append(f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" cx="{cx:.2f}" cy="{cy:.2f}" '
                                f'r="{f["r"] * up:.2f}">{stops}</radialGradient>')
            fill = f"url(#{gid})"
        path = re.sub(r'fill="#[0-9a-fA-F]{6}"', f'fill="{fill}"', path)
        if tx:      # put the offset into the points so the user-space gradient lines up
            path = path.replace(tx.group(0), "")
            dm = re.search(r'd="([^"]*)"', path)
            parts = []
            for cmd, args in re.findall(r"([MmLlCcSsQqTtZzHhVv])([^MmLlCcSsQqTtZzHhVv]*)", dm.group(1)):
                nums = [float(v) for v in re.findall(r"-?(?:\d+\.?\d*|\.\d+)", args)]
                if cmd in "MLCSQT":          # absolute x,y pairs move; relative ones stay
                    nums = [v + (ox if i % 2 == 0 else oy) for i, v in enumerate(nums)]
                elif cmd == "H":
                    nums = [v + ox for v in nums]
                elif cmd == "V":
                    nums = [v + oy for v in nums]
                parts.append(cmd + ",".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in nums))
            path = path.replace(dm.group(0), f'd="{"".join(parts)}"')
        return path

    body = re.sub(r"<path [^>]*/>", repl, svg)
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {W} {H}">'
            + "\n<defs>" + "".join(defs) + "</defs>")
    body = re.sub(r"<svg [^>]*>", lambda m: head, body, count=1)
    return body, len(used)


# ------------------------------------------------------------------ run
# every knob of the prototype; DEFAULT = the "proto" result shown to the user (T=3, K=40, amin=150, speck=35, no ink)
DEFAULT = dict(T=3.0, K=40, mde=2.5, pre=6, amin=150, speck=35.0, calm=2, calm_sc=18, border_passes=3, lt=7.0, fspk=2)


def run(rgb, P=None, stages=None):
    """P: knobs (DEFAULT filled in). stages: a dict to receive the intermediate rasters (for diagnosis)."""
    global AMIN, SPECK
    P = {**DEFAULT, **(P or {})}
    cv2.setRNGSeed(1)       # cv2.kmeans uses OpenCV's global RNG: without this, results depend on earlier calls
    AMIN, SPECK = int(P["amin"]), float(P["speck"])
    global DEG, MANY_DIRS, MAX_STOPS
    DEG = int(P.get("deg", 1))
    MANY_DIRS = bool(P.get("dirs", 0))
    MAX_STOPS = int(P.get("stops", 8))
    t = time.perf_counter(); tm = {}
    h, w = rgb.shape[:2]
    sm = calm(rgb, int(P["calm"]), P["calm_sc"]); tm["calm"] = time.perf_counter() - t
    parts = P.get("parts_map")
    reg = fine_split(sm, int(P["K"]), P["mde"], int(P["pre"]), parts); tm["split"] = time.perf_counter() - t
    n0 = int(reg.max()) + 1
    lab, merges = merge_regions(reg, sm, P["T"], a_min=max(AMIN, int(h * w * 4e-5)), parts=parts)
    if P.get("merge2"):         # second merge: contour strips of one smooth panel -> one shape (merge2.py)
        from merge2 import merge2 as _merge2
        lab, _ = _merge2(lab, sm, cv2.GaussianBlur(rgb, (0, 0), 0.7), float(P.get("m2_step", 9.0)),
                         float(P.get("m2_slack", 1.5)))
    tm["merge"] = time.perf_counter() - t
    R = int(lab.max()) + 1
    order = np.argsort(lab.ravel(), kind="stable")
    bounds = np.searchsorted(lab.ravel()[order], np.arange(R + 1))
    ys, xs = np.divmod(order, w)
    C = sm.reshape(-1, 3)[order].astype(np.float64)
    fills, kinds = [], {"flat": 0, "linear": 0, "radial": 0}
    for r in range(R):
        s0, s1 = bounds[r], bounds[r + 1]
        f, _ = fit_fill(xs[s0:s1] + 0.5, ys[s0:s1] + 0.5, C[s0:s1])
        fills.append(f); kinds[f["kind"]] += 1
    if P.get("refit"):          # seam-free: all gradients solved together (refit.py)
        from refit import refit as _refit
        fills, _ = _refit(lab, sm, fills, float(P.get("refit_lam", 3.0)))
        kinds = {"flat": 0, "linear": 0, "radial": 0}
        for f_ in fills:
            kinds[f_["kind"]] += 1
    tm["fills"] = time.perf_counter() - t
    if stages is not None:
        def mean_paint(lb):
            n = int(lb.max()) + 1; f = lb.ravel()
            m = np.stack([np.bincount(f, weights=sm.reshape(-1, 3)[:, c].astype(float), minlength=n) for c in range(3)], 1)
            return (m / np.maximum(np.bincount(f, minlength=n), 1)[:, None])[lb].astype(np.uint8)
        fillr = np.zeros((h * w, 3))
        for r in range(R):
            s0, s1 = bounds[r], bounds[r + 1]
            fr = fills[r]; px, py = xs[s0:s1] + 0.5, ys[s0:s1] + 0.5
            if fr["kind"] == "flat":
                fillr[order[s0:s1]] = fr["color"]
            elif fr["kind"] == "linear":
                tt = (px * fr["d"][0] + py * fr["d"][1] - fr["t0"]) / (fr["t1"] - fr["t0"])
                fillr[order[s0:s1]] = eval_stops(tt, fr["stops"])
            else:
                fillr[order[s0:s1]] = eval_stops(np.hypot(px - fr["c"][0], py - fr["c"][1]) / fr["r"], fr["stops"])
        stages.update(lab=lab, reg=reg, calm=sm, fine=mean_paint(reg), merged=mean_paint(lab),
                      fills=np.clip(np.round(fillr), 0, 255).reshape(h, w, 3).astype(np.uint8))
    up = 2
    big = smooth_borders(lab, up=up, passes=int(P["border_passes"])); tm["borders"] = time.perf_counter() - t
    svg, ng = build_svg(big, fills, w, h, up, P["lt"], int(P["fspk"]))
    svg = svg.replace("</svg>", "\n</svg>")     # as the ink-layer version wrote it (byte-identical output)
    if P.get("under_fn") is not None:
        # sharp details (letters) will be drawn on top: let the gradient paint run on UNDER them, as if the letters
        # were not there (each covered pixel joins the nearest region outside), then draw the shapes again.
        from scipy.ndimage import distance_transform_edt
        mask = P["under_fn"](svg)
        if mask is not None and mask.any():
            _, (iy, ix) = distance_transform_edt(mask, return_indices=True)
            lab2 = lab[iy, ix]
            big = smooth_borders(lab2, up=up, passes=int(P["border_passes"]))
            svg, ng = build_svg(big, fills, w, h, up, P["lt"], int(P["fspk"]))
            svg = svg.replace("</svg>", "\n</svg>")
    tm["svg"] = time.perf_counter() - t
    info = {"fine_regions": n0, "regions": R, **kinds, "times": {k: round(v, 2) for k, v in tm.items()}}
    return svg, info


if __name__ == "__main__":
    # regrad.py [crop-filter] [tag=x] [any DEFAULT key=value ...]
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    flt = ([a for a in sys.argv[1:] if "=" not in a] or [""])[0]
    tag = kv.pop("tag", "regrad")
    P = {k: type(DEFAULT[k])(v) for k, v in kv.items()}
    for name in sorted(os.listdir(CROPS)):
        if not name.endswith(".png") or flt not in name:
            continue
        rgb = np.asarray(Image.open(os.path.join(CROPS, name)).convert("RGB"))
        t = time.perf_counter()
        svg, info = run(rgb, P)
        el = round(time.perf_counter() - t, 2)
        od = os.path.join(OUT, name[:-4]); os.makedirs(od, exist_ok=True)
        open(os.path.join(od, tag + ".svg"), "w", encoding="utf-8").write(svg)
        tp = os.path.join(od, "times.json")
        times = json.load(open(tp)) if os.path.exists(tp) else {}
        times[tag] = el; json.dump(times, open(tp, "w"), indent=1)
        print(f"{name:18s} {tag}: {el} s  {info}")
