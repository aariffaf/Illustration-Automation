"""Photo -> drawing, second version (2026-12-25).

What changed against photo.py (which stays as the fallback):
  * a small picture is first enlarged / sharpened by a free AI model (enhance.py);
  * lines are the CENTRE lines of the AI line drawing, redrawn with one even width (a technical pen),
    instead of the thresholded blobs of the line map;
  * solid blacks are cut from the picture at the full working size (crisp edges), small true-black
    details (grille holes, letters) are kept, light details inside black (letters) stay open;
  * details inside a black area are drawn as white lines (wheel spokes on a black wheel);
  * the result is written as smooth fitted curves (the Clean engine's curve fitter), not as a pixel trace.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import enhance as _enh
from . import engine, neural, photo
from . import fastfit as _FF
from . import shapes as _sh
from . import strokes as _st

SMALL = 700             # long side below this: enlarge / sharpen first
SS = 2                  # the ink is painted on a canvas this many times the working size, then outlined
GROW = 0.06             # how much lighter the rest of a mostly black part may be and still be filled
COARSE = 0.0            # second pass of the line model on a copy this much smaller (0 = off)


def _el(k: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def prepare(rgb: np.ndarray, key, sharpen: bool = True) -> tuple[np.ndarray, bool]:
    """The picture the redraw works from: small pictures are AI-enlarged first (kept for slider changes)."""
    h, w = rgb.shape[:2]
    if sharpen and max(h, w) < SMALL and _enh.available("fast"):
        try:
            return photo._cached(key, "enh", lambda: _enh.enhance(rgb, 1600, "fast")), True
        except Exception as e:                       # never fail the trace because of the enlarger
            print("AI enlarger failed, using the picture as it is:", e)
    return rgb, False


def soft_lines(src: np.ndarray, key, use_ai: bool, kind: str | None, tag) -> tuple[np.ndarray, str]:
    """Soft line drawing: 1 = paper, 0 = ink."""
    if use_ai and neural.available():
        h, w = src.shape[:2]
        size = int(np.clip(max(h, w), 768, 1280))
        kind = kind if kind in neural.FILES else photo.AI_KIND

        def run():
            fine = neural.lineart(src, size, kind)
            if not COARSE:
                return fine
            # the same model on a smaller copy sees the soft, low-contrast outlines the fine pass misses
            # (a white cup on a light wall); the fine pass has the small details. Ink where either has it.
            small = neural.lineart(src, max(512, int(size * COARSE)), kind)
            return np.minimum(fine, cv2.resize(small, (fine.shape[1], fine.shape[0]), interpolation=cv2.INTER_CUBIC))
        try:
            return photo._cached(key, ("ai2", size, kind, tag, COARSE), run), "ai"
        except Exception as e:
            print("AI line model failed, using classic lines:", e)
    return photo._cached(key, ("xdog2", tag), lambda: photo.xdog(src)), "classic"


def tone_full(src: np.ndarray, W: int, H: int) -> np.ndarray:
    """'How black is it' at the working size: 0 = black .. 1 = white (brightest channel + colourfulness,
    so dark blue or brown is not black). Only lightly smoothed: the edges stay where they are in the picture."""
    sh, sw = src.shape[:2]
    big = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA if W < sw else cv2.INTER_CUBIC)
    ab = cv2.bilateralFilter(big, 7, 28, 4)
    mx = ab.max(-1).astype(np.float32)
    g = 0.75 * mx + 0.25 * cv2.cvtColor(ab, cv2.COLOR_RGB2GRAY).astype(np.float32) + 0.5 * (mx - ab.min(-1).astype(np.float32))
    lo, hi = min(float(np.percentile(g, 1)), 30.0), float(np.percentile(g, 99))
    return np.clip((g - lo) / max(hi - lo, 1.0), 0, 1)


def _wide_only(m: np.ndarray, r: int, hole_px: float = 0) -> np.ndarray:
    """Keep the parts of a mask that are wider than 2r+1 pixels, with their corners (a plain 'opening' would
    round the corners off); thin arms and thin lonely features go. A black strip with white letters in it is
    still an area: the width is judged with holes smaller than hole_px closed (the holes themselves stay)."""
    f = m
    if hole_px > 0:
        n, comp, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
        small = stats[:, cv2.CC_STAT_AREA] < hole_px
        small[0] = False
        f = m | small[comp]
    core = cv2.erode(f.astype(np.uint8), _el(r))
    return (cv2.dilate(core, _el(2 * r + 1)) > 0) & m


def dark_mask(tone: np.ndarray, t: float, r_thin: int = 0) -> np.ndarray:
    """Solid black areas. Big dark areas always; a small one only when it is clearly black (a grille hole,
    a letter). A small light island inside black is closed unless it is clearly light (a white letter)."""
    H, W = tone.shape
    dark = tone < t
    # A part that is mostly black is black as a whole (the dark grey strip behind a row of letters): the
    # slightly lighter rest of it comes along. A soft shadow only grows by its own rim.
    weak = tone < t + GROW
    n, comp = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    share = np.bincount(comp[dark], minlength=n) / np.maximum(np.bincount(comp.ravel(), minlength=n), 1)
    ok = share >= 0.4
    ok[0] = False
    dark = dark | (ok[comp] & weak)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    mean = np.bincount(comp.ravel(), weights=tone.ravel(), minlength=n) / np.maximum(area, 1)
    keep = (area >= W * H * 1.5e-4) | ((area >= max(16.0, W * H * 8e-6)) & (mean < 0.8 * t))
    keep[0] = False
    dark = keep[comp]
    inv = (~dark).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    mean = np.bincount(comp.ravel(), weights=tone.ravel(), minlength=n) / np.maximum(area, 1)
    fill = (area < W * H * 4e-5) & ~((mean > t + 0.2) & (area >= max(12.0, W * H * 5e-6)))
    fill[0] = False
    dark = dark | fill[comp]
    if r_thin > 0:
        dark = _wide_only(dark, r_thin, W * H * 2.5e-4)      # thin dark features are lines, not areas
    return dark


def _runs(cls: np.ndarray, want: int):
    """(start, end) index pairs of the stretches where cls == want."""
    m = np.r_[False, cls == want, False]
    d = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(d[::2], d[1::2]))


def _avg(p: np.ndarray, closed: bool, k: int = 7) -> np.ndarray:
    """Remove the pixel staircase of a skeleton line (moving average, the ends stay)."""
    n = len(p)
    if n < k + 2:
        return p
    ker = np.ones(k, np.float32) / k
    hk = k // 2
    if closed:
        q = np.vstack([p[-hk:], p, p[:hk]])
        return np.stack([np.convolve(q[:, 0], ker, "valid"), np.convolve(q[:, 1], ker, "valid")], 1)
    q = np.vstack([np.repeat(p[:1], hk, 0), p, np.repeat(p[-1:], hk, 0)])
    s = np.stack([np.convolve(q[:, 0], ker, "valid"), np.convolve(q[:, 1], ker, "valid")], 1)
    s[0], s[-1] = p[0], p[-1]
    return s


def ink_parts(rgb: np.ndarray, lines: float = 0.5, shadows: float = 0.5, weight: float = 0.3, key=None,
              use_ai: bool = True, kind: str | None = None, sharpen: bool = True, long_side: int = 1800) -> dict:
    """The drawing as parts, at the working size W x H:
    dark = solid black areas (mask), out = black centre lines, inside = white centre lines inside black,
    lw / cw = their widths."""
    src, enhanced = prepare(rgb, key, sharpen)
    sh, sw = src.shape[:2]
    W, H = photo.work_size(sw, sh, long_side)
    soft, how = soft_lines(src, key, use_ai, kind, enhanced)
    soft_up = cv2.resize(soft, (W, H), interpolation=cv2.INTER_CUBIC)
    t = 0.22 + 0.5 * lines                                    # higher = fainter lines are kept too
    strong, weak = soft_up < t, soft_up < min(0.93, t + 0.22)
    _, comp = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    has = np.zeros(int(comp.max()) + 1, bool)
    has[np.unique(comp[strong])] = True                       # a faint stretch only where it continues a clear line
    has[0] = False
    m = photo._components(has[comp], min_diag=W * (0.022 - 0.018 * lines))
    lw = W * (0.9 + 2.4 * weight) / 1000.0                    # line width, working pixels (0.3 -> 1.6 per mille)

    tone = photo._cached(key, ("tone2", W, H, enhanced), lambda: tone_full(src, W, H))
    dark = np.zeros((H, W), bool)
    dark_t = 0.0
    if shadows > 0.01:
        dark_t = 0.02 + 0.44 * shadows
        dark_t = min(dark_t, float(np.quantile(tone[::4, ::4], 0.2 + 0.45 * shadows)))    # dark photo: no flood of black
        dark = photo._drop_dark_background(dark_mask(tone, dark_t, max(1, int(round(0.6 * lw)))))
    near = cv2.dilate(dark.astype(np.uint8), _el(int(math.ceil(0.9 * lw)) + 1)) > 0
    inner = cv2.erode(dark.astype(np.uint8), _el(int(math.ceil(1.2 * lw)) + 1)) > 0
    cw = max(0.8 * lw, 1.6)
    # small gaps in a line are bridged, but not in and around black areas: there the lines are dense detail
    # (letters on a number plate) and bridging would glue them together
    m = np.where(near, m, cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _el(2)) > 0)
    from skimage.morphology import skeletonize
    sk = skeletonize(m)
    polys, ids, _ = _st.skeleton_paths(sk, min_spur=3.0 * lw + 4)
    out, inside = [], []
    min_out, min_in = max(6.0, 0.004 * W), 0.010 * W
    for p, pid in zip(polys, ids):
        if len(p) < 3:
            continue
        closed = bool(pid[0] == pid[-1]) and len(p) > 8
        xi = np.clip(p[:, 0].astype(np.int32), 0, W - 1)
        yi = np.clip(p[:, 1].astype(np.int32), 0, H - 1)
        cls = np.where(inner[yi, xi], 2, np.where(near[yi, xi], 1, 0))
        if (cls == cls[0]).all():
            if cls[0] == 1:
                continue
            q = _avg(p[:-1] if closed else p, closed)
            if len(q) >= (min_out if cls[0] == 0 else min_in):
                (out if cls[0] == 0 else inside).append((q, closed))
            continue
        for want, dest, mn in ((0, out, min_out), (2, inside, min_in)):
            for a, b in _runs(cls, want):
                if b - a >= mn:
                    dest.append((_avg(p[a:b], False), False))
    return {"W": W, "H": H, "dark": dark, "out": out, "inside": inside, "lw": lw, "cw": cw, "tone": tone,
            "dark_t": dark_t, "how": how, "enhanced": enhanced, "src": f"{sw}x{sh}"}


def ink_field(parts: dict, hatch: bool = False, lines_too: bool = True) -> np.ndarray:
    """The drawing painted on a canvas SS times the working size: 0 = paper .. 1 = ink (soft edges)."""
    W, H = parts["W"], parts["H"]
    cw_, ch_ = W * SS, H * SS
    D = cv2.resize(parts["dark"].astype(np.uint8) * 255, (cw_, ch_), interpolation=cv2.INTER_LINEAR)
    D = cv2.GaussianBlur(D, (0, 0), 0.7 * SS)
    if hatch and parts["dark_t"] > 0:                         # diagonal pen strokes in the mid-tones
        band = (parts["tone"] < parts["dark_t"] + 0.22) & ~parts["dark"]
        band = photo._components(band, min_area=W * H * 4e-4)
        period = max(7, W // 170)
        yy, xx = np.indices((H, W), sparse=True)
        hz = (band & (((xx + yy) % period) < max(2, int(period * 0.3)))).astype(np.uint8) * 255
        D = np.maximum(D, cv2.GaussianBlur(cv2.resize(hz, (cw_, ch_), interpolation=cv2.INTER_LINEAR), (0, 0), 0.5 * SS))
    if not lines_too:
        return D.astype(np.float32) / 255.0
    sh = 3
    f = SS * (1 << sh)
    A = np.zeros((ch_, cw_), np.uint8)
    B = np.zeros((ch_, cw_), np.uint8)
    for canvas, items, wd in ((A, parts["out"], parts["lw"]), (B, parts["inside"], parts["cw"])):
        th = max(2, int(round(wd * SS)))
        for q, closed in items:
            cv2.polylines(canvas, [np.round(q * f).astype(np.int32).reshape(-1, 1, 2)], closed, 255, th, cv2.LINE_AA, sh)
    return (np.maximum(A, D).astype(np.float32) / 255.0) * (1.0 - B.astype(np.float32) / 255.0)


def fit_smooth(P: np.ndarray, closed: bool, eps: float, sp: float, min_deg: float = 38.0) -> list:
    """A drawn outline as the fewest smooth pieces: sharp corners stay, a straight stretch becomes a true
    line, everything else the fewest cubic curves within eps. (The Clean engine's full fitter also looks for
    exact arcs and circles; for a drawing made from a photo that costs 4x the time and is not visible.)"""
    n = len(P)
    cor, _ = _sh.find_corners(P, closed, sp, min_deg)

    def section(Q, t0=None, t1=None, may_line=True):
        a, d = Q[0], Q[-1] - Q[0]
        L = float(np.hypot(d[0], d[1]))
        if may_line and L > 1e-9:
            dev = np.abs((Q[:, 0] - a[0]) * d[1] - (Q[:, 1] - a[1]) * d[0]) / L
            if float(dev.max()) <= 0.6 * eps:
                return [("L", Q[0], Q[-1])]
        return [it[0] for it in _sh.fit_cubics(Q, t0, t1, eps)]

    if not closed:
        br = [0] + [int(c) for c in cor] + [n - 1]
        out = []
        for a, b in zip(br[:-1], br[1:]):
            if b > a:
                out += section(P[a:b + 1])
        return out
    if len(cor) == 0:
        f = _sh._circle_fit(P, None)
        if f is not None and float(np.abs(f[2]).max()) <= 0.7 * eps:
            return [("O", f[0], f[1])]
        k = max(2, int(round(1.5 / sp)))
        T = _sh._unit(P[k % n] - P[-k % n])                    # no kink where the loop closes
        return section(np.vstack([P, P[:1]]), T, -T, may_line=False)
    out = []
    m = len(cor)
    for i in range(m):
        a, b = int(cor[i]), int(cor[(i + 1) % m])
        idx = np.arange(a, b + 1) if b > a else np.r_[np.arange(a, n), np.arange(0, b + 1)]
        out += section(P[idx])
    return out


def field_path(field: np.ndarray, scale: float, eps: float = 0.3, min_area: float = 4.0, sp: float = 0.6) -> tuple[str, int]:
    """Outline of a soft-edged field (0..1) as ONE compound path of fitted curves.
    scale: canvas pixels per output unit. Returns (path data, number of pieces)."""
    from skimage.measure import find_contours
    cs = find_contours(np.pad(field, 1), 0.5)
    d, n = [], 0
    for c in cs:
        P = (c[:, ::-1] - 0.5) / scale                        # pixel centres -> output units (the pad of 1 taken off)
        if len(P) < 4:
            continue
        P = P[:-1] if np.allclose(P[0], P[-1]) else P
        x, y = P[:, 0], P[:, 1]
        if 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())) < min_area:
            continue
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        m = max(8, int(round(cum[-1] / sp)))
        s = np.arange(m) * (cum[-1] / m)
        Q = np.stack([np.interp(s, cum, np.r_[x, x[0]]), np.interp(s, cum, np.r_[y, y[0]])], 1)
        try:
            prims = fit_smooth(Q, True, eps, cum[-1] / m)
            d.append(_sh._subpath(prims))
            n += len(prims)
        except Exception:                                     # the fitter gave up: a plain polygon
            a = cv2.approxPolyDP(Q.astype(np.float32).reshape(-1, 1, 2), 0.3, True).reshape(-1, 2)
            d.append("M" + "L".join(f"{_sh._f(v[0])} {_sh._f(v[1])}" for v in a) + "Z")
            n += len(a)
    return "".join(d), n


def _stroke_d(q: np.ndarray, closed: bool, eps: float) -> tuple[str, int]:
    n = len(q)
    if n < 3:
        return f"M{_sh._f(q[0][0])} {_sh._f(q[0][1])}L{_sh._f(q[-1][0])} {_sh._f(q[-1][1])}", 1
    try:
        prims = fit_smooth(q.astype(np.float64), closed, eps, 1.0)
        if closed:
            return _sh._subpath(prims), len(prims)
        s = _sh.p_start(prims[0])
        return f"M{_sh._f(s[0])} {_sh._f(s[1])}" + "".join(_sh.p_svg(p) for p in prims), len(prims)
    except Exception:
        a = cv2.approxPolyDP(q.astype(np.float32).reshape(-1, 1, 2), 0.5, closed).reshape(-1, 2)
        return "M" + "L".join(f"{_sh._f(v[0])} {_sh._f(v[1])}" for v in a) + ("Z" if closed else ""), len(a)


def ink_svg(rgb: np.ndarray, w: int, h: int, lines=0.5, shadows=0.5, weight=0.3, hatch=False, strokes=False,
            key=None, use_ai=True, kind=None, sharpen=True, paper=True, alpha=None) -> tuple[str, np.ndarray, dict]:
    """Photo -> ink drawing as SVG. Returns (svg, black & white preview picture, info)."""
    parts = ink_parts(rgb, lines, shadows, weight, key, use_ai, kind, sharpen)
    W, H = parts["W"], parts["H"]
    field = ink_field(parts, hatch, lines_too=not strokes)
    if alpha is not None:                                     # see-through parts of the file stay empty
        a = cv2.resize(alpha, (W * SS, H * SS), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        field = field * (a >= 0.5)
    d, n = field_path(field, SS)
    body = []
    if paper:
        body.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    if d:
        body.append(f'<path d="{d}" fill="#000000" fill-rule="evenodd"/>')
    info = {"lines": parts["how"], "work": f"{W}x{H}", "pieces": n}
    if parts["enhanced"]:
        info["sharpened"] = parts["src"]
    if strokes:
        for items, col, wd in ((parts["out"], "#000000", parts["lw"]), (parts["inside"], "#ffffff", parts["cw"])):
            ds = [_stroke_d(q, closed, 0.45)[0] for q, closed in items]
            if ds:
                body.append(f'<g fill="none" stroke="{col}" stroke-width="{wd:.2f}" stroke-linecap="round" '
                            'stroke-linejoin="round">\n' + "\n".join(f'<path d="{x}"/>' for x in ds) + "\n</g>")
        info["strokes"] = len(parts["out"]) + len(parts["inside"])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {W} {H}" '
           f'preserveAspectRatio="none">\n' + "\n".join(body) + "\n</svg>\n")
    prev = cv2.resize(ink_field(parts, hatch), (W, H), interpolation=cv2.INTER_AREA) if strokes else \
        cv2.resize(field, (W, H), interpolation=cv2.INTER_AREA)
    cleaned = np.repeat(np.where(prev > 0.5, 0, 255).astype(np.uint8)[..., None], 3, 2)
    return svg, cleaned, info


# ------------------------------------------------------------------ photo -> colour illustration ("lines + flats")
def flat_regions(src: np.ndarray, W: int, H: int, line: np.ndarray, T: float, key, tag) -> tuple[np.ndarray, np.ndarray]:
    """The picture as flat colour areas, the way a colourist fills a line drawing.
    1. texture is removed, the picture is cut into small one-colour patches; the drawn lines are walls;
    2. neighbouring patches whose colours are closer than T are merged, most alike first, so a soft gradient
       (a car door, a floor shadow) becomes ONE flat colour instead of several wobbly bands;
    3. every area takes its average colour.  -> (area number per pixel, average Lab colour per area)"""
    ab = photo._cached(key, ("abstract2", tag), lambda: photo.abstract(src))
    ab_up = cv2.resize(ab, (W, H), interpolation=cv2.INTER_CUBIC)
    lab = engine.to_lab(ab_up)
    pal = engine.pick_palette(engine.to_lab(ab), 24, 4.0)
    lab0 = engine.remove_specks(engine.assign(ab_up, pal), len(pal), int(W * H * 2e-5)).astype(np.int32)
    lab0[line] = len(pal)
    if _FF.HAVE:
        reg, _ = _FF.regions4(lab0)
    else:
        from skimage.measure import label
        reg = label(lab0, connectivity=1, background=-1)
    reg = reg.astype(np.int64)
    n = int(reg.max()) + 1
    is_line = np.zeros(n, bool)
    is_line[np.unique(reg[line])] = True
    flat = reg.ravel()
    sums = np.stack([np.bincount(flat, weights=lab[..., c].ravel(), minlength=n) for c in range(3)], 1)
    cnt = np.bincount(flat, minlength=n).astype(np.float64)

    def pairs(a, b):
        m = (a != b) & ~is_line[a] & ~is_line[b]
        return np.minimum(a[m], b[m]) * n + np.maximum(a[m], b[m])

    code = np.unique(np.concatenate([pairs(reg[:, :-1], reg[:, 1:]), pairs(reg[:-1], reg[1:])]))
    nb = [set() for _ in range(n)]
    pa, pb = (code // n).tolist(), (code % n).tolist()
    for a, b in zip(pa, pb):
        nb[a].add(b)
        nb[b].add(a)
    parent = list(range(n))
    ver = [0] * n
    mean = sums / np.maximum(cnt, 1)[:, None]

    def dist(a, b):
        d = mean[a] - mean[b]
        return math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))

    def union(a, b):                                          # b goes into a
        parent[b] = a
        sums[a] += sums[b]
        cnt[a] += cnt[b]
        mean[a] = sums[a] / cnt[a]
        ver[a] += 1
        for c in nb[b]:
            nb[c].discard(b)
            if c != a:
                nb[c].add(a)
                nb[a].add(c)
        nb[a].discard(b)
        nb[b] = set()

    import heapq
    heap = [(dist(a, b), a, b, 0, 0) for a, b in zip(pa, pb)]
    heapq.heapify(heap)
    while heap:
        d, a, b, va, vb = heapq.heappop(heap)
        if d > T:
            break
        if parent[a] != a or parent[b] != b or ver[a] != va or ver[b] != vb:
            continue
        if cnt[a] < cnt[b]:
            a, b = b, a
        union(a, b)
        for c in nb[a]:
            heapq.heappush(heap, (dist(a, c), a, c, ver[a], ver[c]))
    small, tiny = W * H * 1.5e-4, W * H * 2e-5                # what is still tiny joins its most similar neighbour,
    for b in np.argsort(cnt).tolist():                        # unless it clearly differs (gold thread on black cloth)
        if parent[b] != b or is_line[b] or cnt[b] >= small or not nb[b]:
            continue
        a = min(nb[b], key=lambda c: dist(b, c))
        if cnt[b] >= tiny and dist(b, a) > 1.5 * T:
            continue
        union(a, b)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    root = np.array([find(i) for i in range(n)], np.int64)
    lbl = engine.fill_nearest(root[reg], line)                # under a line: the nearest area
    return lbl, mean.astype(np.float32)


def mask_path(mask: np.ndarray, eps: float = 0.5, min_area: float = 8.0) -> tuple[str, int]:
    """Outline of a pixel mask as one compound path of smooth fitted curves (fast: for the colour areas)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    d, n = [], 0
    for c in cs:
        if len(c) < 8 or cv2.contourArea(c) < min_area:
            continue
        Q = _avg(c.reshape(-1, 2).astype(np.float64) + 0.5, True, 5)
        try:
            prims = fit_smooth(Q, True, eps, 1.1)
            d.append(_sh._subpath(prims))
            n += len(prims)
        except Exception:
            a = cv2.approxPolyDP(Q.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
            d.append("M" + "L".join(f"{_sh._f(v[0])} {_sh._f(v[1])}" for v in a) + "Z")
            n += len(a)
    return "".join(d), n


def colour_svg(rgb: np.ndarray, w: int, h: int, colors: int = 14, lines=0.5, weight=0.3, strokes=False, key=None,
               use_ai=True, sharpen=True, transparent=False, alpha=None, blacks=0.3) -> tuple[str, np.ndarray, list, dict]:
    """Photo -> flat colour illustration with drawn lines. Returns (svg, preview picture, palette, info).
    The ink layer on top is the same as in the ink drawing (even lines + solid blacks, only the very darkest
    parts: blacks = the ink mode's shadows value), the way a comic page is made: ink over flat colours."""
    parts = ink_parts(rgb, lines, blacks, weight, key, use_ai, None, sharpen, long_side=1500)
    W, H = parts["W"], parts["H"]
    src, enhanced = prepare(rgb, key, sharpen)
    line = np.zeros((H, W), np.uint8)
    for q, closed in parts["out"]:
        cv2.polylines(line, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], closed, 1, 2)
    T = float(np.clip(420.0 / max(colors, 2), 16.0, 60.0))    # fewer colours wanted -> more is merged
    lbl, mean = flat_regions(src, W, H, line > 0, T, key, enhanced)
    flat_lab = mean[lbl]
    pal_lab = engine.pick_palette(flat_lab, colors, 5.0)
    pal_rgb = engine.lab_to_rgb(pal_lab).astype(np.uint8)
    flat_rgb = cv2.cvtColor(np.clip(flat_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    labels = engine.assign(flat_rgb, pal_lab)
    labels = photo.smooth_labels(labels, len(pal_lab), max(1.2, W / 1100))
    labels = engine.remove_specks(labels, len(pal_lab), int(W * H * 2e-5))
    for i, c in enumerate(pal_rgb):                           # nearly white / nearly black become pure
        if c.min() >= 244:
            pal_rgb[i] = 255
        elif c.max() <= 10:
            pal_rgb[i] = 0
    ok = None
    if alpha is not None:
        ok = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR) >= 128
    used = np.bincount(labels.ravel() if ok is None else labels[ok], minlength=len(pal_rgb))
    order = [int(i) for i in np.argsort(-used) if used[i] > 0]
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = int(np.bincount(edge, minlength=len(pal_rgb)).argmax())
    hexs = engine.hexes(pal_rgb)
    body, n = [], 0
    if ok is None and not transparent:                        # one sheet in the biggest colour under everything
        body.append(f'<rect width="{W}" height="{H}" fill="{hexs[order[0]]}"/>')
        todo = order[1:]
    else:
        todo = [c for c in order if not (transparent and c == bg)]
    el2 = _el(2)
    for c in todo:                                            # big areas first; each one overlaps what is under it
        m = (labels == c)
        if ok is not None:
            m &= ok
        d, k = mask_path(cv2.dilate(m.astype(np.uint8), el2))
        if d:
            body.append(f'<path d="{d}" fill="{hexs[c]}" fill-rule="evenodd"/>')
            n += k
    dark = pal_rgb[pal_rgb.astype(int).sum(1).argmin()].astype(np.float32) * 0.45
    line_hex = "#%02x%02x%02x" % tuple(int(v) for v in np.clip(dark, 0, 255))
    lf = ink_field(parts)                                     # the lines, soft-edged, on the big canvas
    if ok is not None:
        lf = lf * cv2.resize(ok.astype(np.uint8), (W * SS, H * SS), interpolation=cv2.INTER_NEAREST)
    if strokes:
        d, k = field_path(ink_field(parts, lines_too=False) * (1.0 if ok is None else cv2.resize(
            ok.astype(np.float32), (W * SS, H * SS), interpolation=cv2.INTER_NEAREST)), SS)
        if d:
            body.append(f'<path d="{d}" fill="{line_hex}" fill-rule="evenodd"/>')
            n += k
        ds = [_stroke_d(q, closed, 0.45)[0] for q, closed in parts["out"]]
        if ds:
            body.append(f'<g fill="none" stroke="{line_hex}" stroke-width="{parts["lw"]:.2f}" stroke-linecap="round" '
                        'stroke-linejoin="round">\n' + "\n".join(f'<path d="{x}"/>' for x in ds) + "\n</g>")
    else:
        d, k = field_path(lf, SS)
        if d:
            body.append(f'<path d="{d}" fill="{line_hex}" fill-rule="evenodd"/>')
            n += k
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {W} {H}" '
           f'preserveAspectRatio="none">\n' + "\n".join(body) + "\n</svg>\n")
    cleaned = pal_rgb[labels].astype(np.uint8)
    cleaned[cv2.resize(lf, (W, H), interpolation=cv2.INTER_AREA) > 0.5] = np.clip(dark, 0, 255).astype(np.uint8)
    palette = [hexs[c] for c in order if not (transparent and c == bg)] + [line_hex]
    info = {"lines": parts["how"], "work": f"{W}x{H}", "pieces": n}
    if enhanced:
        info["sharpened"] = parts["src"]
    if strokes:
        info["strokes"] = len(parts["out"])
    return svg, cleaned, palette, info
