"""Photo -> drawing (the "redraw" stage).

A tracer only copies colour patches. A photo first has to be REDRAWN as clean
artwork: that is what this file does. The result is a clean high-resolution
bitmap; engine.py then turns it into vector paths.

  photo_to_ink     photo -> black ink drawing (lines + solid shadows + optional hatching)
  photo_to_poster  photo -> flat colour illustration with dark outlines
  lineart_mask     existing drawing / scan -> clean black & white (keeps thin lines)
"""
from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from . import engine, neural

_cache: "OrderedDict[tuple, object]" = OrderedDict()
AI_SCALE = 2.0          # the AI line model sees the photo enlarged by this factor (512..1024 px)
AI_KIND = "fine"        # which line model: "fine" (detailed) or "coarse" (see neural.FILES)


def _cached(key, name, fn):
    """Slider changes re-use the slow steps (AI lines, abstraction) for the same image."""
    if key is None:
        return fn()
    k = (key, name)
    if k in _cache:
        _cache.move_to_end(k)
        return _cache[k]
    v = fn()
    _cache[k] = v
    while len(_cache) > 12:
        _cache.popitem(last=False)
    return v


def work_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(w, h)
    return max(8, int(round(w * s))), max(8, int(round(h * s)))


def _components(mask: np.ndarray, min_area: float = 0, min_diag: float = 0) -> np.ndarray:
    """Keep only connected pieces that are big / long enough."""
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.ones(n, bool)
    keep[0] = False
    if min_area:
        keep &= stats[:, cv2.CC_STAT_AREA] >= min_area
    if min_diag:
        keep &= np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= min_diag
    return keep[comp]


def _fill_small_holes(mask: np.ndarray, max_area: float) -> np.ndarray:
    inv = ~mask
    return mask | (inv & ~_components(inv, min_area=max_area))


def _drop_dark_background(mask: np.ndarray) -> np.ndarray:
    """A dark area that runs along the top and the edges of the picture is a dark
    BACKGROUND (night sky, black studio backdrop), not a shadow: an ink artist leaves
    it white and draws only the outlines. Dark things lower down (clothes, a table) stay."""
    around = float(np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean())
    top = float(mask[0].mean())
    if not (around > 0.5 or (top > 0.6 and around > 0.3)):
        return mask                                    # the picture's edge is mostly light: no dark background
    n, comp = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    bad = np.zeros(n, bool)
    bad[np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))] = True
    bad[0] = False
    return mask & ~bad[comp]


def abstract(rgb: np.ndarray, long_side: int = 900) -> np.ndarray:
    """Remove texture (sand, grass, noise) but keep object edges."""
    h, w = rgb.shape[:2]
    s = min(1.0, long_side / max(h, w))
    ab = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()
    for _ in range(2):
        ab = cv2.bilateralFilter(ab, 9, 40, 7)
    return cv2.pyrMeanShiftFiltering(ab, 10, 24, maxLevel=1)


def tone_map(rgb: np.ndarray) -> np.ndarray:
    """Texture-free 'how black is it' map, 0 = black .. 1 = white.
    Uses mostly the brightest colour channel, so a deep blue sky or sea is NOT treated
    as black (an ink artist fills black things, not dark-coloured things)."""
    ab = abstract(rgb, 720)
    mx = ab.max(-1).astype(np.float32)
    g = 0.75 * mx + 0.25 * cv2.cvtColor(ab, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g += 0.5 * (mx - ab.min(-1).astype(np.float32))       # coloured (sea, brown cloth) is not black
    lo, hi = min(float(np.percentile(g, 1)), 30.0), float(np.percentile(g, 99))
    return np.clip((g - lo) / max(hi - lo, 1.0), 0, 1)


def xdog(rgb: np.ndarray, long_side: int = 1100) -> np.ndarray:
    """Classical line extraction (no AI). 1 = paper, 0 = ink."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    img = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    for _ in range(2):
        img = cv2.bilateralFilter(img, 9, 35, 7)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    d = cv2.GaussianBlur(g, (0, 0), 1.2) - 0.985 * cv2.GaussianBlur(g, (0, 0), 1.2 * 1.6)
    e = np.where(d >= 0.004, 1.0, 1.0 + np.tanh(90 * (d - 0.004)))
    return np.clip(cv2.GaussianBlur(e.astype(np.float32), (0, 0), 0.8), 0, 1)


def line_map(rgb: np.ndarray, key, use_ai: bool = True, kind: str | None = None) -> tuple[np.ndarray, str]:
    """Soft line drawing of the photo: 1 = paper, 0 = ink."""
    if use_ai and neural.available():
        h, w = rgb.shape[:2]
        size = int(np.clip(max(h, w) * AI_SCALE, 512, 1024))
        kind = kind if kind in neural.FILES else AI_KIND
        try:
            return _cached(key, ("ai", size, kind), lambda: neural.lineart(rgb, size, kind)), "ai"
        except Exception as e:          # never fail the trace because of the AI step
            print("AI line model failed, using classic lines:", e)
    return _cached(key, "xdog", lambda: xdog(rgb)), "classic"


def _lines_mask(rgb, key, W, H, lines, weight, use_ai, kind=None):
    soft, how = line_map(rgb, key, use_ai, kind)
    soft_up = cv2.resize(soft, (W, H), interpolation=cv2.INTER_CUBIC)
    t = 0.22 + 0.5 * lines                                   # higher = fainter lines are kept too
    strong = soft_up < t
    weak = soft_up < min(0.93, t + 0.22)
    # a faint stretch is kept only where it continues a clear line: outlines stay unbroken,
    # lonely faint ticks (sand, grass, noise) disappear
    _, comp = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    has = np.zeros(int(comp.max()) + 1, bool)
    has[np.unique(comp[strong])] = True
    has[0] = False
    m = has[comp]
    m = _components(m, min_diag=W * (0.022 - 0.018 * lines))  # drop short stray strokes
    r = int(round(weight * W / 450))
    if r > 0:
        m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return m, how


def photo_to_ink(rgb: np.ndarray, lines: float = 0.5, shadows: float = 0.5, weight: float = 0.3,
                 hatch: bool = False, min_speck: int = 0, key=None, use_ai: bool = True,
                 long_side: int = 1800, kind: str | None = None) -> tuple[np.ndarray, dict]:
    """Photo -> ink drawing. Returns (mask where True = ink, info)."""
    h, w = rgb.shape[:2]
    W, H = work_size(w, h, long_side)
    ink, how = _lines_mask(rgb, key, W, H, lines, weight, use_ai, kind)

    tone = _cached(key, "tone", lambda: tone_map(rgb))
    tone_up = cv2.resize(cv2.GaussianBlur(tone, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_CUBIC)
    shadow_t = 0.02 + 0.44 * shadows
    # dark photo (night, black background): do not flood the page with black
    shadow_t = min(shadow_t, float(np.quantile(tone, 0.2 + 0.45 * shadows)))
    if shadows > 0.01:
        ink |= _drop_dark_background(_components(tone_up < shadow_t, min_area=W * H * 1e-4))

    m = cv2.medianBlur(ink.astype(np.uint8) * 255, 5) > 0
    speck = max(min_speck * (W / w) ** 2, W * H * 1.5e-5)
    m = _components(m, min_area=speck)
    m = _fill_small_holes(m, speck * 0.6)

    if hatch:                                                 # diagonal pen strokes in the mid-tones
        band = (tone_up < shadow_t + 0.22) & ~m
        band = _components(band, min_area=W * H * 4e-4)
        period = max(7, W // 170)
        yy, xx = np.indices((H, W), sparse=True)
        m |= band & (((xx + yy) % period) < max(2, int(period * 0.3)))
    return m, {"lines": how, "work": f"{W}x{H}"}


def smooth_labels(labels: np.ndarray, n: int, sigma: float) -> np.ndarray:
    """Round off ragged region borders: every pixel takes the colour that wins a blurred vote."""
    best = np.full(labels.shape, -1.0, np.float32)
    out = np.zeros(labels.shape, np.int32)
    for c in range(n):
        v = cv2.GaussianBlur((labels == c).astype(np.float32), (0, 0), sigma)
        win = v > best
        out[win] = c
        best[win] = v[win]
    return out


def photo_to_poster(rgb: np.ndarray, colors: int = 14, lines: float = 0.5, weight: float = 0.3,
                    outline: bool = True, min_speck: int = 0, key=None, use_ai: bool = True,
                    long_side: int = 1500) -> tuple[np.ndarray, np.ndarray, dict]:
    """Photo -> flat colour illustration. Returns (labels, palette_rgb, info) at working size."""
    h, w = rgb.shape[:2]
    W, H = work_size(w, h, long_side)
    ab = _cached(key, "abstract", lambda: abstract(rgb))
    ab_up = cv2.resize(ab, (W, H), interpolation=cv2.INTER_CUBIC)
    pal_lab = engine.pick_palette(engine.to_lab(ab), colors, 6.0)
    labels = engine.assign(ab_up, pal_lab)
    labels = smooth_labels(labels, len(pal_lab), max(1.5, W / 600))
    labels = engine.remove_specks(labels, len(pal_lab), int(max(min_speck * (W / w) ** 2, W * H * 1.2e-4)))
    pal_rgb = engine.lab_to_rgb(pal_lab)
    how = "none"
    if outline:
        m, how = _lines_mask(rgb, key, W, H, lines, weight, use_ai)
        m = cv2.medianBlur(m.astype(np.uint8) * 255, 5) > 0
        m = _components(m, min_area=W * H * 1.5e-5)
        dark = pal_rgb[pal_rgb.astype(int).sum(1).argmin()].astype(np.float32) * 0.45
        pal_rgb = np.vstack([pal_rgb, np.clip(dark, 0, 255).astype(np.uint8)[None]])
        labels = np.where(m, len(pal_rgb) - 1, labels)
    return labels, pal_rgb, {"lines": how, "work": f"{W}x{H}"}


def lineart_mask(rgb: np.ndarray, up: int = 2, threshold: int = 0, min_speck: int = 3,
                 white_band: float = 75.0, hole: float = 1.0) -> np.ndarray:
    """Existing drawing -> clean black/white (True = ink).
    A plain threshold fills in fine hatching. Here a pixel near the threshold is
    compared with its neighbourhood, so thin dark lines AND thin white gaps survive."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if up > 1:
        gray = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    g = gray.astype(np.float32)
    t = float(threshold) if threshold else cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    ink = g < t
    d = g - cv2.GaussianBlur(g, (0, 0), 2.5 * up)
    ink = np.where((np.abs(g - t) < 75) & (d < -10), True, ink)                  # thin dark line on paper
    ink = np.where((g > t - white_band) & (g < t + 75) & (d > 10), False, ink)   # thin white gap in black
    area = max(2, min_speck) * up * up
    ink = _components(ink, min_area=area)
    return _fill_small_holes(ink, area * hole)
