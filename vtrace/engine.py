"""Vector Tracer engine: image -> clean SVG.

All tools are free / open source (VTracer MIT, OpenCV Apache-2, NumPy/SciPy BSD,
PyTorch BSD, Informative Drawings model MIT).

Four ways to turn an image into vectors (Options.mode):
  color    flat artwork / logo: palette -> clean -> trace             (the image is copied)
  bw       existing drawing / scan: thin-line-safe threshold -> trace (the image is copied)
  ink      PHOTO -> redrawn as a black ink drawing -> trace           (photo.py)
  cartoon  PHOTO -> redrawn as a flat colour illustration -> trace    (photo.py)
  trace    PHOTO -> its colour areas followed, as Illustrator's Image Trace does (vc.py: VectorCraft's open
           tracer, MIT OR Apache-2.0, built into bin/vctrace.exe)     (the image is copied)
"auto" looks at the image and picks one.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import vtracer
from PIL import Image, ImageOps

# ---------------------------------------------------------------- presets
# name -> (label shown in the app, settings)
PRESETS: dict[str, tuple[str, dict]] = {
    "auto":         ("Auto (recommended)", dict()),
    "ink":          ("Photo → ink drawing (black & white)", dict(mode="ink", min_speck_px=0, simplify=0.5)),
    "cartoon":      ("Photo → colour illustration", dict(mode="cartoon", max_colors=14, min_speck_px=0, simplify=0.5)),
    "trace16":      ("Photo → trace, 16 colours (like Illustrator's Image Trace)", dict(mode="trace", max_colors=16, min_speck_px=15)),
    "trace_hi":     ("Photo → trace, full detail (many colours)", dict(mode="trace", max_colors=0, min_speck_px=5)),
    "lineart":     ("Drawing / scan → black & white", dict(mode="bw", min_speck_px=3, simplify=0.5)),
    "illustration": ("Flat illustration (many colours)", dict(max_colors=32, merge_delta_e=5.0, min_speck_px=8)),
    "clean":        ("Clean shapes (logo / flat art, deep zoom)", dict(mode="clean", max_colors=24)),
    "logo":         ("Logo (clean, few colours)", dict(max_colors=12, merge_delta_e=9.0, min_speck_px=20, corner_threshold=50, fringe=True)),
    "c3":           ("3 colours", dict(max_colors=3, merge_delta_e=0.1, min_speck_px=20, exact=True)),
    "c6":           ("6 colours", dict(max_colors=6, merge_delta_e=0.1, min_speck_px=16, exact=True)),
    "c16":          ("16 colours", dict(max_colors=16, merge_delta_e=0.1, min_speck_px=10, exact=True)),
}
PRESETS["bw"] = PRESETS["lineart"]          # old name still works
PRESETS["poster"] = PRESETS["cartoon"]
HIDDEN = {"bw", "poster"}


@dataclass
class Options:
    preset: str = "illustration"
    mode: str = "color"             # "color" | "bw" | "ink" | "cartoon" | "clean" | "trace"
    max_colors: int = 32
    merge_delta_e: float = 5.0      # colours closer than this are merged (Lab units)
    min_speck_px: int = 8           # regions smaller than this (pixels) are removed
    smooth: str = "auto"            # colour mode: "auto" | "off" | "on" | "strong"
    exact: bool = False
    bw_threshold: int = 0           # 0 = automatic
    corner_threshold: int = 60      # lower = more sharp corners
    simplify: float | None = None   # extra point reduction in px (None = off)
    remove_background: bool = False # drop the background colour -> transparent
    fringe: bool = False            # remove anti-aliasing blend colours (logos)
    upscale: int = 0                # 0 = auto, else 1/2/3 (colour + bw modes)
    # photo modes
    lines: float = 0.5              # 0..1  how many lines are kept
    shadows: float = 0.5            # 0..1  how much becomes solid black
    weight: float = 0.3             # 0..1  line thickness
    hatch: bool = False             # pen hatching in the mid-tones
    strokes: bool = False           # lines as single centre-line strokes instead of filled outlines
    sketch: bool = False            # second line model: looser, lighter pen-sketch lines (photo ink mode)
    ai: bool = True                 # use the AI line model when it is installed
    sharpen: bool = True            # photo modes: a small picture is AI-enlarged / sharpened first
    classic: bool = False           # photo ink mode: the first version of the redraw (photo.py + pixel trace)
    background: tuple[int, int, int] = (255, 255, 255)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "Options":
        base = cls(preset=name, **PRESETS[name][1])
        return replace(base, **overrides) if overrides else base


@dataclass
class Result:
    svg: str
    palette: list[str]
    kind: str
    timings: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    cleaned: np.ndarray | None = None


# ---------------------------------------------------------------- helpers
def load(path: str, background=(255, 255, 255)) -> np.ndarray:
    rgb, _ = load_with_alpha(path, background)
    return rgb


def load_with_alpha(path_or_bytes, background=(255, 255, 255)):
    im = Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes)
    im.load()
    try:                                   # phone photos: apply the camera's rotation tag
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    alpha = None
    if im.mode in ("I", "F") or im.mode.startswith("I;16"):   # 16-bit greyscale (scanner files): bring to 8-bit
        deep = np.asarray(im).astype(np.float32)
        top = 65535.0 if float(deep.max()) > 255 else 255.0
        im = Image.fromarray(np.clip(deep * (255.0 / top), 0, 255).astype(np.uint8))
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        a = np.asarray(im)[..., 3]
        if (a < 250).any():
            alpha = a
        bg = Image.new("RGBA", im.size, tuple(background) + (255,))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB")).copy(), alpha


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def analyse(rgb: np.ndarray) -> dict:
    """What kind of image is this?
    cover32/cover8: share of pixels covered by the 32 / 8 most common colours (flat art = high)
    smooth: share of pixels with no local texture (illustrations high, photos low)
    line_like: black-and-white drawing"""
    step = int(np.ceil(max(rgb.shape[:2]) / 1600))   # big photos: look at every n-th pixel (fast)
    if step > 1:
        rgb = np.ascontiguousarray(rgb[::step, ::step])
    q = (rgb >> 2).astype(np.int32)                  # ignore tiny noise
    keys = (q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]
    top = np.sort(np.bincount(keys.ravel(), minlength=1 << 18))[::-1]
    cover32, cover8 = top[:32].sum() / keys.size, top[:8].sum() / keys.size
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # same measure without the single biggest colour (a plain background must not hide a photo)
    flat_rest = float(top[1:33].sum() / max(keys.size - top[0], 1))
    chroma = rgb.max(-1).astype(np.int16) - rgb.min(-1)
    if float(chroma.mean()) < 6:
        # Greyscale picture: only 64 grey levels exist, so "the 32 most common colours" would call
        # every black-and-white PHOTO flat artwork. Judge it by its 8 most common grey levels instead.
        g_top = np.sort(np.bincount((gray >> 2).ravel(), minlength=64))[::-1]
        cover32 = cover8 = g_top[:8].sum() / gray.size
        flat_rest = float(g_top[1:9].sum() / max(gray.size - g_top[0], 1))
    extreme = float(((gray < 70) | (gray > 185)).mean())
    nonwhite = gray < 200
    # Grey that forms AREAS (a shadow on the floor, seats behind a window) means a photo. In a drawing grey only
    # exists as the soft edge of a line, with black on one side and paper on the other.
    # Measured 2026-12-25: ink drawing 0.004, photo of a white car on white 0.027 - 0.041.
    k5 = np.ones((5, 5), np.uint8)
    mid = (gray >= 80) & (gray <= 175)
    edge_grey = (cv2.dilate((gray < 80).astype(np.uint8), k5) > 0) & (cv2.dilate((gray > 175).astype(np.uint8), k5) > 0)
    mid_area = float((mid & ~edge_grey).mean())
    line_like = bool(extreme > 0.9 and nonwhite.mean() > 0.005 and chroma[nonwhite].mean() < 22
                     and (gray[nonwhite] < 110).mean() > 0.6 and mid_area < 0.012)
    return {"kind": "flat" if cover32 > 0.80 else "soft", "cover32": round(float(cover32), 3),
            "cover8": round(float(cover8), 3), "flat_rest": round(flat_rest, 3), "line_like": line_like,
            "mid_area": round(mid_area, 4)}


def _few_flat_colours(rgb: np.ndarray, most: int = 8) -> bool:
    """Flat artwork whose colours are only hidden by JPEG dirt: the Clean method finds no more than `most` colours."""
    from . import shapes
    big = max(rgb.shape[:2])
    if big > 1000:                                   # a decision, not a result: a small copy is enough
        f = 1000 / big
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    noise = shapes.noise_level(rgb)
    src = cv2.bilateralFilter(rgb, 5, 18 + 8 * noise, 2.0) if noise > 0.35 else rgb
    return len(shapes.find_palette(src, 24, noise)) <= most


def auto_pick(rgb: np.ndarray, see_through: bool = False) -> str:
    """lineart: black & white drawing. clean: logo / flat artwork with few colours. illustration: flat artwork
    with many colours. ink: a photo. see_through: the file has transparent parts (the Clean method cannot yet
    tell white artwork from the transparent part, so the older methods are used there)."""
    a = analyse(rgb)
    if a["line_like"]:
        return "lineart"
    if a["kind"] == "flat":
        old = "logo" if a["cover8"] > 0.93 else "illustration"
        if see_through:
            return old
        # measured on the exam (48 pictures): Clean 32 passes, Logo 1; edges better on 46 of 48
        return "clean" if old == "logo" or _few_flat_colours(rgb) else old
    # 0.55 (was 0.5): a studio photo / render of a car on a plain background measured 0.48 - 0.51 and must be
    # redrawn (ink); soft illustrations measured 0.59 - 0.63 and are traced in colour
    return "illustration" if a["flat_rest"] > 0.55 else "ink"


def pick_palette(lab: np.ndarray, k: int, merge_de: float, seed=1) -> np.ndarray:
    """k-means on a pixel sample, then merge centres closer than merge_de."""
    px = lab.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    sample = px[rng.choice(len(px), size=min(len(px), 120_000), replace=False)]
    k = max(1, min(k, len(np.unique(sample.astype(np.int32), axis=0))))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, centres = cv2.kmeans(sample, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    sizes = np.bincount(lbl.ravel(), minlength=k).astype(np.float64)
    keep: list[int] = []
    for i in np.argsort(-sizes):
        if sizes[i] < len(sample) * 0.0004 and keep:  # < 0.04 % of the image: noise colour
            continue
        if all(np.linalg.norm(centres[i] - centres[j]) >= merge_de for j in keep):
            keep.append(i)
    return centres[keep]


_GRID_LAB = None


def _palette_lut(palette_lab: np.ndarray) -> np.ndarray:
    """Nearest palette index for every 6-bit RGB colour (262,144 entries)."""
    global _GRID_LAB
    if _GRID_LAB is None:
        g = np.arange(1 << 18, dtype=np.int32)
        centres = np.stack([(g >> 12) & 63, (g >> 6) & 63, g & 63], -1).astype(np.uint8) * 4 + 2
        _GRID_LAB = to_lab(centres.reshape(512, 512, 3)).reshape(-1, 3)
    pal = palette_lab.astype(np.float32)
    best = np.empty(1 << 18, np.int32)
    for s in range(0, 1 << 18, 65536):
        best[s:s + 65536] = ((_GRID_LAB[s:s + 65536, None, :] - pal[None]) ** 2).sum(-1).argmin(1)
    return best


def assign(rgb: np.ndarray, palette_lab: np.ndarray) -> np.ndarray:
    """Nearest palette colour for every pixel through a colour lookup table."""
    lut = _palette_lut(palette_lab)
    q = rgb >> 2
    keys = (q[..., 0].astype(np.int32) << 12) | (q[..., 1].astype(np.int32) << 6) | q[..., 2]
    return lut[keys]


def fill_nearest(labels: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Give every 'bad' pixel the label of the nearest good pixel (OpenCV, fast)."""
    if not bad.any() or bad.all():
        return labels
    _, near = cv2.distanceTransformWithLabels(bad.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    good = ~bad
    lut = np.zeros(int(near.max()) + 1, labels.dtype)
    lut[near[good]] = labels[good]
    out = labels.copy()
    out[bad] = lut[near[bad]]
    return out


def remove_specks(labels: np.ndarray, n: int, min_px: int) -> np.ndarray:
    """Regions smaller than min_px take the colour of the nearest bigger region."""
    speck = np.zeros(labels.shape, bool)
    for c in range(n):
        _, comp, stats, _ = cv2.connectedComponentsWithStats((labels == c).astype(np.uint8), connectivity=8)
        small = stats[:, cv2.CC_STAT_AREA] < min_px
        small[0] = False
        speck |= small[comp]
    return fill_nearest(labels, speck)


def remove_fringe(labels: np.ndarray, n: int, edge_ratio: float = 0.6) -> tuple[np.ndarray, list[int]]:
    """Drop 'fringe' colours: anti-aliasing blends that only exist as thin rings
    between two real colours. Their pixels take the nearest real colour."""
    edge = np.zeros(labels.shape, bool)
    edge[:-1] |= labels[:-1] != labels[1:]
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    total = np.bincount(labels.ravel(), minlength=n)
    on_edge = np.bincount(labels[edge], minlength=n)
    biggest = int(total.argmax())
    fringe = [c for c in range(n) if total[c] and c != biggest and on_edge[c] / total[c] > edge_ratio]
    if not fringe:
        return labels, []
    return fill_nearest(labels, np.isin(labels, fringe)), fringe


def lab_to_rgb(palette_lab: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(palette_lab, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]


def hexes(rgb_list) -> list[str]:
    return ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in rgb_list]


def svg_stats(svg: str) -> dict:
    d = " ".join(re.findall(r'd="([^"]*)"', svg))
    return {"paths": svg.count("<path"), "points": len(re.findall(r"-?\d+(?:\.\d+)?", d)) // 2,
            "kb": round(len(svg.encode()) / 1024, 1)}


def render(svg: str, w: int, h: int) -> np.ndarray:
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h, background="white")
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))


def score(orig_rgb: np.ndarray, rendered_rgb: np.ndarray) -> dict:
    """mean_dE: average colour error. shape_err%: pixels with no matching colour within 1 px."""
    a, b = to_lab(orig_rgb), to_lab(rendered_rgb)
    a[..., 0] *= 100 / 255; b[..., 0] *= 100 / 255   # OpenCV L is 0..255
    de = np.sqrt(((a - b) ** 2).sum(-1))
    best = de.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                best = np.minimum(best, np.sqrt(((a - np.roll(np.roll(b, dy, 0), dx, 1)) ** 2).sum(-1)))
    return {"mean_dE": round(float(de.mean()), 2), "shape_err%": round(float((best[1:-1, 1:-1] > 15).mean() * 100), 2)}


def _drop_fill(svg: str, rgb, tol: int = 6) -> str:
    """Remove every path whose fill is within tol of rgb (VTracer may write #FEFEFE for white)."""
    target = np.array(rgb, int)

    def keep(m):
        f = re.search(r'fill="#([0-9a-fA-F]{6})"', m.group(0))
        if f and np.abs(np.array([int(f.group(1)[i:i + 2], 16) for i in (0, 2, 4)]) - target).max() <= tol:
            return ""
        return m.group(0)
    return re.sub(r'<path [^>]*/>\s*', keep, svg)


def _fit_svg(svg: str, w: int, h: int, W: int, H: int) -> str:
    """The drawing was traced at W x H; show it at the original w x h."""
    if (w, h) == (W, H):
        return svg
    return re.sub(r'<svg ([^>]*?)width="\d+" height="\d+"',
                  rf'<svg \1width="{w}" height="{h}" viewBox="0 0 {W} {H}" preserveAspectRatio="none"', svg, count=1)


def _trace_bw(mask: np.ndarray, w: int, h: int, opt: Options, paper: bool) -> str:
    """True = ink. Gives black compound paths (real holes), optionally on a white sheet."""
    H, W = mask.shape
    v = np.where(mask, 0, 255).astype(np.uint8)
    cfg = vtracer.Config(clustering="bw", mode="spline", filter_speckle=4, corner_threshold=opt.corner_threshold,
                         length_threshold=4.0, splice_threshold=45, path_precision=2, simplify=opt.simplify, optimize=2)
    svg = cfg.convert_pixels(np.dstack([v, v, v, np.full_like(v, 255)]).tobytes(), W, H)
    svg = _fit_svg(svg, w, h, W, H)
    if paper:
        svg = re.sub(r'(<svg [^>]*>)', r'\1\n<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H), svg, count=1)
    return svg


# ---------------------------------------------------------------- main
def trace(src, opt: Options | None = None, do_score: bool = False) -> Result:
    """src: file path, raw file bytes, or an RGB numpy array."""
    opt = opt or Options()
    T: dict[str, float] = {}
    t = time.perf_counter()

    alpha, key = None, None
    if isinstance(src, np.ndarray):
        rgb = src
    else:
        key = hashlib.md5(src).hexdigest() if isinstance(src, (bytes, bytearray)) else f"{src}|{os.path.getmtime(src)}"
        rgb, alpha = load_with_alpha(src, opt.background)
    if opt.preset == "auto":
        opt = replace(Options.from_preset(auto_pick(rgb, alpha is not None)), remove_background=opt.remove_background,
                      corner_threshold=opt.corner_threshold, lines=opt.lines, shadows=opt.shadows,
                      weight=opt.weight, hatch=opt.hatch, ai=opt.ai, strokes=opt.strokes, sketch=opt.sketch,
                      sharpen=opt.sharpen, classic=opt.classic)
    h, w = rgb.shape[:2]
    info = analyse(rgb)
    T["load"] = time.perf_counter() - t; t = time.perf_counter()
    transparent = opt.remove_background or alpha is not None
    extra: dict = {}

    if opt.mode == "clean":
        # Shapes, not pixels: true palette -> sub-pixel label map -> shared borders -> lines / arcs / curves.
        from . import shapes
        svg, palette, extra = shapes.trace_clean(rgb, opt.max_colors, transparent=transparent)
        T["trace"] = time.perf_counter() - t; t = time.perf_counter()
        cleaned = None
    elif opt.mode == "trace":
        # A photo's colour areas followed, each area one shape (what Illustrator's Image Trace does): VectorCraft's
        # open tracer (vc.py). max_colors 0 = as many colours as the photo's tones need.
        from . import vc
        svg, palette, extra = vc.trace_photo(rgb, alpha, opt.max_colors, opt.min_speck_px,
                                             transparent=opt.remove_background, up=opt.upscale or 1)
        T["trace"] = time.perf_counter() - t; t = time.perf_counter()
        cleaned = None
    elif opt.mode == "ink" and not opt.classic:
        # Photo -> ink drawing, second version: even centre lines + crisp blacks + white detail lines, written
        # as fitted curves (redraw.py). A small picture is AI-enlarged first.
        from . import redraw
        svg, cleaned, extra = redraw.ink_svg(rgb, w, h, opt.lines, opt.shadows, opt.weight, opt.hatch, opt.strokes,
                                             key, opt.ai, "coarse" if opt.sketch else "fine", opt.sharpen,
                                             paper=not transparent, alpha=alpha)
        T["draw"] = time.perf_counter() - t; t = time.perf_counter()
        palette = ["#000000"] if transparent else ["#000000", "#ffffff"]
    elif opt.mode in ("ink", "bw"):
        from . import photo
        if opt.mode == "ink":
            mask, extra = photo.photo_to_ink(rgb, opt.lines, opt.shadows, opt.weight, opt.hatch,
                                             opt.min_speck_px, key, opt.ai,
                                             kind="coarse" if opt.sketch else "fine")
        else:
            up = opt.upscale or (3 if max(h, w) <= 1100 else 2 if max(h, w) <= 2400 else 1)
            mask = photo.lineart_mask(rgb, up, opt.bw_threshold, opt.min_speck_px)
            extra = {"work": f"{mask.shape[1]}x{mask.shape[0]}"}
        if alpha is not None:
            mask &= cv2.resize(alpha, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR) >= 128
        T["draw"] = time.perf_counter() - t; t = time.perf_counter()
        # Thin line work -> single centre-line strokes, solid areas -> filled shapes.
        # Only for photo ink drawings (even AI lines). On an existing detailed drawing
        # (tapered leaves, tiny shapes) it damages the artwork, so it is ignored there.
        if opt.strokes and opt.mode == "ink":
            from . import strokes
            Wm = mask.shape[1]
            r_thick = Wm * 0.0045 + 1 + opt.weight * Wm / 450
            thin, thick, dist = strokes.split_thin_thick(mask, r_thick, min_len=Wm * 0.012)
            svg = _trace_bw(thick, w, h, opt, paper=not transparent)
            stroke_svg, n_strokes = strokes.stroke_paths(thin, dist)
            svg = svg.replace("</svg>", '<g fill="none" stroke="#000000" stroke-linecap="round" '
                              f'stroke-linejoin="round">\n{stroke_svg}\n</g>\n</svg>')
            extra["strokes"] = n_strokes
        else:
            svg = _trace_bw(mask, w, h, opt, paper=not transparent)
        T["trace"] = time.perf_counter() - t; t = time.perf_counter()
        palette = ["#000000"] if transparent else ["#000000", "#ffffff"]
        cleaned = np.repeat(np.where(mask, 0, 255).astype(np.uint8)[..., None], 3, 2)
    else:
        up = 1
        if opt.mode == "cartoon" and not opt.classic:
            # Photo -> colour illustration, second version: flat colour areas cut by the drawn lines, thin even
            # lines on top, everything as fitted curves (redraw.py).
            from . import redraw
            svg, cleaned, palette, extra = redraw.colour_svg(rgb, w, h, opt.max_colors, opt.lines, opt.weight,
                                                             opt.strokes, key, opt.ai, opt.sharpen,
                                                             opt.remove_background, alpha, 0.6 * opt.shadows)
            T["draw"] = time.perf_counter() - t; t = time.perf_counter()
            stats = {**info, **extra, "colors": len(palette), **svg_stats(svg), "size": f"{w}x{h}",
                     "preset": opt.preset, "mode": opt.mode}
            T["total"] = sum(T.values())
            if do_score:
                stats.update(score(rgb, render(svg, w, h)))
            return Result(svg=svg, palette=palette, kind=info["kind"],
                          timings={k: round(v, 3) for k, v in T.items()}, stats=stats, cleaned=cleaned)
        if opt.mode == "cartoon":
            from . import photo
            labels, pal_rgb, extra = photo.photo_to_poster(rgb, opt.max_colors, opt.lines, opt.weight, True,
                                                           opt.min_speck_px, key, opt.ai)
            min_px = 30
        else:
            if opt.upscale:
                up = opt.upscale
            elif opt.preset == "logo":
                up = 3 if max(h, w) <= 1100 else 2 if max(h, w) <= 1800 else 1
            work = rgb
            if up > 1:   # enlarge the original: soft edge pixels become sub-pixel shape detail
                work = cv2.resize(rgb, (w * up, h * up), interpolation=cv2.INTER_CUBIC)
                if alpha is not None:
                    alpha = cv2.resize(alpha, (w * up, h * up), interpolation=cv2.INTER_LINEAR)
            smooth = opt.smooth
            if smooth == "auto":
                smooth = "on" if info["kind"] == "soft" else "off"
            if smooth == "on":
                work = cv2.bilateralFilter(work, d=7, sigmaColor=35, sigmaSpace=7)
            elif smooth == "strong":
                work = cv2.bilateralFilter(cv2.bilateralFilter(work, 9, 60, 9), 9, 60, 9)
            pal_lab = pick_palette(to_lab(work), opt.max_colors, opt.merge_delta_e)
            labels = assign(work, pal_lab)
            min_px = opt.min_speck_px * up * up
            labels = remove_specks(labels, len(pal_lab), min_px)
            if opt.fringe or transparent:
                labels, _ = remove_fringe(labels, len(pal_lab))
            pal_rgb = lab_to_rgb(pal_lab)
        H, W = labels.shape
        if alpha is not None:                              # keep original transparency as its own label
            if alpha.shape != labels.shape:
                alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)
            pal_rgb = np.vstack([pal_rgb, np.array([opt.background], np.uint8)])
            labels = np.where(alpha < 128, len(pal_rgb) - 1, labels)
        cleaned = pal_rgb[labels].astype(np.uint8)
        T["draw"] = time.perf_counter() - t; t = time.perf_counter()

        cfg = vtracer.Config(
            clustering="color-cluster", hierarchical="cutout" if transparent else "stacked", mode="spline",
            filter_speckle=max(1, int(np.sqrt(min_px)) - 1),
            color_precision=8, layer_difference=1,          # palette already exact: no extra merging
            corner_threshold=opt.corner_threshold, length_threshold=3.5 * up,
            splice_threshold=45, path_precision=2, simplify=opt.simplify,
        )
        svg = cfg.convert_pixels(np.dstack([cleaned, np.full((H, W), 255, np.uint8)]).tobytes(), W, H)
        svg = _fit_svg(svg, w, h, W, H)
        T["trace"] = time.perf_counter() - t; t = time.perf_counter()

        used = np.bincount(labels.ravel(), minlength=len(pal_rgb))
        if transparent:                                    # background = colour on most of the border
            if alpha is not None and not opt.remove_background:
                bg = len(pal_rgb) - 1
            else:
                border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
                bg = int(np.bincount(border, minlength=len(pal_rgb)).argmax())
            svg = _drop_fill(svg, pal_rgb[bg])
            used[bg] = 0
        palette = [hx for hx, u in sorted(zip(hexes(pal_rgb), used), key=lambda x: -x[1]) if u > 0]
        extra.setdefault("work", f"{W}x{H}")

    stats = {**info, **extra, "colors": len(palette), **svg_stats(svg), "size": f"{w}x{h}",
             "preset": opt.preset, "mode": opt.mode}
    T["total"] = sum(T.values())
    if do_score:
        stats.update(score(rgb, render(svg, w, h)))
    return Result(svg=svg, palette=palette, kind=info["kind"],
                  timings={k: round(v, 3) for k, v in T.items()}, stats=stats, cleaned=cleaned)
