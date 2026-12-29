"""The exam: known vector art -> small / dirty picture -> trace -> score against the TRUE shapes.

Because the right answer is known, "better" is a number, not an opinion.

usage:
  python exam.py make                               build exam/truth + exam/inputs
  python exam.py run   <contestant,...> [filter]    trace every input (vtracer, today, clean, ...)
  python exam.py score <contestant,...> [filter]    measure every traced SVG against the truth
  python exam.py table [contestant,...]             summary table
  python exam.py sheet <case_level> [contestant,..] deep-zoom comparison picture -> exam/sheets/

Levels:  A = 640 px clean PNG,  B = 320 px clean PNG,  C = 320 px JPEG quality 60 (WhatsApp-like)

Numbers per trace (all distances in INPUT pixels):
  dE        mean colour error against the true picture, measured at 2560 px
  edge95    95 % of the outline is closer than this to the true outline (both directions)
  wobble    mean direction error of the outline on true straight / smooth edges, degrees
  blobs     wrong-colour patches away from the edges (specks, halos, lost or filled details)
  alien%    outline pixels whose colour belongs to neither neighbour (seams, fringes)
  pts       anchor points;  xpts = anchor points / anchor points of the true drawing
"""
from __future__ import annotations

import glob
import io
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EX = os.path.join(HERE, "exam")
T = 2560                                   # the truth is rendered this big (long side)
LEVELS = {"A": (640, "png"), "B": (320, "png"), "C": (320, "jpg")}
PASS = dict(edge95=0.5, dE=1.5, wobble=3.0, blobs=0, xpts=2.0)


# ------------------------------------------------------------------ truth art
class Art:
    def __init__(self, name, w=1000, h=1000, bg="#ffffff"):
        self.name, self.w, self.h, self.bg = name, w, h, bg
        self.items: list[str] = []
        self.colors = [bg]
        self.anchors = 0
        self.exact = True                   # False when the anchor count of the truth is not known (text)

    def _c(self, col):
        if col not in self.colors:
            self.colors.append(col)

    def circle(self, cx, cy, r, fill):
        self._c(fill); self.anchors += 4
        self.items.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')

    def ellipse(self, cx, cy, rx, ry, fill, rot=0):
        self._c(fill); self.anchors += 4
        tr = f' transform="rotate({rot} {cx} {cy})"' if rot else ""
        self.items.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}"{tr}/>')

    def rect(self, x, y, w, h, fill, rx=0, rot=0):
        self._c(fill); self.anchors += 8 if rx else 4
        tr = f' transform="rotate({rot} {x + w / 2} {y + h / 2})"' if rot else ""
        r = f' rx="{rx}"' if rx else ""
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}"{r} fill="{fill}"{tr}/>')

    def poly(self, pts, fill):
        self._c(fill); self.anchors += len(pts)
        self.items.append('<polygon points="%s" fill="%s"/>' % (" ".join(f"{x:.2f},{y:.2f}" for x, y in pts), fill))

    def path(self, d, fill, n, rule=""):
        self._c(fill); self.anchors += n
        fr = f' fill-rule="{rule}"' if rule else ""
        self.items.append(f'<path d="{d}" fill="{fill}"{fr}/>')

    def stroke(self, d, col, width, n, cap="butt", join="miter"):
        self._c(col); self.anchors += n
        self.items.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}" '
                          f'stroke-linecap="{cap}" stroke-linejoin="{join}"/>')

    def ring(self, cx, cy, r, width, col):
        self._c(col); self.anchors += 4
        self.items.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="{width}"/>')

    def text(self, x, y, s, size, fill, weight="bold", family="Arial", anchor="middle"):
        self._c(fill); self.exact = False
        self.items.append(f'<text x="{x}" y="{y}" font-family="{family}" font-weight="{weight}" font-size="{size}" '
                          f'text-anchor="{anchor}" fill="{fill}">{s}</text>')

    def svg(self):
        body = "\n".join(self.items)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}">\n<rect width="{self.w}" height="{self.h}" fill="{self.bg}"/>\n'
                f'{body}\n</svg>\n')


def _star(cx, cy, R, r, n=5, rot=-90):
    pts = []
    for i in range(2 * n):
        a = math.radians(rot + i * 180 / n)
        rad = R if i % 2 == 0 else r
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return pts


def _ngon(cx, cy, R, n, rot=0):
    return [(cx + R * math.cos(math.radians(rot + i * 360 / n)), cy + R * math.sin(math.radians(rot + i * 360 / n)))
            for i in range(n)]


def _blob(cx, cy, radii, rot=0):
    """Smooth closed curve through points on the given radii (closed Catmull-Rom -> cubic Beziers)."""
    n = len(radii)
    p = [(cx + r * math.cos(math.radians(rot + i * 360 / n)), cy + r * math.sin(math.radians(rot + i * 360 / n)))
         for i, r in enumerate(radii)]
    d = f"M{p[0][0]:.2f},{p[0][1]:.2f}"
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}"
    return d + " Z", n


def cases() -> list[Art]:
    out = []

    a = Art("shapes_basic")
    a.circle(260, 270, 170, "#1f6fd1")
    a.rect(540, 110, 340, 300, "#d6332a")
    a.poly([(120, 880), (300, 560), (480, 880)], "#2e9b4f")
    a.rect(560, 560, 330, 300, "#f2b320", rx=60)
    out.append(a)

    a = Art("shapes_overlap", bg="#f4efe6")
    a.rect(150, 200, 520, 420, "#27496d")
    a.circle(620, 520, 250, "#e4572e")
    a.ellipse(420, 700, 300, 130, "#f3a712", rot=-20)
    a.rect(600, 140, 260, 180, "#76b041", rot=15)
    out.append(a)

    a = Art("badge")
    a.circle(500, 500, 420, "#14213d")
    a.circle(500, 500, 360, "#fca311")
    a.circle(500, 500, 300, "#14213d")
    a.poly(_star(500, 500, 220, 90), "#ffffff")
    out.append(a)

    a = Art("rings")
    a.ring(290, 290, 160, 80, "#c1121f")
    a.path("M560,130 H900 V470 H560 Z M620,190 V410 H840 V190 Z", "#003049", 8, rule="evenodd")
    a.circle(290, 720, 180, "#669bbc")
    a.circle(290, 720, 100, "#fdf0d5")
    a.circle(290, 720, 45, "#c1121f")
    a.rect(560, 560, 340, 320, "#780000", rx=40)
    a.rect(620, 620, 220, 200, "#fdf0d5", rx=20)
    out.append(a)

    a = Art("stripes")                       # one circle cut into three bands: shared borders + T-junctions
    yt, yb = 500 - 381.576, 500 + 381.576
    a.path(f"M380,{yt:.3f} A400,400 0 0 0 380,{yb:.3f} Z", "#0b6e4f", 2)
    a.path(f"M380,{yt:.3f} A400,400 0 0 1 620,{yt:.3f} L620,{yb:.3f} A400,400 0 0 1 380,{yb:.3f} Z", "#ffd23f", 4)
    a.path(f"M620,{yt:.3f} A400,400 0 0 1 620,{yb:.3f} Z", "#d7263d", 2)
    out.append(a)

    a = Art("rounded", bg="#eef2f5")
    a.rect(90, 100, 380, 220, "#2b59c3", rx=40)
    a.rect(540, 100, 370, 220, "#f18f01", rx=110)
    a.rect(90, 400, 820, 180, "#253c78", rx=24)
    a.rect(120, 430, 760, 120, "#d36582", rx=14)
    a.rect(140, 660, 300, 240, "#3bb273", rx=90, rot=-12)
    a.rect(560, 670, 320, 230, "#7768ae", rx=20, rot=8)
    out.append(a)

    a = Art("polys")
    a.poly(_star(250, 250, 190, 75), "#e63946")
    a.poly(_ngon(720, 250, 180, 6, rot=10), "#457b9d")
    a.poly([(90, 700), (360, 700), (360, 620), (520, 760), (360, 900), (360, 820), (90, 820)], "#1d3557")
    a.poly([(700, 540), (760, 730), (700, 920), (640, 730)], "#f4a261")
    a.poly([(820, 930), (940, 930), (900, 520)], "#2a9d8f")
    out.append(a)

    a = Art("blobs", bg="#fdfcf7")
    for (cx, cy, radii, rot, col) in [
        (300, 300, [210, 150, 230, 170, 200, 140], 10, "#ef476f"),
        (700, 330, [180, 240, 160, 220, 170], 40, "#06d6a0"),
        (330, 720, [150, 220, 180, 130, 210, 160, 190], 0, "#118ab2"),
        (720, 720, [200, 120, 190, 150, 230, 140], 25, "#ffd166"),
    ]:
        d, n = _blob(cx, cy, radii, rot)
        a.path(d, col, n)
    d, n = _blob(520, 520, [110, 80, 120, 90, 100], 15)
    a.path(d, "#073b4c", n)
    out.append(a)

    a = Art("leaf")
    a.path("M150,300 C260,80 520,80 640,300 C520,470 260,470 150,300 Z", "#2d6a4f", 2)             # leaf, two tips
    a.path("M780,90 C900,260 930,340 930,400 C930,480 860,540 780,540 C700,540 630,480 630,400 C630,340 660,260 780,90 Z",
           "#1d7fbf", 4)                                                                              # drop, one tip
    a.path("M300,560 A190,190 0 1 0 300,940 A150,190 0 1 1 300,560 Z", "#f4a300", 2)                 # crescent
    a.path("M560,640 C640,560 760,560 840,640 C920,720 920,840 840,920 C780,860 620,860 560,920 C480,840 480,720 560,640 Z",
           "#9d0208", 6)
    out.append(a)

    a = Art("lines")
    a.stroke("M80,100 H920", "#111111", 8, 2)
    a.stroke("M80,170 H920", "#111111", 14, 2)
    a.stroke("M80,260 H920", "#111111", 22, 2)
    a.stroke("M120,360 L460,620", "#c1121f", 14, 2)
    a.stroke("M540,360 L880,440", "#c1121f", 8, 2)
    a.stroke("M540,470 L880,640", "#1f6fd1", 22, 2)
    a.stroke("M110,700 H420 V920 H110 Z", "#111111", 14, 4)
    a.ring(700, 810, 110, 12, "#1f6fd1")
    a.stroke("M480,700 V920", "#2e9b4f", 4, 2)
    a.stroke("M520,700 V920", "#2e9b4f", 8, 2)
    out.append(a)

    a = Art("curvy_lines")
    a.stroke("M80,200 C200,60 320,340 440,200 S680,60 920,200", "#111111", 16, 3, cap="round")
    a.stroke("M100,420 C300,300 300,640 520,520 C700,420 760,560 900,440", "#d6332a", 10, 3, cap="round")
    a.stroke("M150,900 A260,260 0 0 1 670,900", "#1f6fd1", 20, 2)
    a.stroke("M250,900 A160,160 0 0 1 570,900", "#2e9b4f", 12, 2)
    a.stroke("M760,620 C900,620 900,760 780,780 C680,800 700,920 860,930", "#7b2cbf", 14, 3, cap="round")
    out.append(a)

    a = Art("text_bold", bg="#1b998b")
    a.text(500, 430, "COFFEE", 210, "#ffffff")
    a.text(500, 660, "HOUSE", 210, "#f8e16c")
    a.rect(150, 740, 700, 28, "#ffffff")
    out.append(a)

    a = Art("text_small")
    a.circle(500, 300, 190, "#7f1d1d")
    a.circle(500, 300, 150, "#fef3c7")
    a.poly(_star(500, 300, 110, 46), "#7f1d1d")
    a.text(500, 640, "GOLDEN CUP", 110, "#1f2937")
    a.text(500, 750, "Fresh roasted coffee", 64, "#7f1d1d", weight="normal")
    a.text(500, 840, "Since 1998 - Dubai", 44, "#1f2937", weight="normal")
    out.append(a)

    a = Art("logo_combo", bg="#fffaf0")
    a.circle(500, 430, 360, "#3d2c2e")
    a.ring(690, 440, 70, 32, "#fffaf0")                                                  # handle
    a.path("M330,330 H670 V470 A170,170 0 0 1 330,470 Z", "#fffaf0", 4)                 # cup
    a.rect(300, 660, 400, 34, "#fffaf0", rx=17)                                          # saucer
    a.stroke("M430,290 C400,250 460,220 430,170", "#e09f3e", 16, 2, cap="round")
    a.stroke("M510,290 C480,250 540,220 510,170", "#e09f3e", 16, 2, cap="round")
    a.stroke("M590,290 C560,250 620,220 590,170", "#e09f3e", 16, 2, cap="round")
    a.text(500, 930, "CAFE", 130, "#3d2c2e")
    out.append(a)

    a = Art("pie")
    cx, cy, R = 500, 500, 400
    angs = [-90, -20, 45, 110, 150, 215, 270]
    cols = ["#e63946", "#f1a208", "#06a77d", "#005377", "#8338ec", "#ff6fb5"]
    for i, col in enumerate(cols):
        a0, a1 = math.radians(angs[i]), math.radians(angs[i + 1])
        x0, y0, x1, y1 = cx + R * math.cos(a0), cy + R * math.sin(a0), cx + R * math.cos(a1), cy + R * math.sin(a1)
        a.path(f"M{cx},{cy} L{x0:.3f},{y0:.3f} A{R},{R} 0 0 1 {x1:.3f},{y1:.3f} Z", col, 3)
    out.append(a)

    a = Art("tiny")
    x = 80
    for r in (4, 6, 9, 13, 18, 26, 36):
        a.circle(x + r, 120, r, "#111111")
        x += 2 * r + 60
    x = 80
    for gap in (3, 6, 10, 16):
        a.rect(x, 240, 90, 160, "#1f6fd1")
        a.rect(x + 90 + gap, 240, 90, 160, "#1f6fd1")
        x += 180 + gap + 50
    for i, wdt in enumerate((2, 3, 5, 8)):
        a.stroke(f"M80,{500 + i * 50} H920", "#c1121f", wdt, 2)
    x = 80
    for s in (8, 12, 20, 32, 50):
        a.rect(x, 740, s, s, "#2e9b4f")
        a.poly([(x + s + 30, 740 + s), (x + s + 30 + s / 2, 740), (x + s + 30 + s, 740 + s)], "#7b2cbf")
        x += 2 * s + 90
    a.poly(_star(820, 840, 90, 20, n=8), "#111111")
    out.append(a)
    return out


# ------------------------------------------------------------------ helpers
def render_svg(svg: str, w: int, h: int | None = None) -> np.ndarray:
    import resvg_py
    kw = dict(width=int(w), background="white")
    if h:
        kw["height"] = int(h)
    png = resvg_py.svg_to_bytes(svg_string=svg, **kw)
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))


def to_lab(rgb: np.ndarray) -> np.ndarray:
    x = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    x[..., 0] *= 100 / 255
    x[..., 1:] -= 128
    return x


def hex_rgb(h: str):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def nearest_label(lab: np.ndarray, pal_lab: np.ndarray) -> np.ndarray:
    best = np.full(lab.shape[:2], np.inf, np.float32)
    lab_i = np.zeros(lab.shape[:2], np.int32)
    for k, c in enumerate(pal_lab):
        d = ((lab - c) ** 2).sum(-1)
        m = d < best
        best[m] = d[m]
        lab_i[m] = k
    return lab_i


def boundary(L: np.ndarray) -> np.ndarray:
    b = np.zeros(L.shape, bool)
    b[:, :-1] |= L[:, :-1] != L[:, 1:]
    b[:-1] |= L[:-1] != L[1:]
    return b


def orientation(rgbf: np.ndarray, s1: float, s2: float):
    g = cv2.GaussianBlur(rgbf, (0, 0), s1)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur((gx * gx).sum(-1), (0, 0), s2)
    jyy = cv2.GaussianBlur((gy * gy).sum(-1), (0, 0), s2)
    jxy = cv2.GaussianBlur((gx * gy).sum(-1), (0, 0), s2)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return ang, coh


_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_ARITY = dict(M=2, L=2, H=1, V=1, C=6, S=4, Q=4, T=2, A=7)


def count_anchors(svg: str) -> int:
    """Anchor points = drawn segments (a closed path with n segments has n anchors)."""
    n = 0
    for d in re.findall(r'\sd="([^"]*)"', svg):
        for cmd, args in re.findall(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)", d):
            c = cmd.upper()
            if c == "Z":
                continue
            k = len(_NUM.findall(args)) // _ARITY[c]
            n += max(k - 1, 0) if c == "M" else k
    n += 4 * len(re.findall(r"<(?:circle|ellipse)\b", svg))
    for r in re.findall(r"<rect\b[^>]*>", svg):
        n += 8 if re.search(r'\brx="(?!0")', r) else 4
    for p in re.findall(r'<poly(?:gon|line)\b[^>]*points="([^"]*)"', svg):
        n += len(_NUM.findall(p)) // 2
    n += 2 * len(re.findall(r"<line\b", svg))
    return n


# ------------------------------------------------------------------ make
def make():
    for sub in ("truth", "inputs"):
        os.makedirs(os.path.join(EX, sub), exist_ok=True)
    for a in cases():
        svg = a.svg()
        open(os.path.join(EX, "truth", a.name + ".svg"), "w", encoding="utf-8").write(svg)
        big = render_svg(svg, T, T * a.h // a.w)
        Image.fromarray(big).save(os.path.join(EX, "truth", a.name + ".png"))
        # the frame rectangle counts 4 anchors only if a tracer draws it; the truth has it as background
        meta = dict(name=a.name, w=a.w, h=a.h, colors=a.colors, anchors=a.anchors + 4, exact=a.exact)
        json.dump(meta, open(os.path.join(EX, "truth", a.name + ".json"), "w"))
        for lv, (size, ext) in LEVELS.items():
            small = cv2.resize(big, (size, size * a.h // a.w), interpolation=cv2.INTER_AREA)   # exact coverage
            p = os.path.join(EX, "inputs", f"{a.name}_{lv}.{ext}")
            if ext == "jpg":
                Image.fromarray(small).save(p, quality=60)
            else:
                Image.fromarray(small).save(p)
        print("made", a.name, "anchors", a.anchors + 4, "colours", len(a.colors))


def inputs(flt=""):
    return [p for p in sorted(glob.glob(os.path.join(EX, "inputs", "*.*"))) if flt in os.path.basename(p)]


# ------------------------------------------------------------------ contestants
def c_vtracer(path):
    import vtracer
    from vtrace import engine
    rgb = engine.load(path)
    h, w = rgb.shape[:2]
    return vtracer.Config().convert_pixels(np.dstack([rgb, np.full((h, w), 255, np.uint8)]).tobytes(), w, h)


def _preset(name):
    def f(path):
        from vtrace import engine
        return engine.trace(path, engine.Options.from_preset(name)).svg
    return f


CONTESTANTS = {"vtracer": c_vtracer, "today": _preset("auto"), "today_logo": _preset("logo"),
               "clean": _preset("clean"), "auto": _preset("auto"),
               "clean_new": _preset("clean")}                            # scratch slot: a candidate engine version       # "today" = Auto as it was before Phase 3


def run(names, flt=""):
    for name in names:
        out = os.path.join(EX, "out", name)
        os.makedirs(out, exist_ok=True)
        tf = os.path.join(out, "_times.json")
        times = json.load(open(tf)) if os.path.exists(tf) else {}
        fn = CONTESTANTS[name]
        for p in inputs(flt):
            key = os.path.splitext(os.path.basename(p))[0]
            t = time.perf_counter()
            try:
                svg = fn(p)
            except Exception as e:           # a crash is a result too
                print(f"  {name} {key}: FAILED {type(e).__name__}: {e}")
                continue
            times[key] = round(time.perf_counter() - t, 3)
            open(os.path.join(out, key + ".svg"), "w", encoding="utf-8").write(svg)
        json.dump(times, open(tf, "w"))
        v = [times[os.path.splitext(os.path.basename(p))[0]] for p in inputs(flt)
             if os.path.splitext(os.path.basename(p))[0] in times]
        print(f"{name}: {len(v)} traced, mean {np.mean(v):.2f} s, max {np.max(v):.2f} s")


# ------------------------------------------------------------------ score
_TRUTH: dict = {}


def truth(case):
    if case not in _TRUTH:
        meta = json.load(open(os.path.join(EX, "truth", case + ".json")))
        rgb = np.asarray(Image.open(os.path.join(EX, "truth", case + ".png")).convert("RGB"))
        pal = np.array([hex_rgb(c) for c in meta["colors"]], np.uint8)
        pal_lab = to_lab(pal[None])[0]
        lab = to_lab(rgb)
        L = nearest_label(lab, pal_lab)
        b = boundary(L)
        _TRUTH.clear()                       # keep one case in memory
        _TRUTH[case] = dict(meta=meta, rgb=rgb, lab=lab, L=L, b=b, pal=pal, pal_lab=pal_lab)
    return _TRUTH[case]


def score_one(svg: str, case: str, in_size: int) -> dict:
    tr = truth(case)
    H, W = tr["L"].shape
    zoom = W / in_size                      # truth pixels per input pixel
    try:
        rgb = render_svg(svg, W, H)
    except Exception as e:
        return {"error": f"render: {e}"}
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    lab = to_lab(rgb)
    de = np.sqrt(((lab - tr["lab"]) ** 2).sum(-1))
    Lr = nearest_label(lab, tr["pal_lab"])
    bt, br = tr["b"], boundary(Lr)
    out = {"dE": round(float(de.mean()), 3), "match%": round(float((de < 6).mean() * 100), 3)}

    # --- outline distance, both directions (input px)
    dt_r, near_r = cv2.distanceTransformWithLabels((~br).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    dt_t = cv2.distanceTransform((~bt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    a = dt_r[bt] / zoom if br.any() else np.full(int(bt.sum()), 99.0)
    b = dt_t[br] / zoom if br.any() else np.array([99.0])
    out["edge_mean"] = round(float((a.mean() + b.mean()) / 2), 3)
    out["edge95"] = round(float(max(np.percentile(a, 95), np.percentile(b, 95))), 3)
    out["edge_max"] = round(float(max(a.max(), b.max())), 2)

    # --- wobble: direction error on true straight / smooth edges (degrees)
    s1, s2 = max(1.0, 0.15 * zoom), max(2.0, 0.35 * zoom)
    if ("ori", zoom) not in tr:
        tr["ori", zoom] = orientation(tr["pal"][tr["L"]].astype(np.float32), s1, s2)
    ang_t, coh_t = tr["ori", zoom]
    ang_r, _ = orientation(tr["pal"][Lr].astype(np.float32), s1, s2)
    sel = bt & (coh_t > 0.92) & (dt_r < 1.5 * zoom)
    if br.any() and sel.any():
        ys, xs = np.nonzero(br)
        lut = np.zeros(int(near_r.max()) + 1, np.int64)
        lut[near_r[ys, xs]] = ys * W + xs
        q = lut[near_r[sel]]
        d = np.abs(ang_t[sel] - ang_r.ravel()[q])
        d = np.minimum(d, np.pi - d)
        out["wobble"] = round(float(np.degrees(d.mean())), 2)
        out["wobble90"] = round(float(np.degrees(np.percentile(d, 90))), 2)
    else:
        out["wobble"] = out["wobble90"] = 99.0

    # --- wrong-colour patches away from the edges
    wrong = (Lr != tr["L"]) & (dt_t > 0.75 * zoom)
    n, _, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=8)
    out["blobs"] = int((stats[1:, cv2.CC_STAT_AREA] >= (0.3 * zoom) ** 2).sum())
    out["wrong%"] = round(float(wrong.mean() * 100), 3)

    # --- alien colours on the outline (seams / fringes)
    k = max(3, int(round(0.5 * zoom)) | 1)
    Lf = tr["L"].astype(np.float32)
    ker = np.ones((k, k), np.uint8)
    lo, hi = cv2.erode(Lf, ker).astype(np.int32), cv2.dilate(Lf, ker).astype(np.int32)
    band = lo != hi
    if band.any():
        c1, c2, p = tr["pal_lab"][lo[band]], tr["pal_lab"][hi[band]], lab[band]
        v = c2 - c1
        t = np.clip(((p - c1) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-6), 0, 1)
        dist = np.sqrt(((p - (c1 + t[:, None] * v)) ** 2).sum(-1))
        out["alien%"] = round(float((dist > 8).mean() * 100), 2)
    else:
        out["alien%"] = 0.0

    pts = count_anchors(svg)
    out["pts"] = pts
    out["xpts"] = round(pts / tr["meta"]["anchors"], 2) if tr["meta"]["exact"] else None
    ok = (out["edge95"] <= PASS["edge95"] and out["dE"] <= PASS["dE"] and out["wobble"] <= PASS["wobble"]
          and out["blobs"] <= PASS["blobs"] and (out["xpts"] is None or out["xpts"] <= PASS["xpts"]))
    out["pass"] = bool(ok)
    return out


def _score_case(job):
    case, names = job
    cv2.setNumThreads(1)
    res = {}
    for name in names:
        tf = os.path.join(EX, "out", name, "_times.json")
        times = json.load(open(tf)) if os.path.exists(tf) else {}
        for lv in LEVELS:
            key = f"{case}_{lv}"
            sp = os.path.join(EX, "out", name, key + ".svg")
            if not os.path.exists(sp):
                res[name, key] = {"error": "no output"}
                continue
            r = score_one(open(sp, encoding="utf-8").read(), case, LEVELS[lv][0])
            r["sec"] = times.get(key)
            res[name, key] = r
    return res


def score(names, flt=""):
    import multiprocessing
    os.makedirs(os.path.join(EX, "scores"), exist_ok=True)
    case_list = sorted({os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[0] for p in inputs(flt)})
    allres = {}
    for name in names:
        sf = os.path.join(EX, "scores", name + ".json")
        allres[name] = json.load(open(sf)) if os.path.exists(sf) else {}
    with multiprocessing.Pool(min(6, len(case_list))) as pool:
        for part in pool.imap_unordered(_score_case, [(c, names) for c in case_list]):
            for (name, key), r in part.items():
                allres[name][key] = r
    for name in names:
        json.dump(allres[name], open(os.path.join(EX, "scores", name + ".json"), "w"), indent=0)
    table(names, flt)


COLS = ["dE", "edge95", "wobble", "blobs", "alien%", "pts", "xpts", "sec"]


def table(names=None, flt="", detail=False):
    names = names or [os.path.splitext(os.path.basename(p))[0]
                      for p in sorted(glob.glob(os.path.join(EX, "scores", "*.json")))]
    print(f"\n{'contestant':14s} {'level':5s} {'pass':>7s} " + " ".join(f"{c:>7s}" for c in COLS))
    for name in names:
        res = json.load(open(os.path.join(EX, "scores", name + ".json")))
        res = {k: v for k, v in res.items() if flt in k}
        for lv in list(LEVELS) + ["all"]:
            rows = [v for k, v in res.items() if (lv == "all" or k.endswith("_" + lv)) and "error" not in v]
            if not rows:
                continue
            cells = []
            for c in COLS:
                vals = [r[c] for r in rows if r.get(c) is not None]
                cells.append(f"{np.mean(vals):7.2f}" if vals else "      -")
            print(f"{name:14s} {lv:5s} {sum(r['pass'] for r in rows):3d}/{len(rows):<3d} " + " ".join(cells))
        if detail:
            for k, v in sorted(res.items()):
                if "error" in v:
                    print(f"    {k:22s} {v['error']}")
                else:
                    print(f"    {k:22s} {'PASS' if v['pass'] else 'fail'} " + " ".join(
                        f"{c}={v.get(c)}" for c in COLS))


# ------------------------------------------------------------------ deep-zoom sheet
def sheet(key, names):
    case, lv = key.rsplit("_", 1)
    size = LEVELS[lv][0]
    tr = truth(case)
    H, W = tr["L"].shape
    zoom = W / size
    src = [p for p in inputs(key)][0]
    inp = np.asarray(Image.open(src).convert("RGB"))
    cols = [("input", cv2.resize(inp, (W, H), interpolation=cv2.INTER_NEAREST)), ("truth", tr["rgb"])]
    for n in names:
        sp = os.path.join(EX, "out", n, key + ".svg")
        if os.path.exists(sp):
            cols.append((n, cv2.resize(render_svg(open(sp, encoding="utf-8").read(), W, H), (W, H))))
    ys, xs = np.nonzero(tr["b"])
    rng = np.random.default_rng(7)
    win = int(36 * zoom)                    # 36 input pixels wide
    tiles = []
    for i in rng.choice(len(ys), size=4, replace=False):
        y0 = int(np.clip(ys[i] - win // 2, 0, H - win)); x0 = int(np.clip(xs[i] - win // 2, 0, W - win))
        row = [cv2.resize(img[y0:y0 + win, x0:x0 + win], (360, 360), interpolation=cv2.INTER_AREA) for _, img in cols]
        tiles.append(np.hstack([np.pad(r, ((4, 4), (4, 4), (0, 0)), constant_values=255) for r in row]))
    head = np.full((34, tiles[0].shape[1], 3), 255, np.uint8)
    for j, (n, _) in enumerate(cols):
        cv2.putText(head, n, (j * 368 + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    os.makedirs(os.path.join(EX, "sheets"), exist_ok=True)
    out = os.path.join(EX, "sheets", key + ".png")
    Image.fromarray(np.vstack([head] + tiles)).save(out)
    print("sheet:", out)


if __name__ == "__main__":
    plain = [a for a in sys.argv if not a.startswith("--")]
    cmd = plain[1] if len(plain) > 1 else ""
    arg = plain[2].split(",") if len(plain) > 2 else []
    flt = plain[3] if len(plain) > 3 else ""
    if cmd == "make":
        make()
    elif cmd == "run":
        run(arg, flt)
    elif cmd == "score":
        score(arg, flt)
    elif cmd == "table":
        table(arg or None, flt, detail="--detail" in sys.argv)
    elif cmd == "sheet":
        sheet(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else ["vtracer", "today", "clean"])
    else:
        print(__doc__)
