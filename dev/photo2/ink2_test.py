"""ink2_test.py <photo> [key=value ...] : old ink against the new ink (as SVG, rendered), with timings.
keys: win=x0,y0,x1,y1 (0..1), strokes=1, lines= shadows= weight= hatch=1, tag=, th=tile height"""
import os, sys, time, io
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from PIL import Image
import resvg_py
from vtrace import engine, redraw, photo
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo2"
name = sys.argv[1]
kv = dict(a.split("=") for a in sys.argv[2:])
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
rgb = engine.load(f)
h, w = rgb.shape[:2]
win = [float(v) for v in kv["win"].split(",")] if "win" in kv else [0, 0, 1, 1]
TH = int(kv.get("th", 760))


def render(svg, zoom):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=int(w * zoom), height=int(h * zoom), background="white")
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))


def crop(im):
    Hh, Ww = im.shape[:2]
    c = im[int(win[1] * Hh):int(win[3] * Hh), int(win[0] * Ww):int(win[2] * Ww)]
    return cv2.resize(c, (int(TH * c.shape[1] / c.shape[0]), TH), interpolation=cv2.INTER_AREA if c.shape[0] > TH else cv2.INTER_CUBIC)


zoom = max(1.0, TH / ((win[3] - win[1]) * h)) * 1.0
t = time.perf_counter()
old = engine.trace(f, engine.Options.from_preset("ink", classic=True))
t_old = time.perf_counter() - t
args = dict(lines=float(kv.get("lines", 0.5)), shadows=float(kv.get("shadows", 0.5)), weight=float(kv.get("weight", 0.3)),
            hatch=bool(int(kv.get("hatch", 0))), strokes=bool(int(kv.get("strokes", 0))))
t = time.perf_counter()
svg, cleaned, info = redraw.ink_svg(rgb, w, h, key="k1", **args)
t_new = time.perf_counter() - t
t = time.perf_counter()
svg, cleaned, info = redraw.ink_svg(rgb, w, h, key="k1", **args)
t_again = time.perf_counter() - t
st_o, st_n = engine.svg_stats(old.svg), engine.svg_stats(svg)
print(f"{name} {w}x{h}: old {t_old:.1f} s, {st_o['points']} points, {st_o['kb']} KB | new {t_new:.1f} s (slider change {t_again:.1f} s), "
      f"{st_n['points']} points, {st_n['kb']} KB, {info}")
open(os.path.join(OUT, f"ink2_{name}{kv.get('tag', '')}.svg"), "w").write(svg)
tiles = [crop(rgb), crop(render(old.svg, zoom)), crop(render(svg, zoom))]
row = []
for tl in tiles:
    row += [tl, np.full((TH, 6, 3), 200, np.uint8)]
out = os.path.join(OUT, f"ink2_{name}{kv.get('tag', '')}.png")
cv2.imwrite(out, cv2.cvtColor(np.hstack(row[:-1]), cv2.COLOR_RGB2BGR))
print(out)
