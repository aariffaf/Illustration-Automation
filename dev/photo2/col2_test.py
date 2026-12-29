"""col2_test.py <photo> [key=value ...] : first colour-illustration method against the new one (SVG, rendered).
keys: win=x0,y0,x1,y1 (0..1), colors=, lines=, weight=, strokes=1, tag=, th="""
import os, sys, time, io
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from PIL import Image
import resvg_py
from vtrace import engine
D = r"C:\Aariff\Vector_Tracer\samples\photos"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo2"
name = sys.argv[1]
kv = dict(a.split("=") for a in sys.argv[2:])
f = os.path.join(D, [p for p in os.listdir(D) if os.path.splitext(p)[0] == name][0])
rgb = engine.load(f)
h, w = rgb.shape[:2]
win = [float(v) for v in kv["win"].split(",")] if "win" in kv else [0, 0, 1, 1]
TH = int(kv.get("th", 700))
over = {}
if "colors" in kv:
    over["max_colors"] = int(kv["colors"])
for k in ("lines", "weight"):
    if k in kv:
        over[k] = float(kv[k])
if "strokes" in kv:
    over["strokes"] = bool(int(kv["strokes"]))


def render(svg, zoom):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=int(w * zoom), height=int(h * zoom), background="white")
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))


def crop(im):
    Hh, Ww = im.shape[:2]
    c = im[int(win[1] * Hh):int(win[3] * Hh), int(win[0] * Ww):int(win[2] * Ww)]
    return cv2.resize(c, (int(TH * c.shape[1] / c.shape[0]), TH), interpolation=cv2.INTER_AREA if c.shape[0] > TH else cv2.INTER_CUBIC)


zoom = max(1.0, TH / ((win[3] - win[1]) * h))
t = time.perf_counter(); old = engine.trace(f, engine.Options.from_preset("cartoon", classic=True)); t_old = time.perf_counter() - t
t = time.perf_counter(); new = engine.trace(f, engine.Options.from_preset("cartoon", **over)); t_new = time.perf_counter() - t
t = time.perf_counter(); new = engine.trace(f, engine.Options.from_preset("cartoon", **over)); t_again = time.perf_counter() - t
so, sn = old.stats, new.stats
print(f"{name} {w}x{h}: old {t_old:.1f} s, {so['paths']} paths, {so['points']} points, {so['kb']} KB | new {t_new:.1f} s "
      f"(again {t_again:.1f} s), {sn['paths']} paths, {sn['points']} points, {sn['kb']} KB, colours {sn['colors']}, {new.palette}")
open(os.path.join(OUT, f"col2_{name}{kv.get('tag', '')}.svg"), "w").write(new.svg)
tiles = [crop(rgb), crop(render(old.svg, zoom)), crop(render(new.svg, zoom))]
row = []
for tl in tiles:
    row += [tl, np.full((TH, 6, 3), 200, np.uint8)]
out = os.path.join(OUT, f"col2_{name}{kv.get('tag', '')}.png")
cv2.imwrite(out, cv2.cvtColor(np.hstack(row[:-1]), cv2.COLOR_RGB2BGR))
print(out)
