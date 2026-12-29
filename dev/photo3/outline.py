"""outline.py : every SVG in out/ the way Illustrator's Outline view shows it (thin black path lines, no fills).
usage: outline.py [name-filter] [win=x0,y0,x1,y1] [cols=3] [tag=] [th=tile height] [list=a,b,c exact tags in order] [filled=1]"""
import os, re, sys, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import resvg_py
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
PHOTO = r"C:\Aariff\Vector_Tracer\samples\photos"
args = [a for a in sys.argv[1:] if "=" not in a]
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
flt = args[0] if args else ""
win = [float(v) for v in kv["win"].split(",")] if "win" in kv else [0, 0, 1, 1]
cols = int(kv.get("cols", 3))
TH = int(kv.get("th", 560))
filled = bool(int(kv.get("filled", 0)))


def box(svg: str) -> list:
    m = re.search(r'viewBox="([^"]+)"', svg)
    if m:
        return [float(v) for v in m.group(1).replace(",", " ").split()]
    head = svg[svg.index("<svg"):svg.index(">", svg.index("<svg"))]
    w = float(re.search(r'\swidth="([0-9.]+)', head).group(1))
    h = float(re.search(r'\sheight="([0-9.]+)', head).group(1))
    return [0.0, 0.0, w, h]


def outline(svg: str, out_w: int) -> str:
    vb = box(svg)
    sw = 1.1 * vb[2] / out_w
    s = re.sub(r"<style.*?</style>", "", svg, flags=re.S)
    s = re.sub(r'\s(fill|stroke|stroke-width|style|fill-rule|stroke-linecap|stroke-linejoin|stroke-miterlimit|opacity|fill-opacity|class)="[^"]*"', "", s)
    i = s.index(">", s.index("<svg")) + 1
    j = s.rindex("</svg>")
    return s[:i] + f'<g fill="none" stroke="#000000" stroke-width="{sw:.3f}">' + s[i:j] + "</g>" + s[j:]


def render(svg: str, w: int, h: int) -> np.ndarray:
    png = resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h, background="white")
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))


files = sorted(f for f in os.listdir(OUT) if f.endswith(".svg") and flt in f)
if "list" in kv:
    want = kv["list"].split(",")
    files = [f"{t}.svg" for t in want if os.path.exists(os.path.join(OUT, f"{t}.svg"))]
font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 26)
tiles = []
for f in files:
    svg = open(os.path.join(OUT, f), encoding="utf-8").read()
    vb = box(svg)
    asp = vb[3] / vb[2]
    zoom = max(1.0, 1.0 / (win[3] - win[1])) * 1.6
    rw = int(1188 * zoom)
    rh = int(round(rw * asp))
    im = render(svg if filled else outline(svg, rw), rw, rh)
    c = im[int(win[1] * rh):int(win[3] * rh), int(win[0] * rw):int(win[2] * rw)]
    TW = int(round(TH * (win[2] - win[0]) * 1188 / ((win[3] - win[1]) * 832)))
    c = cv2.resize(c, (TW, TH), interpolation=cv2.INTER_AREA)
    head = Image.new("RGB", (c.shape[1], 40), "white")
    ImageDraw.Draw(head).text((8, 4), f[:-4], fill=(200, 0, 0), font=font)
    tiles.append(np.vstack([np.asarray(head), c]))
    print(f, im.shape)
rows = []
for r in range(0, len(tiles), cols):
    row = tiles[r:r + cols]
    while len(row) < cols:
        row.append(np.full_like(tiles[0], 255))
    rows.append(np.hstack([np.hstack([t, np.full((t.shape[0], 8, 3), 210, np.uint8)]) for t in row]))
sheet = np.vstack(rows)
p = os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo3", f"sheet_{kv.get('tag', flt or 'all')}.png")
cv2.imwrite(p, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
print(p, sheet.shape)
