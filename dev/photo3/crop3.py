"""crop3.py win=x0,y0,x1,y1 tag= list=svg tags : photo | flat try-out picture | filled SVG renders, same window, big pixels."""
import sys, os, io, re
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import resvg_py
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
kv = dict(a.split("=", 1) for a in sys.argv[1:])
win = [float(v) for v in kv["win"].split(",")]
TH = int(kv.get("th", 520))
font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 24)
def crop(im, interp):
    H, W = im.shape[:2]
    c = im[int(win[1] * H):int(win[3] * H), int(win[0] * W):int(win[2] * W)]
    TW = int(round(TH * (win[2] - win[0]) * 1188 / ((win[3] - win[1]) * 832)))
    return cv2.resize(c, (TW, TH), interpolation=interp)
def lab(t, name):
    head = Image.new("RGB", (t.shape[1], 36), "white")
    ImageDraw.Draw(head).text((6, 3), name, fill=(200, 0, 0), font=font)
    return np.vstack([np.asarray(head), t])
tiles = []
for p in kv.get("pics", "").split(","):
    if p:
        im = cv2.cvtColor(cv2.imread(p if os.path.isabs(p) else os.path.join(OUT, p)), cv2.COLOR_BGR2RGB)
        tiles.append(lab(crop(im, cv2.INTER_NEAREST), os.path.basename(p)))
for t in kv.get("list", "").split(","):
    if t:
        s = open(os.path.join(OUT, t + ".svg"), encoding="utf-8").read()
        z = 4
        png = resvg_py.svg_to_bytes(svg_string=s, width=1188 * z, height=832 * z, background="white")
        im = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))
        tiles.append(lab(crop(im, cv2.INTER_AREA), t))
cols = int(kv.get("cols", 3))
rows = []
for r in range(0, len(tiles), cols):
    row = tiles[r:r + cols]
    while len(row) < cols:
        row.append(np.full_like(tiles[0], 255))
    rows.append(np.hstack([np.hstack([t, np.full((t.shape[0], 8, 3), 210, np.uint8)]) for t in row]))
p = os.path.join(r"C:\Aariff\Vector_Tracer\dev\photo3", "crop_" + kv.get("tag", "x") + ".png")
cv2.imwrite(p, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print(p)
