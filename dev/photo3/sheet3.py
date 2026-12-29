"""sheet3.py : picture for the user: Illustrator against VectorCraft's free tracer (same photo, same Outline view)."""
import os, re, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import resvg_py
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
PHOTO = r"C:\Aariff\Vector_Tracer\samples\photos\hilux.png"
TW = 760
F1 = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 30)
F2 = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 21)
F3 = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 19)


def box(svg):
    m = re.search(r'viewBox="([^"]+)"', svg)
    if m:
        return [float(v) for v in m.group(1).replace(",", " ").split()]
    head = svg[svg.index("<svg"):svg.index(">", svg.index("<svg"))]
    return [0.0, 0.0, float(re.search(r'\swidth="([0-9.]+)', head).group(1)), float(re.search(r'\sheight="([0-9.]+)', head).group(1))]


def outline(svg, out_w):
    vb = box(svg)
    sw = 1.15 * vb[2] / out_w
    s = re.sub(r"<style.*?</style>", "", svg, flags=re.S)
    s = re.sub(r"<defs>.*?</defs>", "", s, flags=re.S)
    s = re.sub(r'\s(fill|stroke|stroke-width|style|fill-rule|stroke-linecap|stroke-linejoin|stroke-miterlimit|opacity|fill-opacity|class)="[^"]*"', "", s)
    i = s.index(">", s.index("<svg")) + 1
    j = s.rindex("</svg>")
    return s[:i] + f'<g fill="none" stroke="#000000" stroke-width="{sw:.3f}">' + s[i:j] + "</g>" + s[j:]


def svg_tile(tag, win, filled=False):
    svg = open(os.path.join(OUT, tag + ".svg"), encoding="utf-8").read()
    zoom = TW / ((win[2] - win[0]) * 1188) * 1.5
    rw, rh = int(1188 * zoom), int(832 * zoom)
    s = svg if filled else outline(svg, rw)
    im = np.asarray(Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=s, width=rw, height=rh, background="white")))).convert("RGB"))
    return cut(im, win, cv2.INTER_AREA)


def cut(im, win, interp):
    H, W = im.shape[:2]
    c = im[int(win[1] * H):int(win[3] * H), int(win[0] * W):int(win[2] * W)]
    th = int(round(TW * (win[3] - win[1]) * 832 / ((win[2] - win[0]) * 1188)))
    return cv2.resize(c, (TW, th), interpolation=interp)


def titled(t, name, note=""):
    head = Image.new("RGB", (TW, 62), "white")
    d = ImageDraw.Draw(head)
    d.text((8, 4), name, fill=(190, 0, 0), font=F2)
    d.text((8, 34), note, fill=(90, 90, 90), font=F3)
    fr = t.copy()
    cv2.rectangle(fr, (0, 0), (fr.shape[1] - 1, fr.shape[0] - 1), (170, 170, 170), 1)
    return np.vstack([np.asarray(head), fr])


def band(text):
    b = Image.new("RGB", (4 * TW + 3 * 14, 64), (245, 245, 245))
    ImageDraw.Draw(b).text((10, 12), text, fill="black", font=F1)
    return np.asarray(b)


def row(tiles):
    h = max(t.shape[0] for t in tiles)
    out = []
    for t in tiles:
        if t.shape[0] < h:
            t = np.vstack([t, np.full((h - t.shape[0], TW, 3), 255, np.uint8)])
        out += [t, np.full((h, 14, 3), 255, np.uint8)]
    return np.hstack(out[:-1])


COLS = [("ai_hilux_16_colors", "Illustrator Image Trace, 16 Colors", "11.5 s, 864 paths, 9,452 points"),
        ("vc_hilux_16_n15", "VectorCraft's free tracer, 16 Colors", "0.2 s, 883 paths, 14,056 points"),
        ("vc_hilux2x_16_n60", "VectorCraft, photo enlarged 2x first", "0.9 s, 888 paths, 27,972 points"),
        ("proto2_hilux_v1", "My own try-out from yesterday", "15.3 s, 1,089 paths, 29,738 points")]
parts = []
for title, win in (("1. Whole picture, Outline view (same photo for all four)", [0, 0, 1, 1]),
                   ("2. Grille and letters, zoomed, Outline view", [0.58, 0.33, 0.90, 0.66]),
                   ("3. Cab and windows, zoomed, Outline view", [0.20, 0.15, 0.62, 0.50])):
    parts += [band(title), row([titled(svg_tile(t, win), n, note) for t, n, note in COLS]), np.full((18, 4 * TW + 3 * 14, 3), 255, np.uint8)]
win = [0.66, 0.40, 0.86, 0.54]
photo = cv2.cvtColor(cv2.imread(PHOTO), cv2.COLOR_BGR2RGB)
parts += [band("4. The grille in colour (bars are only 2-3 pixels wide)"),
          row([titled(cut(photo, win, cv2.INTER_NEAREST), "The photo's own pixels", ""),
               titled(svg_tile("ai_hilux_16_colors", win, True), "Illustrator, 16 Colors", ""),
               titled(svg_tile("vc_hilux_16_n15", win, True), "VectorCraft, 16 Colors", ""),
               titled(svg_tile("vc_hilux2x_16_n60", win, True), "VectorCraft, photo enlarged 2x first", "")]),
          np.full((18, 4 * TW + 3 * 14, 3), 255, np.uint8),
          band("5. Whole picture in colour"),
          row([titled(cut(photo, [0, 0, 1, 1], cv2.INTER_AREA), "The photo", ""),
               titled(svg_tile("ai_hilux_16_colors", [0, 0, 1, 1], True), "Illustrator, 16 Colors", ""),
               titled(svg_tile("vc_hilux_16_n15", [0, 0, 1, 1], True), "VectorCraft, 16 Colors", ""),
               titled(svg_tile("vc_hilux2x_16_n60", [0, 0, 1, 1], True), "VectorCraft, photo enlarged 2x first", "")])]
sheet = np.vstack(parts)
p = r"C:\Aariff\Vector_Tracer\study_vectorcraft_vs_illustrator.png"
cv2.imwrite(p, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
print(p, sheet.shape)
