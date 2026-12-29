"""transp_check.py : transparent background in the Clean method. Draws test pictures (ring, a shape inside a ring
with a see-through island, nested shapes with nothing open, light letters on a dark background), traces them with
transparent=True, renders the result WITH transparency and compares with the picture:
the background colour must be see-through, everything else must be covered in the right colour."""
import sys, io, os
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
from PIL import Image
import resvg_py
from vtrace import shapes, engine


def rgba(svg, w, h):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h)
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGBA"))


def test(name, rgb, bgcol=(255, 255, 255)):
    h, w = rgb.shape[:2]
    svg, hexes, st = shapes.trace_clean(rgb, 24, transparent=True)
    out = rgba(svg, w, h)
    is_bg = (np.abs(rgb.astype(int) - np.array(bgcol)).max(-1) < 40)
    k5 = np.ones((5, 5), np.uint8)
    solid_bg = cv2.erode(is_bg.astype(np.uint8), k5) > 0            # away from edges
    solid_fg = cv2.erode((~is_bg).astype(np.uint8), k5) > 0
    a = out[..., 3]
    leak = int((a[solid_bg] > 30).sum())                            # background that is still painted
    hole = int((a[solid_fg] < 225).sum())                           # artwork that went see-through
    col = int((np.abs(out[..., :3].astype(int) - rgb.astype(int)).max(-1)[solid_fg & (a >= 225)] > 40).sum())
    n_shapes = svg.count("<path") + svg.count("<circle") + svg.count("<ellipse")
    print(f"{name:24s} background still painted: {leak:5d} px | artwork see-through: {hole:5d} px | wrong colour: {col:5d} px | "
          f"shapes {n_shapes}, with open holes {svg.count('evenodd')}, colours listed {hexes}")
    return svg


W = 400
img = np.full((W, W, 3), 255, np.uint8)
cv2.circle(img, (200, 200), 150, (200, 30, 40), -1, cv2.LINE_AA)        # red disc
cv2.circle(img, (200, 200), 100, (255, 255, 255), -1, cv2.LINE_AA)      # white hole -> ring
cv2.circle(img, (200, 200), 60, (20, 60, 160), -1, cv2.LINE_AA)         # blue disc inside the hole
cv2.circle(img, (200, 200), 25, (255, 255, 255), -1, cv2.LINE_AA)       # white island inside the blue disc
s1 = test("ring + disc + island", img)
img2 = np.full((W, W, 3), 255, np.uint8)
cv2.rectangle(img2, (40, 40), (360, 360), (30, 30, 30), -1)
cv2.circle(img2, (200, 200), 120, (240, 190, 40), -1, cv2.LINE_AA)      # yellow disc on black: nothing see-through inside
cv2.rectangle(img2, (170, 170), (230, 230), (30, 30, 30), -1)           # black square inside the yellow disc
s2 = test("nested, nothing open", img2)
img3 = np.full((W, W, 3), (25, 40, 90), np.uint8)                       # dark background
cv2.putText(img3, "BOA8", (30, 240), cv2.FONT_HERSHEY_DUPLEX, 4.2, (250, 250, 250), 14, cv2.LINE_AA)
s3 = test("light letters on dark", img3, bgcol=(25, 40, 90))
img4 = np.full((W, W, 3), 255, np.uint8)                                # ring > disc > ring > see-through centre
for rad, c in ((180, (30, 120, 60)), (140, (240, 200, 60)), (100, (30, 120, 60)), (60, (255, 255, 255))):
    cv2.circle(img4, (200, 200), rad, c, -1, cv2.LINE_AA)
s4 = test("shapes stacked 3 deep", img4)
gold = engine.load(r"C:\Aariff\Vector_Tracer\samples\gold_logo.png")
s5 = test("sample gold logo", gold)
d = os.path.dirname(os.path.abspath(__file__))
chk = np.full((W, W, 3), 255, np.uint8)
chk[(np.indices((W, W)).sum(0) // 20) % 2 == 0] = 190                    # checkerboard
tiles = []
for svg, src in ((s1, img), (s2, img2), (s3, img3), (s4, img4)):
    o = rgba(svg, W, W).astype(float)
    al = o[..., 3:4] / 255
    tiles.append(np.vstack([src, (o[..., :3] * al + chk * (1 - al)).astype(np.uint8)]))
cv2.imwrite(os.path.join(d, "transp_check.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
print("picture (top: input, bottom: result over a checkerboard):", os.path.join(d, "transp_check.png"))
