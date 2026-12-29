"""small_test.py : a small photo (500x350, like the user's) through the colour trace: as it is, and AI-enlarged first.
Nothing in the app changes. Writes dev/photo3/out/small_*.svg and the picture dev/vc/small_colour.png."""
import io, os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import resvg_py
from vtrace import engine, enhance, vc
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
big = engine.load(r"C:\Aariff\Vector_Tracer\samples\photos\hilux.png")
small = cv2.resize(big, (500, 350), interpolation=cv2.INTER_AREA)
ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])     # a web picture is a JPEG
small = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
h, w = small.shape[:2]
F = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 22)


def fit(svg):
    """SVG written for an enlarged picture -> shown at the small picture's size."""
    import re
    m = re.search(r'width="(\d+)" height="(\d+)"', svg)
    W, H = int(m.group(1)), int(m.group(2))
    return re.sub(r"<svg [^>]*>", f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {W} {H}">', svg, 1)


runs = {}
t = time.perf_counter(); svg, pal, ex = vc.trace_photo(small, None, 16, 15); runs["as it is (1x)"] = (svg, time.perf_counter() - t, ex)
t = time.perf_counter(); svg, pal, ex = vc.trace_photo(small, None, 16, 15, up=3); runs["plain enlarging 3x"] = (svg, time.perf_counter() - t, ex)
for target in (1000, 1600):
    t = time.perf_counter()
    e = enhance.enhance(small, target, "fast")
    te = time.perf_counter() - t
    k = e.shape[1] / w
    svg, pal, ex = vc.trace_photo(e, None, 16, int(round(15 * k * k)))
    runs[f"AI-enlarged to {e.shape[1]}x{e.shape[0]} first"] = (fit(svg), time.perf_counter() - t, ex)
    print(f"  AI enlarging to {e.shape[1]}x{e.shape[0]}: {te:.2f} s")
tiles = []
Z = 3
for name, (svg, dt, ex) in runs.items():
    tag = "small_" + name.split(" ")[0].lower() + name.split(" ")[-2 if "first" in name else -1].replace("(", "").replace(")", "")
    open(os.path.join(OUT, tag + ".svg"), "w", encoding="utf-8").write(svg)
    im = np.asarray(Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=svg, width=w * Z, height=h * Z, background="white")))).convert("RGB"))
    print(f"{name:40s} {dt:5.2f} s  anchors {ex['anchors']}  paths {svg.count('<path')}")
    head = Image.new("RGB", (w * Z, 40), "white")
    ImageDraw.Draw(head).text((8, 6), f"{name}: {dt:.1f} s, {ex['anchors']:,} points", fill=(190, 0, 0), font=F)
    tiles.append(np.vstack([np.asarray(head), im]))
head = Image.new("RGB", (w * Z, 40), "white")
ImageDraw.Draw(head).text((8, 6), "the small photo itself (500x350), shown 3x", fill=(190, 0, 0), font=F)
tiles.insert(0, np.vstack([np.asarray(head), cv2.resize(small, (w * Z, h * Z), interpolation=cv2.INTER_NEAREST)]))
while len(tiles) % 2:
    tiles.append(np.full_like(tiles[0], 255))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
p = r"C:\Aariff\Vector_Tracer\dev\vc\small_colour.png"
cv2.imwrite(p, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print(p)
