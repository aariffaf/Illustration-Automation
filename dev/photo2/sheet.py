"""sheet.py : one before / after picture for the report (photo | first version | new version)."""
import os
from PIL import Image, ImageDraw, ImageFont
D = r"C:\Aariff\Vector_Tracer\dev\photo2"
rows = [("ink2_jeep_small.png", "Small blurry Jeep (330 x 180 px)  ->  ink drawing"),
        ("ink2_hilux.png", "Red pickup  ->  ink drawing"),
        ("col2_hilux.png", "Red pickup  ->  colour illustration"),
        ("ink2_women_coffee.png", "Illustration with people  ->  ink drawing")]
Wd = 2400
try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 34)
    small = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 26)
except Exception:
    font = small = ImageFont.load_default()
tiles = []
for f, title in rows:
    im = Image.open(os.path.join(D, f)).convert("RGB")
    im = im.resize((Wd, round(im.height * Wd / im.width)), Image.LANCZOS)
    head = Image.new("RGB", (Wd, 96), "white")
    d = ImageDraw.Draw(head)
    d.text((16, 8), title, fill="black", font=font)
    for i, lab in enumerate(("picture given", "before (first version)", "now (new version)")):
        d.text((16 + i * Wd // 3, 58), lab, fill=(110, 110, 110), font=small)
    tiles += [head, im, Image.new("RGB", (Wd, 24), "white")]
out = Image.new("RGB", (Wd, sum(t.height for t in tiles)), "white")
y = 0
for t in tiles:
    out.paste(t, (0, y))
    y += t.height
p = os.path.join(r"C:\Aariff\Vector_Tracer", "before_after_photo_v2.png")
out.save(p)
print(p, out.size)
