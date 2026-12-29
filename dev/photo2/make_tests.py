"""make_tests.py : test photos for the photo -> drawing work.
The user pasted these pictures into the chat as examples of the problem (2026-12-25):
  5.png = the red pickup photo, 3.png = a chat screenshot that holds the sharpened Jeep.
Small / blurry versions are made here from them (shrunk + JPEG), so every test picture has a sharp twin."""
import os
import numpy as np
from PIL import Image
CHAT = r"C:\Users\ASUS\AppData\Local\Temp\claude\1127f2370ec5f6b0\19b92469-b824-430a-a641-a6984771d16b\images"
OUT = r"C:\Aariff\Vector_Tracer\samples\photos"


def flat(im):
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB")


hil = flat(Image.open(os.path.join(CHAT, "5.png")))
hil.save(os.path.join(OUT, "hilux.png"))
shot = flat(Image.open(os.path.join(CHAT, "3.png")))
a = np.asarray(shot).astype(int)
# the white card that holds the picture: find the Jeep by its dark pixels inside the card area
card = a[310:765, 160:850]
dark = card.sum(-1) < 600
ys, xs = np.nonzero(dark)
x0, x1, y0, y1 = xs.min() + 160, xs.max() + 160, ys.min() + 310, ys.max() + 310
pad = 22
box = (max(165, x0 - pad), max(345, y0 - pad), min(845, x1 + pad), min(760, y1 + pad))
jeep = shot.crop(box)
jeep.save(os.path.join(OUT, "jeep_mid.png"))
print("hilux", hil.size, "jeep_mid", jeep.size, "box", box)
for name, im, wide, q in (("hilux_small", hil, 420, 45), ("jeep_small", jeep, 330, 50)):
    s = wide / im.size[0]
    small = im.resize((wide, int(round(im.size[1] * s))), Image.BICUBIC)
    small.save(os.path.join(OUT, name + ".jpg"), quality=q)
    print(name, small.size, os.path.getsize(os.path.join(OUT, name + ".jpg")) // 1024, "KB")
