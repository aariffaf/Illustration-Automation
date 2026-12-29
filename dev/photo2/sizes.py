"""sizes.py : sizes of the pictures pasted into the chat and of the sample photos."""
import glob, os
from PIL import Image
CHAT = r"C:\Users\ASUS\AppData\Local\Temp\claude\1127f2370ec5f6b0\19b92469-b824-430a-a641-a6984771d16b\images"
for p in sorted(glob.glob(os.path.join(CHAT, "*"))) + sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\photos\*")):
    im = Image.open(p)
    print(os.path.basename(p), im.size, im.mode, round(os.path.getsize(p) / 1024), "KB")
