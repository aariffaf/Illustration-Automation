"""one.py <svg path> <out png> [filled] : one SVG in outline view (or filled)."""
import sys, io, re, importlib.util
import numpy as np, cv2
from PIL import Image
import resvg_py
src, dst = sys.argv[1], sys.argv[2]
filled = len(sys.argv) > 3
s = open(src, encoding="utf-8").read()
m = re.search(r'viewBox="([^"]+)"', s)
vb = [float(v) for v in m.group(1).replace(",", " ").split()]
rw = 1900
rh = int(round(rw * vb[3] / vb[2]))
if not filled:
    sw = 1.1 * vb[2] / rw
    s = re.sub(r"<style.*?</style>", "", s, flags=re.S)
    s = re.sub(r'\s(fill|stroke|stroke-width|style|fill-rule|stroke-linecap|stroke-linejoin|opacity|class)="[^"]*"', "", s)
    i = s.index(">", s.index("<svg")) + 1
    j = s.rindex("</svg>")
    s = s[:i] + f'<g fill="none" stroke="#000000" stroke-width="{sw:.3f}">' + s[i:j] + "</g>" + s[j:]
png = resvg_py.svg_to_bytes(svg_string=s, width=rw, height=rh, background="white")
im = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))
cv2.imwrite(dst, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
print(dst, im.shape)
