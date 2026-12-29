"""Full-picture comparison: photo | start SVG | GPU-refined SVG, plus a 2x zoom of the busiest area.
usage: compare_full.py <out dir with *_refined.png (run finish.py first)>"""
import sys, os, numpy as np
sys.path[:0] = [r"C:\Aariff\Vector_Tracer\dev\grad", r"C:\Aariff\Vector_Tracer"]
from PIL import Image, ImageDraw, ImageFilter
from measure import render

R = r"C:\Aariff\Vector_Tracer\dev\grad\regress\runs\r1"
od = sys.argv[1]
H_FULL = 700                                    # height of each full picture on the sheet
for f in sorted(os.listdir(od)):
    if not f.endswith("_refined.png"):
        continue
    p = f[:-12]
    org = Image.open(os.path.join(R, p, "original.png")).convert("RGB"); w, h = org.size
    st = Image.fromarray(render(open(os.path.join(R, p, "balanced_off.svg"), encoding="utf-8").read(), w, h))
    rf = Image.open(os.path.join(od, f)).convert("RGB")
    ims, labels = (org, st, rf), ("photo", "start SVG", "GPU refined SVG")
    # busiest area = most edges in the photo, for the zoom strip
    e = np.asarray(org.convert("L").filter(ImageFilter.FIND_EDGES), dtype=float)
    cw, ch = min(w, 260), min(h, 200)
    best, bx, by = -1, 0, 0
    for y in range(0, h - ch + 1, max(1, ch // 4)):
        for x in range(0, w - cw + 1, max(1, cw // 4)):
            s = e[y:y + ch, x:x + cw].sum()
            if s > best: best, bx, by = s, x, y
    sc = H_FULL / h; fw = int(w * sc)
    zw, zh = cw * 2, ch * 2
    W = max(3 * fw, 3 * zw) + 40; Hs = 40 + H_FULL + 40 + zh + 10
    sheet = Image.new("RGB", (W, Hs), "white"); d = ImageDraw.Draw(sheet)
    for i, (im, lab) in enumerate(zip(ims, labels)):
        x0 = i * (W // 3) + 10
        sheet.paste(im.resize((fw, H_FULL), Image.LANCZOS), (x0, 30)); d.text((x0, 10), f"{p}: {lab} (full)", fill="black")
        d.rectangle([x0 + bx * sc, 30 + by * sc, x0 + (bx + cw) * sc, 30 + (by + ch) * sc], outline="red", width=2)
        sheet.paste(im.crop((bx, by, bx + cw, by + ch)).resize((zw, zh), Image.LANCZOS), (x0, 70 + H_FULL))
        d.text((x0, 52 + H_FULL), f"{lab}: zoom 2x of the red box", fill="black")
    sheet.save(os.path.join(od, p + "_compare_full.png")); print(p, sheet.size)
