"""measure.py : same measures for every SVG in dev/grad/out/<crop>/ + comparison pictures.
usage: measure.py <crop> [methods=a,b,c] [win=x0,y0,x1,y1 (0..1)] [zoom=4] [sheet=1]
Measures
  paths, anchors (dev/vc/anchors.py rule), gradients, KB, time (from times.json)
  psnr        RGB PSNR against the original crop (texture included: no vector can copy engraving lines)
  dE_s        mean CIE76 dE against the original smoothed (sigma 1.5): how close the COLOUR FIELD is
  false_edge% pixels where the vector has a hard colour step (> 5 dE/px) but the smoothed original is calm (< 1.5)
              = the banding / patch effect we want gone
  lost_edge%  of the original's strong edges (> 6 dE/px), the share the vector does not have (> 2) = detail lost"""
import io, json, os, re, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import resvg_py

CROPS = r"C:\Aariff\Vector_Tracer\samples\botanical\crops"
OUT = r"C:\Aariff\Vector_Tracer\dev\grad\out"
PER = {"m": 2, "l": 2, "t": 2, "h": 1, "v": 1, "c": 6, "s": 4, "q": 4, "a": 7}


def anchors(svg):
    n = 0
    for d in re.findall(r'\sd="([^"]*)"', svg):
        for cmd, args in re.findall(r"([MmLlHhVvCcSsQqTtAa])([^MmLlHhVvCcSsQqTtAaZz]*)", d):
            k = len(re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?", args)) // PER[cmd.lower()]
            n += k - 1 if cmd.lower() == "m" else k
    return n


def render(svg, w, h):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h, background="white")
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"))


def lab(rgb):
    x = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return x


def grad_de(L):
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8
    return np.sqrt((gx ** 2 + gy ** 2).sum(-1))


def measure(svg, orig):
    h, w = orig.shape[:2]
    r = render(svg, w, h)
    mse = ((r.astype(np.float64) - orig) ** 2).mean()
    so = cv2.GaussianBlur(orig, (0, 0), 1.5)
    Lo, Lr = lab(so), lab(r)
    de = np.sqrt(((Lo - Lr) ** 2).sum(-1))
    go, gr = grad_de(Lo), grad_de(cv2.GaussianBlur(r, (0, 0), 0.7).astype(np.uint8))
    calm = go < 1.5
    strong = go > 6
    return r, {"psnr": round(10 * np.log10(255 ** 2 / mse), 2), "dE_s": round(float(de.mean()), 2),
               "false_edge%": round(float(((gr > 5) & calm).mean() * 100), 2),
               "lost_edge%": round(float(((gr < 2) & strong).sum() / max(1, strong.sum()) * 100), 1)}


def label(img, text, size=15):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arial.ttf", size)
    except OSError:
        f = ImageFont.load_default()
    d.rectangle([0, 0, im.width, size + 6], fill="white"); d.text((4, 2), text, fill="black", font=f)
    return np.asarray(im)


def outline_svg(svg, sw):
    s = re.sub(r'fill="[^"]*"', 'fill="none"', svg)
    return s.replace("<path ", f'<path stroke="black" stroke-width="{sw}" ')


if __name__ == "__main__":
    crop = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    od = os.path.join(OUT, crop)
    orig = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
    h, w = orig.shape[:2]
    times = json.load(open(os.path.join(od, "times.json")))
    methods = kv["methods"].split(",") if "methods" in kv else sorted(f[:-4] for f in os.listdir(od) if f.endswith(".svg"))
    rows, renders = {}, {}
    print(f"{'method':14s} {'paths':>6s} {'anchors':>8s} {'grads':>5s} {'KB':>7s} {'time':>6s} {'psnr':>6s} {'dE_s':>5s} {'false%':>7s} {'lost%':>6s}")
    for m in methods:
        svg = open(os.path.join(od, m + ".svg"), encoding="utf-8").read()
        r, s = measure(svg, orig)
        s.update(paths=svg.count("<path") + svg.count("<circle") + svg.count("<ellipse"), anchors=anchors(svg),
                 grads=svg.count("<linearGradient") + svg.count("<radialGradient"),
                 KB=round(len(svg.encode()) / 1024, 1), time=times.get(m))
        rows[m], renders[m] = s, (svg, r)
        print(f"{m:14s} {s['paths']:6d} {s['anchors']:8d} {s['grads']:5d} {s['KB']:7.1f} {str(s['time']):>6s} {s['psnr']:6.2f} "
              f"{s['dE_s']:5.2f} {s['false_edge%']:7.2f} {s['lost_edge%']:6.1f}")
    json.dump(rows, open(os.path.join(od, "scores.json"), "w"), indent=1)
    if kv.get("sheet", "1") == "1":
        # sheet: row 1 full crop, row 2 zoom window rendered from the vector at zoom x, row 3 outline view of the window
        win = [float(v) for v in kv.get("win", "0.35,0.35,0.55,0.55").split(",")]
        z = int(kv.get("zoom", 4))
        x0, y0, x1, y1 = int(win[0] * w), int(win[1] * h), int(win[2] * w), int(win[3] * h)
        TW = 330
        cols = []
        allm = [("original", None)] + [(m, renders[m]) for m in methods]
        for m, rr in allm:
            if rr is None:
                full = orig
                zw = cv2.resize(orig[y0:y1, x0:x1], ((x1 - x0) * z, (y1 - y0) * z), interpolation=cv2.INTER_NEAREST)
                ol = np.full_like(zw, 255)
            else:
                svg, full = rr
                big = render(svg, w * z, h * z)
                zw = big[y0 * z:y1 * z, x0 * z:x1 * z]
                ob = render(outline_svg(svg, 0.6 / z * 2), w * z, h * z)
                ol = ob[y0 * z:y1 * z, x0 * z:x1 * z]
            th = int(TW * h / w)
            a = cv2.resize(full, (TW, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(a, (int(x0 * TW / w), int(y0 * th / h)), (int(x1 * TW / w), int(y1 * th / h)), (255, 0, 0), 1)
            zh = int(TW * zw.shape[0] / zw.shape[1])
            b = cv2.resize(zw, (TW, zh), interpolation=cv2.INTER_AREA)
            c = cv2.resize(ol, (TW, zh), interpolation=cv2.INTER_AREA)
            t = m if rr is None else f"{m}: {rows[m]['paths']} paths, dE {rows[m]['dE_s']}, false {rows[m]['false_edge%']}%"
            cols.append(np.vstack([label(a, t, 13), np.full((4, TW, 3), 255, np.uint8), b, np.full((4, TW, 3), 255, np.uint8), c]))
        per = int(kv.get("cols", 4))
        rows_img = []
        for i in range(0, len(cols), per):
            grp = cols[i:i + per]
            while len(grp) < per:
                grp.append(np.full_like(cols[0], 255))
            rows_img.append(np.hstack([np.pad(g, ((0, 8), (0, 8), (0, 0)), constant_values=255) for g in grp]))
        sheet = np.vstack(rows_img)
        p = os.path.join(od, f"sheet_{kv.get('tag', 'all')}.png")
        Image.fromarray(sheet).save(p)
        print("sheet:", p)
