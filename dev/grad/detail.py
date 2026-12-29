"""detail.py : scores the three kinds of information SEPARATELY (geometry / internal structure / appearance)
and draws enlarged side-by-side windows.

usage: detail.py <crop> methods=a,b,c [win=x0,y0,x1,y1 (0..1)] [zoom=4] [tag=name] [cols=4]

Masks are built from the ORIGINAL only (same masks for every method):
  geometry   object outlines / big tone boundaries: edges of the original blurred sigma 2.5, > 4 dE per px
  structure  thin lines and small marks (veins, feather lines, petal folds, stamens): band-pass (DoG 0.8 - 3) of
             lightness with |value| > 5 L, at least 3 px from a geometry edge
  appearance everything else (the calm insides)
Scores
  geo_rec%     share of geometry edge pixels where the vector keeps >= half of the original's edge strength
  struct%      structure contrast kept: sum(min(|d_vec|,|d_orig|) where the sign agrees) / sum(|d_orig|), 100 = all
  dE_calm      colour error in the calm insides (vs the original smoothed sigma 1.5)
  false%       hard steps in the vector where the original is calm (the patch effect) (as measure.py)
  tex%         fine texture energy in the calm insides, vector vs original (100 = as textured as the original;
               engraving grain counts here, so 100 is not the goal: it says how flat the insides are)"""
import os, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from measure import render, lab, grad_de, label, CROPS, OUT


def dog(L):
    return cv2.GaussianBlur(L, (0, 0), 0.8) - cv2.GaussianBlur(L, (0, 0), 3.0)


def masks(orig):
    Lo = lab(orig)
    gc = grad_de(lab(cv2.GaussianBlur(orig, (0, 0), 2.5)))
    geo = gc > 4
    do = dog(Lo[..., 0])
    near = cv2.dilate(geo.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    struct = (np.abs(do) > 5) & ~near
    go = grad_de(lab(cv2.GaussianBlur(orig, (0, 0), 1.5)))
    calm = ~near & ~(cv2.dilate(struct.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return dict(geo=geo, struct=struct, calm=calm, gc=gc, do=do, go=go)


def scores(orig, r, M=None):
    M = M or masks(orig)
    gr = grad_de(lab(cv2.GaussianBlur(r, (0, 0), 2.5)))
    geo_rec = float((gr[M["geo"]] >= 0.5 * M["gc"][M["geo"]]).mean() * 100)
    dr = dog(lab(r)[..., 0])
    s = M["struct"]
    do = M["do"][s]; dv = dr[s]
    kept = np.where(np.sign(do) == np.sign(dv), np.minimum(np.abs(do), np.abs(dv)), 0).sum() / max(np.abs(do).sum(), 1e-9)
    so = cv2.GaussianBlur(orig, (0, 0), 1.5)
    de = np.sqrt(((lab(so) - lab(r)) ** 2).sum(-1))
    c = M["calm"]
    g_r = grad_de(lab(cv2.GaussianBlur(r, (0, 0), 0.7)))
    false = float(((g_r > 5) & (M["go"] < 1.5)).mean() * 100)
    tex = float(np.abs(dr[c]).mean() / max(np.abs(M["do"][c]).mean(), 1e-9) * 100)
    return {"geo_rec%": round(geo_rec, 1), "struct%": round(float(kept) * 100, 1), "dE_calm": round(float(de[c].mean()), 2),
            "false%": round(false, 2), "tex%": round(tex, 0)}


def svg_stats(svg):
    return {"paths": svg.count("<path"), "grads": svg.count("<linearGradient") + svg.count("<radialGradient"),
            "KB": round(len(svg.encode()) / 1024, 1)}


if __name__ == "__main__":
    import json
    crop = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    od = os.path.join(OUT, crop)
    orig = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
    h, w = orig.shape[:2]
    M = masks(orig)
    times = json.load(open(os.path.join(od, "times.json")))
    methods = kv["methods"].split(",")
    print(f"mask share: geometry {M['geo'].mean()*100:.1f}%  structure {M['struct'].mean()*100:.1f}%  calm {M['calm'].mean()*100:.1f}%")
    print(f"{'method':16s} {'paths':>6s} {'grads':>5s} {'KB':>6s} {'time':>5s} {'geo_rec%':>8s} {'struct%':>7s} {'dE_calm':>7s} {'false%':>6s} {'tex%':>5s}")
    rows, rend = {}, {}
    for m in methods:
        svg = open(os.path.join(od, m + ".svg"), encoding="utf-8").read()
        r = render(svg, w, h)
        s = {**svg_stats(svg), "time": times.get(m), **scores(orig, r, M)}
        rows[m], rend[m] = s, svg
        print(f"{m:16s} {s['paths']:6d} {s['grads']:5d} {s['KB']:6.0f} {str(s['time']):>5s} {s['geo_rec%']:8.1f} {s['struct%']:7.1f} "
              f"{s['dE_calm']:7.2f} {s['false%']:6.2f} {s['tex%']:5.0f}")
    json.dump(rows, open(os.path.join(od, f"detail_{kv.get('tag', 'x')}.json"), "w"), indent=1)
    if "win" in kv:
        win = [float(v) for v in kv["win"].split(",")]
        z = int(kv.get("zoom", 4))
        x0, y0, x1, y1 = int(win[0] * w), int(win[1] * h), int(win[2] * w), int(win[3] * h)
        TW = int(kv.get("tw", 420))
        tiles = []
        zw = cv2.resize(orig[y0:y1, x0:x1], ((x1 - x0) * z, (y1 - y0) * z), interpolation=cv2.INTER_CUBIC)
        th = int(TW * zw.shape[0] / zw.shape[1])
        tiles.append(label(cv2.resize(zw, (TW, th), interpolation=cv2.INTER_AREA), "original", 13))
        for m in methods:
            big = render(rend[m], w * z, h * z)[y0 * z:y1 * z, x0 * z:x1 * z]
            s = rows[m]
            tiles.append(label(cv2.resize(big, (TW, th), interpolation=cv2.INTER_AREA),
                               f"{m}: {s['paths']}p  struct {s['struct%']}%  geo {s['geo_rec%']}%  false {s['false%']}%", 13))
        per = int(kv.get("cols", 4))
        rows_img = []
        for i in range(0, len(tiles), per):
            g = tiles[i:i + per]
            while len(g) < per:
                g.append(np.full_like(tiles[0], 255))
            rows_img.append(np.hstack([np.pad(t, ((0, 6), (0, 6), (0, 0)), constant_values=255) for t in g]))
        p = os.path.join(od, f"zoom_{kv.get('tag', 'x')}.png")
        Image.fromarray(np.vstack(rows_img)).save(p)
        print("sheet:", p)
