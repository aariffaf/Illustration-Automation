"""layers.py : HIERARCHICAL test (experiment G). Prototype base (gradient regions) + a STRUCTURE layer on top:
the thin lines / small marks of the original that the base does not have, grouped into a few colours, each colour
ONE compound path (an editable 'feather lines, dark' object), traced 2x from a soft mask.

usage: layers.py <crop> base=<svg name in out/crop> [groups=6] [tm=6] [de=10] [thr=0.42] [tag=G_layers]
  tm   how much line contrast (L units, band-pass 0.8-3) must be missing from the base
  de   how far the original's colour must be from the base there (dE)
"""
import os, re, sys, time, json
import numpy as np, cv2, vtracer
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from measure import render, lab, CROPS, OUT
from detail import dog
from regrad import hexc


def shift_d(d, ox, oy):
    parts = []
    for cmd, args in re.findall(r"([MmLlCcSsQqTtZzHhVv])([^MmLlCcSsQqTtZzHhVv]*)", d):
        nums = [float(v) for v in re.findall(r"-?(?:\d+\.?\d*|\.\d+)", args)]
        if cmd in "MLCSQT":
            nums = [v + (ox if i % 2 == 0 else oy) for i, v in enumerate(nums)]
        elif cmd == "H":
            nums = [v + ox for v in nums]
        elif cmd == "V":
            nums = [v + oy for v in nums]
        parts.append(cmd + ",".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in nums))
    return "".join(parts)


def structure_layer(rgb, base, groups=6, tm=6.0, de=10.0, thr=0.42, up=2, min_px=4):
    h, w = rgb.shape[:2]
    o7 = cv2.GaussianBlur(rgb, (0, 0), 0.7)
    Lo, Lb = lab(rgb), lab(base)
    d_o, d_b = dog(Lo[..., 0]), dog(Lb[..., 0])
    miss = (np.abs(d_o - d_b) > tm) & (np.abs(d_o) > 5)
    far = np.sqrt(((lab(o7) - Lb) ** 2).sum(-1)) > de
    m = (miss & far).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= min_px; keep[0] = False
    m = keep[cc]
    if m.sum() < 20:
        return "", 0, 0, m
    px = lab(o7)[m].astype(np.float32)
    k = int(min(groups, max(1, len(px) // 150)))
    _, lbl, cent = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                              cv2.KMEANS_PP_CENTERS)
    lm = np.full((h, w), -1, np.int32); lm[m] = lbl.ravel()
    rgbpx = o7[m]
    out, subs = [], 0
    for g in np.argsort(-cent[:, 0]):                         # light lines first, darkest on top
        sel = lm == g
        col = rgbpx[lbl.ravel() == g].mean(0)
        soft = cv2.resize(cv2.GaussianBlur(sel.astype(np.float32), (0, 0), 0.6), (w * up, h * up), interpolation=cv2.INTER_CUBIC)
        v = np.where(soft > thr, 0, 255).astype(np.uint8)
        cfg = vtracer.Config(clustering="bw", mode="spline", filter_speckle=3, corner_threshold=60,
                             length_threshold=4.0, splice_threshold=45, path_precision=2)
        svg = cfg.convert_pixels(np.dstack([v, v, v, np.full_like(v, 255)]).tobytes(), w * up, h * up)
        ds = []
        for p_ in re.findall(r"<path [^>]*/>", svg):
            d = re.search(r'd="([^"]*)"', p_).group(1)
            tx = re.search(r'translate\(([-\d.]+),([-\d.]+)\)', p_)
            if tx:      # fold the offset into the absolute commands (relative ones stay), as regrad.build_svg does
                d = shift_d(d, float(tx.group(1)), float(tx.group(2)))
            ds.append(d); subs += d.count("M")
        if ds:
            out.append(f'<path d="{" ".join(ds)}" fill="{hexc(col)}" fill-rule="evenodd" data-layer="structure"/>')
    return "\n".join(out), len(out), subs, m


if __name__ == "__main__":
    crop = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    od = os.path.join(OUT, crop)
    rgb = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
    h, w = rgb.shape[:2]
    bname = kv.get("base", "A_base")
    base_svg = open(os.path.join(od, bname + ".svg"), encoding="utf-8").read()
    t = time.perf_counter()
    lay, n, subs, m = structure_layer(rgb, render(base_svg, w, h), int(kv.get("groups", 6)), float(kv.get("tm", 6)),
                                      float(kv.get("de", 10)), float(kv.get("thr", 0.42)))
    el = time.perf_counter() - t
    svg = base_svg.replace("</svg>", "<g id=\"structure\">\n" + lay + "\n</g>\n</svg>")
    tag = kv.get("tag", "G_layers")
    open(os.path.join(od, tag + ".svg"), "w", encoding="utf-8").write(svg)
    tp = os.path.join(od, "times.json"); times = json.load(open(tp))
    times[tag] = round(times.get(bname, 0) + el, 2); json.dump(times, open(tp, "w"), indent=1)
    print(f"{crop}: structure layer {n} compound paths, {subs} sub-shapes, mask {m.mean()*100:.1f}% of pixels, +{el:.2f} s")
