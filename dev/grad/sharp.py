"""sharp.py : SHARP DETAILS on top of the gradient picture (text, logos, grille holes, bolts).
The gradient method is wrong for small hard-edged things (letters break up). A sharp flat tracer (our Clean engine or
trace16) draws them well. Decided per shape, by the picture itself - no text detector:
  for every SMALL shape of the sharp trace, compare how well the sharp trace and the gradient picture match the
  original where that shape is visible; where the sharp one is clearly better, the shape goes on top. Shapes lying
  inside the chosen zone (the hole of an O, the counter of an A) come along so letters stay whole.
Big smooth areas never qualify (size limit), so the body keeps its gradients."""
import re
import numpy as np
import cv2
import vtracer
from measure import render
from layers import shift_d

EL = re.compile(r"<(path|circle|ellipse|rect|polygon|polyline|line)\b[^>]*?/>", re.S)


def _idcol(k):
    k += 1
    return "#%02x%02x%02x" % ((k >> 16) & 255, (k >> 8) & 255, k & 255)


def _select(rgb, base_render, sharp_svg, a_max_frac=0.004, margin=4.0, ratio=0.7, inside=0.7, pad=5, cont_min=25.0, edge_min=18.0, mode="letters", ss_max=99.0, rel=9.0):
    """-> (svg fragment of chosen sharp shapes in their own coordinates, zone mask (h, w), info)"""
    h, w = rgb.shape[:2]
    els = [m for m in EL.finditer(sharp_svg)]
    if not els:
        return "", np.zeros((h, w), bool), {"chosen": 0}
    head = re.search(r"<svg [^>]*>", sharp_svg).group(0)
    # id picture: every shape filled (and stroked) with its own colour, no anti-aliasing
    parts = []
    for k, m in enumerate(els):
        e = m.group(0)
        c = _idcol(k)
        e = re.sub(r'fill="(?!none)[^"]*"', f'fill="{c}"', e)
        e = re.sub(r'stroke="(?!none)[^"]*"', f'stroke="{c}"', e)
        if "fill=" not in e:
            e = e.replace("/>", f' fill="{c}"/>')
        parts.append(e)
    idsvg = head.replace("<svg ", '<svg shape-rendering="crispEdges" ', 1) + "\n".join(parts) + "</svg>"
    idr = render(idsvg, w, h).astype(np.int64)
    vis = (idr[..., 0] << 16) + (idr[..., 1] << 8) + idr[..., 2] - 1        # -1 = white page (no shape)
    sh = render(sharp_svg, w, h).astype(np.float64)
    O = rgb.astype(np.float64)
    eg = np.abs(O - base_render.astype(np.float64)).mean(-1)
    es = np.abs(O - sh).mean(-1)
    n = len(els)
    v = vis.ravel()
    ok = (v >= 0) & (v < n)
    area = np.bincount(v[ok], minlength=n)
    sg = np.bincount(v[ok], weights=eg.ravel()[ok], minlength=n) / np.maximum(area, 1)
    ss = np.bincount(v[ok], weights=es.ravel()[ok], minlength=n) / np.maximum(area, 1)
    a_max = a_max_frac * h * w
    better = (area >= 4) & (area <= a_max) & (sg - ss >= margin) & (ss <= ratio * sg) & (ss <= ss_max)
    # letter-like: the shape stands out from the ring around it (contrast) AND its outline is a hard edge in the
    # original (soft shadows and reflections are not letters - the gradients draw those better)
    gx = cv2.Sobel(O, cv2.CV_64F, 1, 0, ksize=3); gy = cv2.Sobel(O, cv2.CV_64F, 0, 1, ksize=3)
    G = np.sqrt((gx ** 2 + gy ** 2).sum(-1)) / 8.0                                 # ~ colour step per pixel
    V = vis
    order = np.argsort(v, kind="stable"); vs = v[order]
    cont = np.zeros(n); edge = np.zeros(n); mcol = np.zeros((n, 3)); box = {}
    k3 = np.ones((3, 3), np.uint8)
    for k in np.nonzero((area >= 1) & (area <= a_max))[0]:
        idx = order[np.searchsorted(vs, k):np.searchsorted(vs, k, side="right")]
        ys, xs = np.divmod(idx, w)
        y0, y1, x0, x1 = max(ys.min() - 4, 0), min(ys.max() + 5, h), max(xs.min() - 4, 0), min(xs.max() + 5, w)
        m = (V[y0:y1, x0:x1] == k).astype(np.uint8)
        ring = (cv2.dilate(m, k3, iterations=3) > 0) & (m == 0)
        bnd = (m > 0) & (cv2.erode(m, k3) == 0)
        Ob = O[y0:y1, x0:x1]
        mcol[k] = Ob[m > 0].mean(0)
        if ring.any():
            cont[k] = np.abs(mcol[k] - Ob[ring].mean(0)).mean()
        edge[k] = G[y0:y1, x0:x1][bnd].mean()
        box[k] = (y0, y1, x0, x1)
    letter = (cont >= cont_min) & (edge >= edge_min)
    chosen = better & letter & (ss <= rel * cont)
    # group: letter-like shapes right next to a chosen one, in about the same colour, come along (the 'X' of HILUX)
    grp = (~chosen) & letter & (area >= 4) & (area <= a_max) & (sg - ss >= 0) & (ss <= rel * cont)
    n_first = int(chosen.sum())
    for k in np.nonzero(grp)[0]:
        y0, y1, x0, x1 = box[k]
        ids = np.unique(V[max(y0 - 6, 0):y1 + 6, max(x0 - 6, 0):x1 + 6])
        ids = ids[(ids >= 0) & (ids < n)]
        ids = ids[chosen[ids]]
        grp[k] = len(ids) > 0 and area[k] <= 3 * area[ids].max() and np.abs(mcol[ids] - mcol[k]).mean(1).min() < 30
    chosen = chosen | grp
    zone = np.zeros(h * w, bool)
    zone[ok] = chosen[v[ok]]
    zone = cv2.dilate(zone.reshape(h, w).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inz = np.bincount(v[ok], weights=zone.ravel()[ok].astype(float), minlength=n) / np.maximum(area, 1)
    take = chosen | ((area >= 1) & (area <= a_max / 4) & (inz >= inside))
    final_zone = np.zeros(h * w, bool); final_zone[ok] = take[v[ok]]
    final_zone = final_zone.reshape(h, w)
    if not take.any():
        return "", final_zone, {"chosen": 0, "taken": 0, "of": n}
    if mode == "letters":
        # only the letter shapes (own colours); the caller lets the gradient paint run on under the returned zone
        zone_u = cv2.dilate(final_zone.astype(np.uint8), np.ones((pad, pad), np.uint8)) > 0
        frag = "\n".join(els[k].group(0) for k in range(n) if take[k])
        return frag, zone_u, {"first": n_first, "chosen": int(chosen.sum()), "taken": int(take.sum()), "of": n}
    # the zone (letters + a small margin) is REPLACED by the sharp trace: every sharp shape seen there, clipped to
    # the zone outline. No broken gradient letter can peek out beside a sharp one.
    z2 = cv2.dilate(final_zone.astype(np.uint8), np.ones((pad, pad), np.uint8)) > 0
    inzone = np.bincount(v[ok], weights=z2.ravel()[ok].astype(float), minlength=n) > 0
    v8 = np.where(z2, 0, 255).astype(np.uint8)
    cfg = vtracer.Config(clustering="bw", mode="polygon", filter_speckle=1, path_precision=2)
    zsvg = cfg.convert_pixels(np.dstack([v8, v8, v8, np.full_like(v8, 255)]).tobytes(), w, h)
    ds = []
    for p_ in re.findall(r"<path [^>]*/>", zsvg):
        d = re.search(r'd="([^"]*)"', p_).group(1)
        tx = re.search(r"translate\(([-\d.]+),([-\d.]+)\)", p_)
        ds.append(shift_d(d, float(tx.group(1)), float(tx.group(2))) if tx else d)
    clip = f'<clipPath id="sharpzone"><path d="{" ".join(ds)}" clip-rule="evenodd"/></clipPath>'
    # background pieces (not letters) inside the zone take the GRADIENT picture's colour there -> no box/halo
    fill_in = cv2.inpaint(np.ascontiguousarray(base_render[..., :3]).astype(np.uint8),
                          cv2.dilate(final_zone.astype(np.uint8), np.ones((pad + 6, pad + 6), np.uint8)), 5, cv2.INPAINT_TELEA)
    Bf = fill_in.reshape(-1, 3).astype(np.float64)        # gradient colour from just OUTSIDE the letters
    zf = z2.ravel() & ok
    cnt = np.bincount(v[zf], minlength=n)
    bcol = np.stack([np.bincount(v[zf], weights=Bf[zf, c], minlength=n) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    out = []
    for k in range(n):
        if not inzone[k]:
            continue
        e = els[k].group(0)
        if not take[k] and cnt[k] > 0:
            c = "#%02x%02x%02x" % tuple(int(round(x)) for x in np.clip(bcol[k], 0, 255))
            e = re.sub(r'fill="(?!none)[^"]*"', f'fill="{c}"', e)
        out.append(e)
    body = "\n".join(out)
    frag = f'<defs>{clip}</defs>\n<g clip-path="url(#sharpzone)">\n{body}\n</g>'
    return frag, z2, {"first": n_first, "chosen": int(chosen.sum()), "taken": int(take.sum()), "shown": int(inzone.sum()), "of": n}


def compose(base_svg, frag, scale):
    """sharp shapes on top of everything, in the sharp file's own coordinates (scaled to the base's viewBox)."""
    if not frag:
        return base_svg
    g = f'<g id="sharp-details" transform="scale({scale})">\n{frag}\n</g>'
    return base_svg.replace("</svg>", g + "\n</svg>")


def select(rgb, base_render, sharp_svg, texture_frac=0.08, strict_rel=0.15, **kw):
    """Text and logos are a small part of a picture. When the 'letter-like' shapes cover more than texture_frac of
    it, they are texture (feathers, petal stripes), not text: then only the very cleanest flat shapes are kept."""
    frag, zone, info = _select(rgb, base_render, sharp_svg, **kw)
    info["texture"] = False
    if zone.mean() > texture_frac:
        kw["rel"] = strict_rel
        frag, zone, info = _select(rgb, base_render, sharp_svg, **kw)
        info["texture"] = True
    return frag, zone, info
