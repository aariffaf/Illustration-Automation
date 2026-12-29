"""soft.py : STEP 2a - soft shading like a painter's soft brush.
The gradient shapes meet at fake 'band' borders on smooth panels (a car door). A painter would blend those, and keep
only the REAL edges crisp (panel outline, reflection edge, door gap).
SVG, still pure vector (scales without loss):
  <g id="paint"> all the shapes once (in <defs>) </g>
  <use href="#paint" filter="soft blur"/>              soft copy: fake borders blend away
  <use href="#paint" mask="real-edge mask"/>           crisp copy, shown only along the original's real edges
The mask is the original's real edges as a vector shape, feathered. The shapes are stored once, so the file grows
only by the mask outline."""
import re
import numpy as np
import cv2
import vtracer
from measure import lab, grad_de
from layers import shift_d


def edge_mask(rgb, thr=4.0, sigma=1.2, grow=2, parts=None, part_thr=2.0, step_ratio=1.6):
    """real edges of the original: colour change per pixel (Lab, lightly smoothed) above thr, grown a little.
    With object parts (MobileSAM): along a part border a softer edge (> part_thr) also counts - a watercolour petal
    against the paper is a real outline even when it is soft."""
    sm = cv2.GaussianBlur(rgb, (0, 0), sigma)
    g = grad_de(lab(sm))
    m = g > thr
    if parts is not None:
        pb = np.zeros(parts.shape, bool)
        pb[:, 1:] |= parts[:, 1:] != parts[:, :-1]; pb[:, :-1] |= parts[:, 1:] != parts[:, :-1]
        pb[1:] |= parts[1:] != parts[:-1]; pb[:-1] |= parts[1:] != parts[:-1]
        pb = cv2.dilate(pb.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # part borders are ~1-2 px off
        # only STEP-like edges (an outline): seen 2.5x more blurred, a step loses most of its strength, a soft shading
        # ramp (a car reflection) keeps it
        g3 = grad_de(lab(cv2.GaussianBlur(rgb, (0, 0), 3.0)))
        m |= pb & (g > part_thr) & (g > step_ratio * g3)
    m = m.astype(np.uint8)
    if grow:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m > 0


def mask_path(m, up=2):
    h, w = m.shape
    if up != 1:
        m = cv2.resize(m.astype(np.uint8), (w * up, h * up), interpolation=cv2.INTER_NEAREST) > 0
    v8 = np.where(m, 0, 255).astype(np.uint8)
    H, W = v8.shape
    cfg = vtracer.Config(clustering="bw", mode="spline", filter_speckle=4, path_precision=1, corner_threshold=60)
    s = cfg.convert_pixels(np.dstack([v8, v8, v8, np.full_like(v8, 255)]).tobytes(), W, H)
    ds = []
    for p in re.findall(r"<path [^>]*/>", s):
        d = re.search(r'd="([^"]*)"', p).group(1)
        tx = re.search(r"translate\(([-\d.]+),([-\d.]+)\)", p)
        ds.append(shift_d(d, float(tx.group(1)), float(tx.group(2))) if tx else d)
    return " ".join(ds)


def soften(svg, rgb, blur=4.0, thr=4.0, feather=1.0, grow=2, mode="edges", leak=14.0, strong_thr=12.0, leak_near=3.0, flat_max=6, parts=None, part_thr=2.0, step_ratio=1.6):
    """svg straight from regrad (head <defs>...</defs> + paths). blur / feather in ORIGINAL pixels.
    mode "edges": crisp copy along the original's real edges.
    mode "leak" : crisp copy wherever the soft copy changes the colour by more than `leak` (0-255, any channel):
                  a fake band border changes little when blended, a real edge leaking out (ghost line) a lot."""
    h, w = rgb.shape[:2]
    W = float(re.search(r'viewBox="0 0 ([\d.]+)', svg).group(1))
    up = W / w
    head_end = svg.index("</defs>")
    head, rest = svg[:head_end], svg[head_end + len("</defs>"):]
    body = rest.replace("</svg>", "")
    if mode == "both":
        # real edges crisp (as "edges"), PLUS: close to a STRONG edge (object outline), anywhere the soft copy leaks even
        # a little (> leak_near) -> no ghost line on white paper. Fake band borders are never strong edges.
        from measure import render
        blurred = (head + f'<filter id="soft" x="-5%" y="-5%" width="110%" height="110%" color-interpolation-filters="sRGB">'
                   f'<feGaussianBlur stdDeviation="{blur * up:.2f}"/></filter></defs><g filter="url(#soft)">{body}</g></svg>')
        a = render(svg, w, h).astype(np.int16); b = render(blurred, w, h).astype(np.int16)
        D = cv2.GaussianBlur(np.abs(a - b).max(-1).astype(np.uint8), (0, 0), 1.0)
        strong = edge_mask(rgb, strong_thr, grow=0) if strong_thr > 0 else edge_mask(rgb, thr, grow=0, parts=parts, part_thr=part_thr, step_ratio=step_ratio)
        near = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 3) < 4 * blur
        k = np.ones((9, 9), np.uint8)
        flat = (cv2.dilate(a.max(-1).astype(np.uint8), k).astype(np.int16) - cv2.erode(a.min(-1).astype(np.uint8), k)) < flat_max
        m = edge_mask(rgb, thr, grow=grow, parts=parts, part_thr=part_thr, step_ratio=step_ratio) | (near & flat & (D > leak_near))
    elif mode == "leak":
        from measure import render
        blurred = (head + f'<filter id="soft" x="-5%" y="-5%" width="110%" height="110%" color-interpolation-filters="sRGB">'
                   f'<feGaussianBlur stdDeviation="{blur * up:.2f}"/></filter></defs><g filter="url(#soft)">{body}</g></svg>')
        a = render(svg, w, h).astype(np.int16); b = render(blurred, w, h).astype(np.int16)
        D = np.abs(a - b).max(-1).astype(np.uint8)
        m = cv2.GaussianBlur(D, (0, 0), 1.0) > leak
        if grow:
            m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))) > 0
    else:
        m = edge_mask(rgb, thr, grow=grow)
    d = mask_path(m, int(round(up)))
    # picture border: the soft copy mixes with blank space there -> crisp frame, drawn PAST the canvas edge so the
    # feathering does not fade it out at the edge itself
    b, H = 3 * blur * up, h * up
    o = 20 * up
    frame = (f"M{-o:.0f},{-o:.0f}H{W + o:.0f}V{H + o:.0f}H{-o:.0f}Z "
             f"M{b:.1f},{b:.1f}V{H - b:.1f}H{W - b:.1f}V{b:.1f}Z")
    extra = (f'<g id="paint">{body}</g>'
             f'<filter id="soft" x="-5%" y="-5%" width="110%" height="110%" color-interpolation-filters="sRGB">'
             f'<feGaussianBlur stdDeviation="{blur * up:.2f}"/></filter>'
             f'<filter id="feath" color-interpolation-filters="sRGB"><feGaussianBlur stdDeviation="{feather * up:.2f}"/></filter>'
             f'<mask id="edges" maskUnits="userSpaceOnUse" x="{-o:.0f}" y="{-o:.0f}" width="{W + 2 * o:.0f}" height="{H + 2 * o:.0f}">'
             f'<g filter="url(#feath)"><path d="{d}" fill="#fff"/><path d="{frame}" fill="#fff" fill-rule="evenodd"/></g></mask>')
    out = (head + extra + "</defs>\n"
           + '<use href="#paint" filter="url(#soft)"/>\n'
           + '<use href="#paint" mask="url(#edges)"/>\n</svg>')
    return out, {"edge%": round(float(m.mean()) * 100, 1)}
