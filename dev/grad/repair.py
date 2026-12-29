"""repair.py : Idea 1 "check and repair" (2026-12-28, user: "go on and do step 1").
After the SVG is finished: draw it back into a picture, compare it with the photo in small squares (the mistake map),
and only in the squares where the photo's fine detail is missing, add small shapes for the missing light and dark
specks / streaks, coloured from the photo. 2 rounds. Smooth areas are never touched (no detail there to miss).
Based on the error-budget idea of AmodalSVG (arXiv 2604.10940) and error-driven stroke placement (arXiv 2604.02752).

repair(rgb, svg, exclude=None) -> (svg fragment, info)"""
import re
import numpy as np, cv2
from measure import render, lab
from detail import dog


def _hex(c):
    c = np.clip(np.round(c), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def _mistake_map(dO, dR, tile, e_min, kept_max, exclude):
    """Squares where the photo has fine detail (mean |band-pass| > e_min) and the SVG keeps less than kept_max of it.
    Returned as a smooth pixel mask (no square corners)."""
    h, w = dO.shape
    E = np.abs(dO)
    kept = np.where(np.sign(dO) == np.sign(dR), np.minimum(E, np.abs(dR)), 0)
    th, tw = max(1, h // tile), max(1, w // tile)
    Et = cv2.resize(E, (tw, th), interpolation=cv2.INTER_AREA)
    Kt = cv2.resize(kept, (tw, th), interpolation=cv2.INTER_AREA)
    bad_t = (Et > e_min) & (Kt < kept_max * Et)
    bad = cv2.resize(bad_t.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    bad = cv2.GaussianBlur(bad, (0, 0), tile / 2) > 0.5
    if exclude is not None:
        bad &= ~exclude
    return bad, float(bad_t.mean())


def _blobs(m, a_min, a_max):
    """connected specks of a mask, small ones and huge ones dropped (huge = a tone problem, not missing detail)"""
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    ok = (st[:, cv2.CC_STAT_AREA] >= a_min) & (st[:, cv2.CC_STAT_AREA] <= a_max); ok[0] = False
    return n, cc, st, ok


def _contour_d(mask_crop, x0, y0, scale):
    """outline of one speck as a path; traced on a 2x copy so 1-px streaks keep their width"""
    up = cv2.resize(mask_crop.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    up = np.pad(up, 1)
    cs, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        c = cv2.approxPolyDP(c, 0.9, True)[:, 0, :].astype(np.float64)
        if len(c) < 3:
            continue
        pts = ((c - 1 + 0.5) / 2 + (x0, y0)) * scale       # back to picture pixels (+ half-pixel), then viewBox units
        out.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + "Z")
    return "".join(out)


def repair(rgb, svg, exclude=None, rounds=2, tile=8, e_min=2.0, kept_max=0.6, d=(4.0, 3.0), a_min=2, a_max=500,
           max_marks=25000, n_col=32, alpha=1.0):
    h, w = rgb.shape[:2]
    W = float(re.search(r'viewBox="0 0 ([\d.]+)', svg).group(1)); scale = W / w
    o = cv2.GaussianBlur(rgb, (0, 0), 0.6).astype(np.float32)
    dO = dog(lab(o.astype(np.uint8))[..., 0])
    frags, info = [], {"rounds": [], "marks": 0}
    cur = svg
    for r in range(rounds):
        R = render(cur, w, h)
        dR = dog(lab(R)[..., 0])
        bad, share = _mistake_map(dO, dR, tile, e_min, kept_max, exclude)
        res = dO - dR                                   # >0: the photo has a lighter speck here, <0: darker
        thr = d[min(r, len(d) - 1)]
        marks = []                                      # (priority, colour, d)
        for m in ((res > thr) & bad, (res < -thr) & bad):
            n, cc, st, ok = _blobs(m, a_min, a_max)
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            # colour and priority per speck in one pass
            flat = cc.ravel(); sel = ok[flat]
            cnt = np.bincount(flat[sel], minlength=n).astype(np.float64)
            col = np.stack([np.bincount(flat[sel], o[..., k].ravel()[sel], n) for k in range(3)], 1) / np.maximum(cnt, 1)[:, None]
            pri = np.bincount(flat[sel], np.abs(res).ravel()[sel], n)
            for i in idx:
                x, y, bw, bh, _ = st[i]
                dd = _contour_d(cc[y:y + bh, x:x + bw] == i, x, y, scale)
                if dd:
                    marks.append((pri[i], col[i], dd))
        marks.sort(key=lambda t: -t[0])
        marks = marks[:max(0, max_marks - info["marks"])]
        info["rounds"].append({"bad_share": round(share * 100, 1), "marks": len(marks)})
        if not marks:
            break
        info["marks"] += len(marks)
        # fewer, bigger elements: specks of similar colour share one path (as hatch.py does)
        cols = np.array([m[1] for m in marks], np.float32)
        k = int(min(n_col, max(1, len(marks) // 6)))
        if k > 1:
            labc = cv2.cvtColor(cols[None] / 255, cv2.COLOR_RGB2LAB)[0]
            _, lb, _ = cv2.kmeans(labc, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.3), 2, cv2.KMEANS_PP_CENTERS)
            lb = lb.ravel()
        else:
            lb = np.zeros(len(marks), int)
        g = []
        for c in range(k):
            ii = np.nonzero(lb == c)[0]
            if not len(ii):
                continue
            colr = np.median(cols[ii], 0)
            op = "" if alpha >= 1 else f' fill-opacity="{alpha}"'
            g.append(f'<path d="{"".join(marks[j][2] for j in ii)}" fill="{_hex(colr)}"{op}/>')
        frag = f'<g id="detail-repair-{r + 1}" data-layer="detail-repair">\n' + "\n".join(g) + "\n</g>"
        frags.append(frag)
        cur = cur.replace("</svg>", frag + "\n</svg>")
    return "\n".join(frags), info
