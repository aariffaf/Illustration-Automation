"""blobs.py <case_level> [contestant]: where are the wrong-colour patches / far edges"""
import sys, os
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np, cv2
import exam
for key in sys.argv[1].split(","):
    name = sys.argv[2] if len(sys.argv) > 2 else "clean"
    case, lv = key.rsplit("_", 1)
    size, ext = exam.LEVELS[lv]
    svg = open(os.path.join(exam.EX, "out", name, key + ".svg"), encoding="utf-8").read()
    tr = exam.truth(case)
    H, W = tr["L"].shape
    zoom = W / size
    rgb = exam.render_svg(svg, W, H)
    lab = exam.to_lab(rgb)
    Lr = exam.nearest_label(lab, tr["pal_lab"])
    bt, br = tr["b"], exam.boundary(Lr)
    dt_t = cv2.distanceTransform((~bt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dt_r = cv2.distanceTransform((~br).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    wrong = (Lr != tr["L"]) & (dt_t > 0.75 * zoom)
    n, lbl, stats, cen = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=8)
    pal = tr["pal"]
    hx = lambda c: "#%02x%02x%02x" % tuple(int(v) for v in c)
    print(key, "blobs:")
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= (0.3 * zoom) ** 2:
            ys, xs = np.nonzero(lbl == i)
            t, r = tr["L"][ys[0], xs[0]], Lr[ys[0], xs[0]]
            print(f"   at ({cen[i][0] / zoom:.1f}, {cen[i][1] / zoom:.1f}) area {stats[i, cv2.CC_STAT_AREA] / zoom ** 2:.2f} px2  box {stats[i, 2] / zoom:.1f}x{stats[i, 3] / zoom:.1f}  true {hx(pal[t])} got {hx(pal[r])}")
    a = dt_r[bt] / zoom
    ys, xs = np.nonzero(bt)
    far = a > 0.5
    if far.any():
        m = np.zeros_like(bt); m[ys[far], xs[far]] = True
        n2, l2, st2, c2 = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
        print("   true edges with no result edge within 0.5 px:", n2 - 1, "places:", [(round(c2[i][0] / zoom, 1), round(c2[i][1] / zoom, 1), round(st2[i, cv2.CC_STAT_AREA] / zoom ** 2, 1)) for i in range(1, min(n2, 9))])
    b = dt_t[br] / zoom
    ys, xs = np.nonzero(br)
    far = b > 0.5
    if far.any():
        m = np.zeros_like(bt); m[ys[far], xs[far]] = True
        n2, l2, st2, c2 = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
        print("   result edges with no true edge within 0.5 px:", n2 - 1, "places:", [(round(c2[i][0] / zoom, 1), round(c2[i][1] / zoom, 1), round(st2[i, cv2.CC_STAT_AREA] / zoom ** 2, 1)) for i in range(1, min(n2, 9))])
