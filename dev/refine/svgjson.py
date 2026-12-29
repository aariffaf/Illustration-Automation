"""svgjson.py : step 3 trial (2026-12-28). Our SVG <-> a plain shape list that the GPU fitter (diffvg) can read.
Every shape keeps its order, its layer and its paint; all coordinates are in viewBox units.

  shape  = {"layer", "subs": [sub...], "fill": paint|None, "fill_op", "stroke": [r,g,b,a]|None, "sw"}
  sub    = {"pts": [[x,y],...], "ncp": [0|2,...], "closed": bool}     (diffvg layout: a closed path ends at pts[0])
  paint  = {"rgba": [r,g,b,a]}  or  {"grad": id}
  grads  = {id: {"type": "linear", "x1","y1","x2","y2", "stops": [[offset, r,g,b,a],...]}  or  radial "cx","cy","r"}
Colours are 0..1 floats.
to_json(svg) -> dict ; to_svg(dict) -> svg text"""
import re

NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
TOK = re.compile(r"[MmLlHhVvCcSsQqZz]|" + NUM.pattern)


def _col(c):
    c = c.strip()
    if c.startswith("#") and len(c) == 4:
        c = "#" + "".join(ch * 2 for ch in c[1:])
    return [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in rgb[:3])


def parse_d(d, k=1.0):
    """path data -> list of subpaths [{"start", "segs": [("L", p) | ("C", c1, c2, p)], "closed"}], scaled by k"""
    toks = TOK.findall(d)
    subs, cur, i, cmd = [], None, 0, None
    x = y = sx = sy = 0.0
    lx = ly = None                                    # last cubic control point (for S)

    def num():
        nonlocal i
        v = float(toks[i]); i += 1; return v
    while i < len(toks):
        if toks[i][0].isalpha() and toks[i] not in ("e", "E"):
            cmd = toks[i]; i += 1
            if cmd in "Zz":
                if cur:
                    cur["closed"] = True
                x, y = sx, sy; cur = None; lx = None
                continue
        rel = cmd.islower(); C = cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if C == "M":
            x, y = ox + num(), oy + num(); sx, sy = x, y
            cur = {"start": (x, y), "segs": [], "closed": False}; subs.append(cur)
            cmd = "l" if rel else "L"; lx = None
            continue
        if cur is None:                               # drawing after Z without M: start at the last point
            cur = {"start": (x, y), "segs": [], "closed": False}; subs.append(cur); sx, sy = x, y
        if C == "L":
            x, y = ox + num(), oy + num(); cur["segs"].append(("L", (x, y))); lx = None
        elif C == "H":
            x = ox + num() if rel else num(); cur["segs"].append(("L", (x, y))); lx = None
        elif C == "V":
            y = (y + num()) if rel else num(); cur["segs"].append(("L", (x, y))); lx = None
        elif C == "C":
            a = (ox + num(), oy + num()); b = (ox + num(), oy + num()); x, y = ox + num(), oy + num()
            cur["segs"].append(("C", a, b, (x, y))); lx, ly = b
        elif C == "S":
            a = (2 * x - lx, 2 * y - ly) if lx is not None else (x, y)
            b = (ox + num(), oy + num()); x, y = ox + num(), oy + num()
            cur["segs"].append(("C", a, b, (x, y))); lx, ly = b
        elif C == "Q":
            q = (ox + num(), oy + num()); p0 = (x, y); x, y = ox + num(), oy + num()
            a = (p0[0] + 2 / 3 * (q[0] - p0[0]), p0[1] + 2 / 3 * (q[1] - p0[1]))
            b = (x + 2 / 3 * (q[0] - x), y + 2 / 3 * (q[1] - y))
            cur["segs"].append(("C", a, b, (x, y))); lx = None
        else:
            raise ValueError("path command " + cmd)
    out = []
    for s in subs:
        if not s["segs"]:
            continue
        sc = lambda p: [round(p[0] * k, 4), round(p[1] * k, 4)]
        pts, ncp = [sc(s["start"])], []
        segs = s["segs"]
        for j, sg in enumerate(segs):
            last = j == len(segs) - 1
            end = sg[-1]
            closes_on_start = s["closed"] and last and abs(end[0] - s["start"][0]) < 1e-6 and abs(end[1] - s["start"][1]) < 1e-6
            if sg[0] == "C":
                pts += [sc(sg[1]), sc(sg[2])]; ncp.append(2)
            else:
                ncp.append(0)
            if not closes_on_start:
                pts.append(sc(end))
        if s["closed"]:
            e = segs[-1][-1]
            if abs(e[0] - s["start"][0]) >= 1e-6 or abs(e[1] - s["start"][1]) >= 1e-6:
                ncp.append(0)                         # Z draws a straight line back to the start
            elif segs[-1][0] == "L" and len(segs) > 1:
                pass
        out.append({"pts": pts, "ncp": ncp, "closed": s["closed"]})
    return out


def _attrs(tag):
    return dict(re.findall(r'([\w:-]+)="([^"]*)"', tag))


def to_json(svg):
    m = re.search(r'<svg[^>]*>', svg); a = _attrs(m.group(0))
    W, H = (float(v) for v in a["viewBox"].split()[2:4])
    grads = {}
    for gm in re.finditer(r'<(linearGradient|radialGradient)([^>]*)>(.*?)</\1>', svg, re.S):
        ga = _attrs(gm.group(2))
        if ga.get("gradientUnits", "objectBoundingBox") != "userSpaceOnUse" or "gradientTransform" in ga:
            raise ValueError("gradient form not handled: " + gm.group(2)[:120])
        stops = []
        for st in re.finditer(r'<stop([^>]*)/?>', gm.group(3)):
            sa = _attrs(st.group(1))
            stops.append([float(sa.get("offset", "0").rstrip("%")) / (100 if "%" in sa.get("offset", "") else 1),
                          *_col(sa.get("stop-color", "#000")), float(sa.get("stop-opacity", 1))])
        g = {"type": "linear" if gm.group(1) == "linearGradient" else "radial", "stops": stops}
        for k in (("x1", "y1", "x2", "y2") if g["type"] == "linear" else ("cx", "cy", "r")):
            g[k] = float(ga[k])
        grads[ga["id"]] = g
    body = re.sub(r'<defs>.*?</defs>', "", svg, flags=re.S)
    shapes, stack = [], []                            # stack of (layer, scale)
    for t in re.finditer(r'<g\b[^>]*>|</g>|<path\b[^>]*>', body):
        tag = t.group(0)
        if tag == "</g>":
            stack.pop(); continue
        ta = _attrs(tag)
        if tag.startswith("<g"):
            k = stack[-1][1] if stack else 1.0
            tr = ta.get("transform", "")
            if tr:
                sm = re.fullmatch(r"scale\(([\d.]+)\)", tr.strip())
                if not sm:
                    raise ValueError("transform not handled: " + tr)
                k *= float(sm.group(1))
            stack.append((ta.get("id", stack[-1][0] if stack else "base"), k))
            continue
        if "transform" in ta or "style" in ta or "opacity" in ta:
            raise ValueError("path attribute not handled: " + tag[:160])
        layer, k = stack[-1] if stack else ("base", 1.0)
        f = ta.get("fill", "#000")
        if f == "none":
            fill = None
        elif f.startswith("url(#"):
            gid = f[5:-1]
            if k != 1.0:                              # gradient in the scaled user space: keep a scaled copy
                g = dict(grads[gid]); nid = f"{gid}_x{k:g}"
                for kk in ("x1", "y1", "x2", "y2", "cx", "cy", "r"):
                    if kk in g:
                        g[kk] *= k
                grads[nid] = g; gid = nid
            fill = {"grad": gid}
        else:
            fill = {"rgba": _col(f) + [1.0]}
        st = ta.get("stroke", "none")
        stroke = None if st == "none" else _col(st) + [float(ta.get("stroke-opacity", 1))]
        subs = parse_d(ta["d"], k)
        if not subs:
            continue
        shapes.append({"layer": layer, "subs": subs, "fill": fill, "fill_op": float(ta.get("fill-opacity", 1)),
                       "stroke": stroke, "sw": float(ta.get("stroke-width", 1)) * k if stroke else 0.0})
    return {"W": W, "H": H, "width": a.get("width"), "height": a.get("height"), "grads": grads, "shapes": shapes}


def _d(sub):
    p, ncp, f = sub["pts"], sub["ncp"], lambda q: f"{q[0]:.2f} {q[1]:.2f}"
    out, j = ["M" + f(p[0])], 1
    n = len(p)
    for s, c in enumerate(ncp):
        last = s == len(ncp) - 1
        if c == 2:
            e = p[0] if (sub["closed"] and last and j + 2 >= n) else p[j + 2]
            out.append("C" + f(p[j]) + " " + f(p[j + 1]) + " " + f(e)); j += 3
        else:
            e = p[0] if (sub["closed"] and last and j >= n) else p[j]
            out.append("L" + f(e)); j += 1
    if sub["closed"]:
        out.append("Z")
    return "".join(out)


def to_svg(J):
    W, H = J["W"], J["H"]
    used = {s["fill"]["grad"] for s in J["shapes"] if s["fill"] and "grad" in s["fill"]}
    defs = []
    for gid in sorted(used):
        g = J["grads"][gid]
        stops = "".join(f'<stop offset="{max(0, min(1, o)):.3f}" stop-color="{_hex(c)}"' + (f' stop-opacity="{c[3]:.3f}"' if c[3] < 0.999 else "") + "/>"
                        for o, *c in g["stops"])
        if g["type"] == "linear":
            defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{g["x1"]:.2f}" y1="{g["y1"]:.2f}" x2="{g["x2"]:.2f}" y2="{g["y2"]:.2f}">{stops}</linearGradient>')
        else:
            defs.append(f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" cx="{g["cx"]:.2f}" cy="{g["cy"]:.2f}" r="{max(0.01, g["r"]):.2f}">{stops}</radialGradient>')
    out = [f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="{J.get("width") or W}" height="{J.get("height") or H}" viewBox="0 0 {W:g} {H:g}">',
           "<defs>" + "".join(defs) + "</defs>"]
    layer = None
    for s in J["shapes"]:
        if s["layer"] != layer:
            if layer is not None:
                out.append("</g>")
            layer = s["layer"]; out.append(f'<g id="{layer}">')
        f = s["fill"]
        fa = 'fill="none"' if f is None else (f'fill="url(#{f["grad"]})"' if "grad" in f else f'fill="{_hex(f["rgba"])}"')
        if f is not None and s.get("fill_op", 1) < 0.999:
            fa += f' fill-opacity="{s["fill_op"]:.3f}"'
        if s["stroke"]:
            fa += f' stroke="{_hex(s["stroke"])}" stroke-width="{s["sw"]:.2f}" stroke-linecap="round" stroke-linejoin="round"'
            if s["stroke"][3] < 0.999:
                fa += f' stroke-opacity="{s["stroke"][3]:.3f}"'
        out.append(f'<path d="{"".join(_d(u) for u in s["subs"])}" {fa}/>')
    if layer is not None:
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)
