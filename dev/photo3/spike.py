"""spike.py <svg> : look inside one of our SVG results (read only) and find tall, narrow sub-paths (the "spike")."""
import re, sys, os
sys.stdout.reconfigure(encoding="utf-8")
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
print(os.path.getsize(p), "bytes;", s[:s.index(">") + 1][:300])
tags = re.findall(r"<(path|rect|g|circle|ellipse|polygon)\b([^>]*)>", s)
print("elements:", {t: sum(1 for a, _ in tags if a == t) for t in set(a for a, _ in tags)})
fills = re.findall(r'fill="([^"]+)"', s)
print("fills:", sorted(set(fills))[:40], "| strokes:", sorted(set(re.findall(r'stroke="([^"]+)"', s))),
      "| widths:", sorted(set(re.findall(r'stroke-width="([^"]+)"', s))))
vb = re.search(r'viewBox="([^"]+)"', s)
print("viewBox:", vb.group(1) if vb else None)
num = re.compile(r"-?\d*\.?\d+(?:e-?\d+)?")
found = []
for pi, m in enumerate(re.finditer(r'<path\b([^>]*)\bd="([^"]+)"([^>]*)>', s)):
    d = m.group(2)
    attrs = (m.group(1) + m.group(3)).strip()
    for sub in re.findall(r"M[^M]+", d):
        cmds = re.findall(r"([MLCAZ])([^MLCAZ]*)", sub)
        xs, ys, kinds = [], [], []
        for c, a in cmds:
            v = [float(x) for x in num.findall(a)]
            kinds.append(c)
            if c in "ML":
                xs += v[0::2]; ys += v[1::2]
            elif c == "C":
                xs += v[0::2]; ys += v[1::2]
            elif c == "A":
                for k in range(0, len(v), 7):
                    xs.append(v[k + 5]); ys.append(v[k + 6])
        if not xs:
            continue
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        found.append((h / max(w, 1e-6), w, h, min(xs), min(ys), pi, attrs[:60], "".join(kinds)[:40], sub[:400]))
print("sub-paths:", len(found))
W, H = [float(v) for v in vb.group(1).split()][2:] if vb else (0, 0)
cand = [f for f in found if f[2] > 0.08 * H and f[0] > 2.5 and f[4] < 0.45 * H]
cand.sort(key=lambda f: -f[2])
for f in cand[:8]:
    print(f"ratio {f[0]:.1f}  w {f[1]:.1f}  h {f[2]:.1f}  at x {f[3]:.1f} y {f[4]:.1f}  path#{f[5]} [{f[6]}] cmds {f[7]}\n   {f[8]}\n")
