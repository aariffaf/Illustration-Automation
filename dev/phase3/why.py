"""why.py name[,name...] : for each contestant, how many exam cases fail which pass mark; plus 'best of' several.
why.py --shift name case_level : is the result shifted against the truth? (tries small shifts, prints the best)"""
import sys, os, json, re
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import exam
SC = os.path.join(exam.EX, "scores")
if sys.argv[1] == "--shift":
    name, key = sys.argv[2], sys.argv[3]
    case, lv = key.rsplit("_", 1)
    svg = open(os.path.join(exam.EX, "out", name, key + ".svg"), encoding="utf-8").read()
    m = re.search(r"<svg\b[^>]*>", svg)
    best = None
    for dy in (-0.5, -0.25, 0.0, 0.25, 0.5):
        row = []
        for dx in (-0.5, -0.25, 0.0, 0.25, 0.5):
            s2 = svg[:m.end()] + f'<g transform="translate({dx} {dy})">' + svg[m.end():].replace("</svg>", "</g></svg>")
            r = exam.score_one(s2, case, exam.LEVELS[lv][0])
            row.append(r["edge95"])
            if best is None or r["edge95"] < best[0]:
                best = (r["edge95"], dx, dy)
        print("  dy %+.2f: " % dy + "  ".join("%.3f" % v for v in row))
    print(f"{name} {key}: smallest edge error {best[0]:.3f} px at shift x {best[1]:+.2f}, y {best[2]:+.2f}  (columns: x shift -0.5 ... +0.5)")
    sys.exit()
names = sys.argv[1].split(",")
P = exam.PASS
res = {n: json.load(open(os.path.join(SC, n + ".json"))) for n in names}
keys = sorted(res[names[0]])
print(f"{'contestant':12s} pass   fails: " + "  ".join(f"{k:>6s}" for k in P) + "    A   B   C")
for n in names:
    r = res[n]
    fails = {k: sum(1 for key in keys if "error" in r[key] or (r[key].get(k) is not None and r[key][k] > P[k])) for k in P}
    lv = [sum(1 for key in keys if key.endswith("_" + L) and r[key].get("pass")) for L in "ABC"]
    print(f"{n:12s} {sum(1 for key in keys if r[key].get('pass')):2d}/48         " + "  ".join(f"{fails[k]:6d}" for k in P)
          + "   " + " ".join(f"{v:3d}" for v in lv))
if len(names) > 1:
    anyp = [key for key in keys if any(res[n][key].get("pass") for n in names)]
    lv = [sum(1 for key in anyp if key.endswith("_" + L)) for L in "ABC"]
    print(f"best of these {len(names)} per picture: {len(anyp)}/48   (A {lv[0]}, B {lv[1]}, C {lv[2]})")
