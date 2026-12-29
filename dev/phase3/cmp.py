"""cmp.py old.json [new.json]: what changed between two score files"""
import json, sys
a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2] if len(sys.argv) > 2 else r"C:\Aariff\Vector_Tracer\exam\scores\clean.json"))
keys = ["dE", "edge95", "wobble", "blobs", "pts", "xpts", "sec"]
pa = sum(1 for v in a.values() if v.get("pass")); pb = sum(1 for v in b.values() if v.get("pass"))
print(f"pass {pa} -> {pb} of {len(b)}")
for lv in "ABC":
    xa = [v for k, v in a.items() if k.endswith("_" + lv)]; xb = [v for k, v in b.items() if k.endswith("_" + lv)]
    print(f"  level {lv}: {sum(1 for v in xa if v.get('pass'))} -> {sum(1 for v in xb if v.get('pass'))}   "
          f"sec {sum(v.get('sec', 0) for v in xa) / max(len(xa), 1):.2f} -> {sum(v.get('sec', 0) for v in xb) / max(len(xb), 1):.2f}")
thr = {"dE": 0.05, "edge95": 0.06, "wobble": 0.25, "blobs": 0.5, "pts": 0.5, "xpts": 0.05, "sec": 0.4}
for k in sorted(b):
    x, y = a.get(k, {}), b[k]
    ch = []
    for m in keys:
        u, v = x.get(m), y.get(m)
        if u is None or v is None:
            continue
        if abs(u - v) > thr[m]:
            ch.append(f"{m} {u}->{v}")
    flip = "" if x.get("pass") == y.get("pass") else ("  NOW PASS" if y.get("pass") else "  NOW FAIL")
    if ch or flip:
        print(f"  {k:20s}{flip:10s} " + "; ".join(ch))
print("still failing:", " ".join(k for k in sorted(b) if not b[k].get("pass")))
