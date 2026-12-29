"""h2h.py a b [--short] : picture by picture, contestant a against contestant b."""
import sys, os, json
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
import exam
a, b = sys.argv[1], sys.argv[2]
A = json.load(open(os.path.join(exam.EX, "scores", a + ".json")))
B = json.load(open(os.path.join(exam.EX, "scores", b + ".json")))
quiet = "--short" in sys.argv


def num(v, w, d):
    return f"{v:{w}.{d}f}" if v is not None else " " * (w - 1) + "-"


def row(r):
    return f"{'PASS' if r['pass'] else 'fail'} {num(r['edge95'], 6, 2)} {num(r['blobs'], 5, 0)} {num(r['xpts'], 5, 2)} {num(r['dE'], 4, 1)}"


if not quiet:
    print(f"{'picture':22s} | {a:>28s} | {b:>28s}")
    print(f"{'':22s} | pass edge95 blobs  xpts   dE | pass edge95 blobs  xpts   dE")
win = {"edge95": [0, 0, 0], "blobs": [0, 0, 0], "xpts": [0, 0, 0], "dE": [0, 0, 0]}
only_a, only_b = [], []
for k in sorted(A):
    x, y = A[k], B[k]
    if x["pass"] and not y["pass"]:
        only_a.append(k)
    if y["pass"] and not x["pass"]:
        only_b.append(k)
    mark = "  <-- only " + b if (y["pass"] and not x["pass"]) else ("  <-- only " + a if (x["pass"] and not y["pass"]) else "")
    if not quiet:
        print(f"{k:22s} | {row(x)} | {row(y)}{mark}")
    for m in win:
        if x.get(m) is None or y.get(m) is None:
            continue
        win[m][0 if x[m] < y[m] - 1e-9 else 1 if y[m] < x[m] - 1e-9 else 2] += 1
print(f"passes: {a} {sum(1 for k in A if A[k]['pass'])}/48, {b} {sum(1 for k in B if B[k]['pass'])}/48")
print(f"only {a} passes ({len(only_a)}): {', '.join(only_a)}")
print(f"only {b} passes ({len(only_b)}): {', '.join(only_b)}")
for m, (wa, wb, tie) in win.items():
    print(f"{m:7s}: {a} better on {wa}, {b} better on {wb}, equal on {tie}")
for m in ("edge95", "blobs", "xpts", "dE"):
    va = [A[k][m] for k in A if A[k].get(m) is not None]
    vb = [B[k][m] for k in B if B[k].get(m) is not None]
    print(f"{m:7s} middle value (median): {a} {np.median(va):.2f}, {b} {np.median(vb):.2f};  mean: {a} {np.mean(va):.2f}, {b} {np.mean(vb):.2f}")
