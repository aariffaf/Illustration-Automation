"""ff_disk.py [filter] : trace every exam picture with the engine as it is now and compare with the results on disk
(exam/out/clean = the version that was scored). Nothing on disk is changed."""
import sys, os, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from vtrace import fastfit
import exam
fastfit.warm_up()
flt = sys.argv[1] if len(sys.argv) > 1 else ""
fn = exam.CONTESTANTS["clean"]
same = diff = 0
tot = {"A": 0.0, "B": 0.0, "C": 0.0}
for p in exam.inputs(flt):
    key = os.path.splitext(os.path.basename(p))[0]
    t = time.perf_counter(); new = fn(p); dt = time.perf_counter() - t
    tot[key[-1]] += dt
    old = open(os.path.join(exam.EX, "out", "clean", key + ".svg"), encoding="utf-8").read()
    if new == old:
        same += 1
    else:
        diff += 1
        from PIL import Image
        w, h = Image.open(p).size
        ia, ib = exam.render_svg(old, w * 4, h * 4), exam.render_svg(new, w * 4, h * 4)
        d = np.abs(ia.astype(int) - ib.astype(int)).max(-1)
        print("  differs: %-22s points %d -> %d; pixels that differ at 4x zoom: %d" % (key, exam.count_anchors(old), exam.count_anchors(new), int((d > 40).sum())))
n = max(1, (same + diff) // 3)
print(f"{same} identical to the scored results, {diff} differ; mean time per picture: A {tot['A'] / n:.2f} s, B {tot['B'] / n:.2f} s, C {tot['C'] / n:.2f} s, all {sum(tot.values()) / max(1, same + diff):.2f} s")
