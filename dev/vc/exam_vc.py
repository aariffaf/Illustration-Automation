"""exam_vc.py [variants] [filter] : VectorCraft's tracer as an exam contestant.
Writes exam/out/vc_<variant>/<case>.svg + _times.json, the same layout exam.py uses; then run
  exam.py score vc_<variant>
Variants: logo (Flat Logo; a picture it refuses goes to Auto Color), auto (Auto Color), autosnap (Auto Color +
snap curves to lines + shapes), hifi (High Fidelity Photo), c16 (16 Colors)."""
import glob, json, os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer\dev\vc")
import run_vc
EX = r"C:\Aariff\Vector_Tracer\exam"
VARIANTS = {
    "logo": [("Flat Logo", {}, False), ("Auto Color", {}, True)],
    "auto": [("Auto Color", {}, False)],
    "autosnap": [("Auto Color", {"snapCurvesToLines": True, "shapes": True}, False)],
    "hifi": [("High Fidelity Photo", {}, False)],
    "c16": [("16 Colors", {}, False)],
}
names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
flt = sys.argv[2] if len(sys.argv) > 2 else ""
for name in names:
    out = os.path.join(EX, "out", "vc_" + name)
    os.makedirs(out, exist_ok=True)
    times, fell, failed = {}, [], []
    for p in sorted(glob.glob(os.path.join(EX, "inputs", "*.*"))):
        key = os.path.splitext(os.path.basename(p))[0]
        if flt not in key:
            continue
        t = time.perf_counter()
        done = False
        for i, (preset, over, enh) in enumerate(VARIANTS[name]):
            try:
                run_vc.trace(p, os.path.join(out, key + ".svg"), preset, over, enh)
                done = True
                if i:
                    fell.append(key)
                break
            except RuntimeError as e:
                err = str(e)
        if not done:
            failed.append((key, err[:120]))
            continue
        times[key] = round(time.perf_counter() - t, 3)
    json.dump(times, open(os.path.join(out, "_times.json"), "w"))
    v = list(times.values())
    print(f"vc_{name}: {len(v)} traced, mean {sum(v) / max(1, len(v)):.2f} s, max {max(v):.2f} s; second choice used for {len(fell)}: {fell}; failed {failed}")
