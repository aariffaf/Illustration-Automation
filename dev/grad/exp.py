"""exp.py : controlled sweeps of the prototype, one knob group at a time, proto (A) as baseline.
Same crops, same size, same seeds (k-means seed=1 inside engine.pick_palette; VTracer is deterministic).
usage: exp.py [group letters, e.g. ABCDE] [crops=bird,rose_flower,leaf_green]
writes out/<crop>/X_<name>.svg, times.json and out/exp_results.json"""
import json, os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import regrad
from detail import masks, scores, svg_stats
from measure import render, CROPS, OUT

EXPS = {
    "A": {"A_base": {}},
    # B: smoothing  (texture-calming bilateral passes; border majority-vote passes; VTracer curve length)
    "B": {"B_calm1": {"calm": 1}, "B_calm0": {"calm": 0}, "B_bord1": {"border_passes": 1}, "B_bord0": {"border_passes": 0},
          "B_lt3.5": {"lt": 3.5}},
    # C: complexity limits (crumb size that must join a neighbour; colour step that lets a crumb stay)
    "C": {"C_amin60": {"amin": 60}, "C_amin12": {"amin": 12}, "C_speck22": {"speck": 22.0}, "C_speck12": {"speck": 12.0}},
    # D: edge preservation = the merge tolerance (extra RMS error allowed when two regions share one slope)
    "D": {"D_T2": {"T": 2.0}, "D_T1.5": {"T": 1.5}, "D_T4": {"T": 4.0}},
    # E: fine-detail capacity of the first split (palette size, palette merge distance, crumb pre-clean)
    "E": {"E_K64": {"K": 64}, "E_K96": {"K": 96}, "E_mde1": {"mde": 1.0}, "E_pre3": {"pre": 3}, "E_pre0": {"pre": 0}},
}


def main():
    groups = [a for a in sys.argv[1:] if "=" not in a]
    groups = groups[0] if groups else "ABCDE"
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    crops = kv.get("crops", "bird,rose_flower,leaf_green").split(",")
    extra = json.loads(kv["extra"]) if "extra" in kv else {}
    rp = os.path.join(OUT, "exp_results.json")
    res = json.load(open(rp)) if os.path.exists(rp) else {}
    todo = {}
    for g in groups:
        if g in EXPS:
            todo.update(EXPS[g])
    todo.update(extra)
    for crop in crops:
        orig = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB"))
        h, w = orig.shape[:2]
        M = masks(orig)
        od = os.path.join(OUT, crop)
        tp = os.path.join(od, "times.json")
        times = json.load(open(tp))
        for name, P in todo.items():
            t = time.perf_counter()
            svg, info = regrad.run(orig, P)
            el = round(time.perf_counter() - t, 2)
            open(os.path.join(od, name + ".svg"), "w", encoding="utf-8").write(svg)
            times[name] = el
            s = {**svg_stats(svg), "time": el, **scores(orig, render(svg, w, h), M), "regions": info["regions"], "P": P}
            res.setdefault(crop, {})[name] = s
            print(f"{crop:12s} {name:12s} paths {s['paths']:5d} grads {s['grads']:4d} KB {s['KB']:6.0f} t {el:5.2f} | geo {s['geo_rec%']:5.1f} "
                  f"struct {s['struct%']:5.1f} dEc {s['dE_calm']:5.2f} false {s['false%']:5.2f} tex {s['tex%']:4.0f}", flush=True)
        json.dump(times, open(tp, "w"), indent=1)
        json.dump(res, open(rp, "w"), indent=1)


if __name__ == "__main__":
    main()
