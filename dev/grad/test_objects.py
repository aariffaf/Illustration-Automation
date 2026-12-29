"""test_objects.py : run the NEW pipeline (build_new.build: merge2 + parts + sharp letters + soft shading + pen lines +
brush streaks) on the single-object test set samples/objects (user 2026-12-26: designers trace separate objects).
Per object: today's app result (trace16 preset) + New Smooth / Balanced / Detailed, with times and scores.
Writes dev/grad/out_obj/<name>/{original.png, trace16.svg, N_<level>.svg}, out_obj/results.json.
usage: test_objects.py [worker_index n_workers] [src=DIR out=NAME work=1400]
  work: long side the picture is brought to first (smaller pictures are AI-enlarged, larger ones reduced)."""
import sys, os, glob, json, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from vtrace import engine
import build_new
from detail import masks, scores, svg_stats
from measure import render

SRC = r"C:\Aariff\Vector_Tracer\samples\objects"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_obj")
PARTS = os.path.join(HERE, "..", "sam", "out")
KEYS = ("paths", "KB", "geo_rec%", "struct%", "dE_calm", "false%")

if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    pos = [a for a in sys.argv[1:] if "=" not in a]
    wi, nw = (int(pos[0]), int(pos[1])) if len(pos) > 1 else (0, 1)
    SRC = kv.get("src", SRC); OUT = os.path.join(HERE, kv.get("out", "out_obj")); WORK = int(kv.get("work", 0))
    files = sorted(f for f in glob.glob(os.path.join(SRC, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))[wi::nw]
    os.makedirs(OUT, exist_ok=True)
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        od = os.path.join(OUT, name); os.makedirs(od, exist_ok=True)
        rgb = np.asarray(Image.open(f).convert("RGB")); h, w = rgb.shape[:2]
        res0 = {"source_size": [w, h]}
        if WORK and max(h, w) < WORK:          # small photo: AI-enlarged + sharpened first (as the app's photo modes do)
            from vtrace import enhance
            t = time.perf_counter(); rgb = enhance.enhance(rgb, WORK); res0["enlarge_s"] = round(time.perf_counter() - t, 2)
        elif WORK and max(h, w) > WORK:
            s_ = WORK / max(h, w); rgb = np.asarray(Image.fromarray(rgb).resize((round(w * s_), round(h * s_)), Image.LANCZOS))
        h, w = rgb.shape[:2]
        Image.fromarray(rgb).save(os.path.join(od, "original.png"))
        M = masks(rgb)
        res = {"w": w, "h": h, **res0}
        t = time.perf_counter()
        s16 = engine.trace(rgb, engine.Options.from_preset("trace16")).svg
        el = round(time.perf_counter() - t, 2)
        open(os.path.join(od, "trace16.svg"), "w", encoding="utf-8").write(s16)
        res["trace16"] = {**{k: v for k, v in {**svg_stats(s16), **scores(rgb, render(s16, w, h), M)}.items() if k in KEYS}, "time": el}
        t = time.perf_counter()
        sc = engine.trace(rgb, engine.Options.from_preset("cartoon")).svg
        el = round(time.perf_counter() - t, 2)
        open(os.path.join(od, "cartoon.svg"), "w", encoding="utf-8").write(sc)
        res["cartoon"] = {**{k: v for k, v in {**svg_stats(sc), **scores(rgb, render(sc, w, h), M)}.items() if k in KEYS}, "time": el}
        pp = os.path.join(PARTS, f"obj_{name}_parts.npy")
        parts = np.load(pp).astype(np.int64) if os.path.exists(pp) else None
        for level in ("smooth", "balanced", "detailed"):
            t = time.perf_counter()
            try:
                svg, info = build_new.build(rgb, s16, level, parts)
            except Exception as e:          # report, keep going with the other objects
                res[f"N_{level}"] = {"error": repr(e)[:300]}
                print(name, level, "ERROR", repr(e)[:300], flush=True)
                continue
            el = round(time.perf_counter() - t, 2)
            open(os.path.join(od, f"N_{level}.svg"), "w", encoding="utf-8").write(svg)
            s = {**svg_stats(svg), **scores(rgb, render(svg, w, h), M)}
            res[f"N_{level}"] = {**{k: s[k] for k in KEYS}, "time": el, "pen_lines": info.get("pen_lines", 0),
                                 "streaks": info.get("streaks", 0), "parts": parts is not None}
            print(name, level, f"{el}s", {k: s[k] for k in KEYS}, flush=True)
        json.dump(res, open(os.path.join(od, "result.json"), "w"), indent=1)
