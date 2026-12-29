"""baseline.py : the app's CURRENT methods (+ VectorCraft with its built-in linear gradients switched on)
on the botanical crops. Nothing in the app is changed; results go to dev/grad/out/<crop>/<method>.svg
usage: baseline.py [crop-name-filter]"""
import json, os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
import numpy as np
from PIL import Image
from vtrace import engine, vc

CROPS = r"C:\Aariff\Vector_Tracer\samples\botanical\crops"
OUT = r"C:\Aariff\Vector_Tracer\dev\grad\out"
flt = sys.argv[1] if len(sys.argv) > 1 else ""


def vc_grad(rgb, colors, noise):
    """VectorCraft tracer with gradients: true (same exe as the app, one extra setting)."""
    import json as _j, subprocess, tempfile, cv2
    d = tempfile.mkdtemp(prefix="vcg_")
    src, out = os.path.join(d, "in.png"), os.path.join(d, "out.svg")
    cv2.imwrite(src, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    over = {"noise": noise, "gradients": True}
    preset = "High Fidelity Photo"
    if colors:
        preset = "16 Colors"; over["colors"] = colors
    r = subprocess.run([vc.EXE, src, out, "--preset", preset, "--set", _j.dumps(over)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    svg = open(out, encoding="utf-8").read()
    os.remove(src); os.remove(out); os.rmdir(d)
    return svg, _j.loads(r.stdout)


for name in sorted(os.listdir(CROPS)):
    if not name.endswith(".png") or flt not in name:
        continue
    rgb = np.asarray(Image.open(os.path.join(CROPS, name)).convert("RGB"))
    od = os.path.join(OUT, name[:-4]); os.makedirs(od, exist_ok=True)
    times = json.load(open(os.path.join(od, "times.json"))) if os.path.exists(os.path.join(od, "times.json")) else {}
    for tag, preset in [("clean", "clean"), ("trace16", "trace16"), ("trace_hi", "trace_hi"),
                        ("illustration", "illustration"), ("c16", "c16")]:
        t = time.perf_counter()
        res = engine.trace(rgb, engine.Options.from_preset(preset))
        times[tag] = round(time.perf_counter() - t, 2)
        open(os.path.join(od, tag + ".svg"), "w", encoding="utf-8").write(res.svg)
        print(f"{name:18s} {tag:12s} {times[tag]:6.2f} s")
    for tag, colors, noise in [("vc16_grad", 16, 15), ("vchi_grad", 0, 5)]:
        t = time.perf_counter()
        svg, info = vc_grad(rgb, colors, noise)
        times[tag] = round(time.perf_counter() - t, 2)
        open(os.path.join(od, tag + ".svg"), "w", encoding="utf-8").write(svg)
        print(f"{name:18s} {tag:12s} {times[tag]:6.2f} s  gradients found: {info.get('gradients')}")
    json.dump(times, open(os.path.join(od, "times.json"), "w"), indent=1)
