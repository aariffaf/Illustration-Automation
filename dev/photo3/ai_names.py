"""ai_names.py : readable NAMES inside Illustrator's tracing plug-in (plain text only: step names, setting names,
messages). No decompiling, nothing is copied out of the program except these names for our notes."""
import re, sys, collections
sys.stdout.reconfigure(encoding="utf-8")
p = r"C:\Program Files\Adobe\Adobe Illustrator 2026\Plug-ins\Extensions\Vectorize.aip"
b = open(p, "rb").read()
strs = set(m.group().decode("ascii") for m in re.finditer(rb"[\x20-\x7e]{6,200}", b))
strs |= set(m.group().decode("utf-16le") for m in re.finditer(rb"(?:[\x20-\x7e]\x00){6,200}", b))
keys = ("blur", "cluster", "kmean", "k-mean", "quant", "palette", "superpixel", "slic", "boundar", "refine", "smooth",
        "bezier", "spline", "corner", "noise", "potrace", "contour", "marching", "subpixel", "sub-pixel", "antialias",
        "upsampl", "upscal", "bilateral", "median", "segment", "region", "merge", "abut", "overlap", "centerline",
        "skeleton", "thinning", "curvefit", "curve fit", "fitting", "stage", "pipeline", "gradient", "edge", "snap",
        "simplif", "denois", "meanshift", "mean shift", "watershed", "graph", "onnx", "model", "tracing", "trace")
hit = collections.defaultdict(list)
for s in sorted(strs):
    low = s.lower()
    if low.count(" ") > 14 or any(c in s for c in "@$%^{}|\\`") and len(s) < 12:
        continue
    for k in keys:
        if k in low:
            hit[k].append(s)
            break
print("strings:", len(strs))
for k in keys:
    v = hit.get(k, [])
    if v:
        v = [s for s in v if not s.startswith(("?", ".?", "AV", "_Z"))][:60]
        print(f"\n== {k} ({len(hit[k])}) ==")
        for s in v:
            print("  ", s[:150])
