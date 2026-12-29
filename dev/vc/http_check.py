import sys; sys.stdout.reconfigure(encoding="utf-8")
import base64, json, time, urllib.request
U = "http://127.0.0.1:47615"
d = json.load(urllib.request.urlopen(U + "/presets", timeout=10))
print("menu:", [p["label"] for p in d["presets"]])
img = "data:image/png;base64," + base64.b64encode(open(r"C:\Aariff\Vector_Tracer\samples\photos\hilux.png", "rb").read()).decode()
for preset, extra in (("trace16", {}), ("trace16", {}), ("trace_hi", {}), ("trace16", {"colors": 6, "transparent": True}), ("trace16", {"smooth": "on"}), ("auto", {})):
    body = {"image": img, "preset": preset, "colors": 0, "noise": 0, "corners": 60, "transparent": False, "smooth": "auto",
            "lines": 50, "weight": 30, "shadows": 50, "hatch": False, "strokes": False, "sketch": False, **extra}
    t = time.perf_counter()
    req = urllib.request.Request(U + "/trace", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=120))
    st = out["stats"]
    print(f"{preset:9s} {str(extra):40s} {time.perf_counter() - t:5.2f} s  picked {out['picked']}  paths {st['paths']}  points {st['points']}  colours {st['colors']}  {st['kb']} KB")
html = urllib.request.urlopen(U + "/", timeout=10).read().decode()
print("page has the new hints:", "trace16:" in html and "trace_hi:" in html)
