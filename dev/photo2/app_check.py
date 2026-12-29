"""app_check.py : the running app, end to end, through /trace (what the page does)."""
import base64, json, os, sys, time, urllib.request
D = r"C:\Aariff\Vector_Tracer\samples"
URL = "http://127.0.0.1:47615"
sys.stdout.reconfigure(encoding="utf-8")


def post(name, **kw):
    f = os.path.join(D, name)
    mime = "image/png" if f.endswith(".png") else "image/jpeg"
    body = {"image": f"data:{mime};base64," + base64.b64encode(open(f, "rb").read()).decode(), "preset": "auto",
            "colors": 0, "noise": 0, "corners": 60, "transparent": False, "smooth": "auto", "lines": 50, "weight": 30,
            "shadows": 50, "hatch": False, "strokes": False, "sketch": False}
    body.update(kw)
    t = time.perf_counter()
    rq = urllib.request.Request(URL + "/trace", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(rq, timeout=300).read())
    return out, time.perf_counter() - t


print(json.loads(urllib.request.urlopen(URL + "/presets").read()).keys(),
      {k: v for k, v in json.loads(urllib.request.urlopen(URL + "/presets").read()).items() if k != "presets"})
rows = [("photos/jeep_small.jpg", {}), ("photos/jeep_small.jpg", {"lines": 60}), ("photos/jeep_mid.png", {}),
        ("photos/hilux.png", {}), ("photos/hilux.png", {"preset": "cartoon"}), ("photos/hilux.png", {"preset": "cartoon", "colors": 10}),
        ("photos/hilux_small.jpg", {}), ("photos/hilux.png", {"strokes": True}), ("photos/hilux.png", {"transparent": True}),
        ("photos/hilux.png", {"preset": "cartoon", "transparent": True}), ("photos/hilux.png", {"preset": "cartoon", "strokes": True}),
        ("photos/hilux.png", {"hatch": True}), ("photos/hilux.png", {"sketch": True}),
        ("photos/women_coffee.png", {"preset": "ink"}), ("photos/thumb_defender.jpg", {}),
        ("human_reference.png", {}), ("gold_logo.png", {}), ("gemini_illustration.png", {})]
for name, kw in rows:
    try:
        o, wall = post(name, **kw)
        s = o["stats"]
        print(f"{name:26s} {str(kw):44s} -> {o['picked_label'][:26]:26s} {wall:5.1f} s  paths {s['paths']:5d} points {s['points']:6d} "
              f"{s['kb']:7.1f} KB  work {s.get('work')} sharpened {s.get('sharpened')} strokes {s.get('strokes')} "
              f"rect {'<rect' in o['svg']} colours {len(o['palette'])}")
    except Exception as e:
        print(f"{name:26s} {str(kw):44s} FAILED {type(e).__name__}: {getattr(e, 'read', lambda: b'')()[:300] or e}")
