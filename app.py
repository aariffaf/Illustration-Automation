"""Vector Tracer - local app (runs only on this PC, no internet, no paid services).

Start:  double-click the "Vector Tracer" desktop icon  (opens http://127.0.0.1:47615 in the browser)
"""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if sys.stdout is None or sys.stderr is None:      # started without a console (pythonw): log to file
    _log = open(os.path.join(HERE, "app.log"), "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log
from vtrace import engine, neural  # noqa: E402

PORT = int(os.environ.get("VT_PORT", "47615"))
UI = os.path.join(HERE, "ui", "index.html")
MAX_UPLOAD = 60 * 1024 * 1024


def _pct(payload: dict, key: str, default: float) -> float:
    v = payload.get(key)
    return default if v is None else min(1.0, max(0.0, float(v) / 100))


def run_trace(payload: dict) -> dict:
    raw = base64.b64decode(payload["image"].split(",", 1)[-1])
    preset = payload.get("preset", "auto")
    if preset not in engine.PRESETS:
        preset = "auto"
    picked = preset
    if preset == "auto":
        rgb0, alpha0 = engine.load_with_alpha(raw)
        picked = engine.auto_pick(rgb0, alpha0 is not None)
    over: dict = {}
    if payload.get("colors"):
        over["max_colors"] = int(payload["colors"])
    if payload.get("noise"):
        over["min_speck_px"] = int(payload["noise"])
    if payload.get("corners"):
        over["corner_threshold"] = int(payload["corners"])
    over["remove_background"] = bool(payload.get("transparent"))
    over["upscale"] = {"auto": 0, "off": 1, "on": 3}.get(payload.get("smooth", "auto"), 0)
    over["lines"] = _pct(payload, "lines", 0.5)
    over["shadows"] = _pct(payload, "shadows", 0.5)
    over["weight"] = _pct(payload, "weight", 0.3)
    over["hatch"] = bool(payload.get("hatch"))
    over["strokes"] = bool(payload.get("strokes"))
    over["sketch"] = bool(payload.get("sketch"))
    r = engine.trace(raw, engine.Options.from_preset(picked, **over))
    return {"svg": r.svg, "palette": r.palette, "stats": r.stats, "timings": r.timings, "kind": r.kind,
            "picked": picked, "picked_label": engine.PRESETS[picked][0], "auto": preset == "auto"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(UI, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/presets":
            data = [{"id": k, "label": v[0], "mode": v[1].get("mode", "color" if k != "auto" else "auto"),
                     **{kk: vv for kk, vv in v[1].items() if isinstance(vv, (int, float, str, bool)) and kk != "mode"}}
                    for k, v in engine.PRESETS.items() if k not in engine.HIDDEN]
            from vtrace import enhance
            return self._send(200, json.dumps({"presets": data, "ai": neural.available(),
                                               "sharp": enhance.available("fast")}).encode(), "application/json")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/trace":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_UPLOAD:
            return self._send(413, b'{"error":"Image too big (max 60 MB)"}', "application/json")
        try:
            out = run_trace(json.loads(self.rfile.read(n)))
            self._send(200, json.dumps(out).encode(), "application/json")
        except Exception as e:  # show the reason in the app instead of crashing
            if type(e).__name__ == "UnidentifiedImageError":
                return self._send(400, b'{"error":"This file is not an image the tracer can read (use PNG, JPG or WEBP)."}',
                                  "application/json")
            traceback.print_exc()
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")


def _is_ours(port: int) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/presets", timeout=0.5) as r:
            return r.status == 200 and b"illustration" in r.read()
    except Exception:
        return False


def _warm_up():
    """Load the tracer and the AI line model once, so the first real image is fast."""
    import numpy as np
    try:
        engine.trace(np.full((64, 64, 3), 255, np.uint8), engine.Options())
        from vtrace import fastfit                     # Clean method: machine-code maths (13 s the very first time,
        fastfit.warm_up()                              # then read from disk in under a second)
        if neural.available():
            neural.lineart(np.full((96, 96, 3), 200, np.uint8), 96)
        from vtrace import enhance, redraw              # photo redraw: the enlarger and the drawing tools
        import skimage.measure, skimage.morphology      # noqa: F401,E401
        if enhance.available("fast"):
            enhance.upscale4(np.full((32, 32, 3), 200, np.uint8), "fast")
    except Exception:
        traceback.print_exc()


def main():
    show = "--no-browser" not in sys.argv
    for port in range(PORT, PORT + 10):
        if _is_ours(port):                     # already running: just open the page
            if show:
                webbrowser.open(f"http://127.0.0.1:{port}")
            return
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue                           # port used by something else: try the next
    else:
        raise SystemExit("No free port found")
    threading.Thread(target=_warm_up, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"Vector Tracer running at {url}  (close this window to stop)")
    if show:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
