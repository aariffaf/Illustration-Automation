"""server.py : paste-and-test page for the NEW method (Saturday's test architecture = test_objects.py / build_new.build).
Paste or drop images; each is queued and run in order:
  Today (app trace16) -> object parts (MobileSAM, optional) -> New Smooth -> New Balanced -> New Detailed.
Results appear on the page as each step finishes. Files: dev/grad/paste_test/jobs/<id>/.
Run with the app venv:  .venv\\Scripts\\python.exe dev\\grad\\paste_test\\server.py   -> http://127.0.0.1:47620"""
import sys, os, json, time, base64, io, re, threading, queue, subprocess, traceback, webbrowser
ROOT = r"C:\Aariff\Vector_Tracer"
HERE = os.path.dirname(os.path.abspath(__file__))
GRAD = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, GRAD)
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PORT = 47620
JOBS = os.path.join(HERE, "jobs")
SAM_PY = os.path.join(ROOT, "dev", "sam", ".venv", "Scripts", "python.exe")
LOG = os.path.join(HERE, "server.log")
os.makedirs(JOBS, exist_ok=True)
sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)   # pythonw has no console

STEPS = ["trace16", "parts", "N_smooth", "N_balanced", "N_detailed"]
SOFTS = ("off", "light", "strong")
REGRESS = os.path.join(GRAD, "regress")
Q = queue.Queue()
LOCK = threading.Lock()


def jpath(jid, *a):
    return os.path.join(JOBS, jid, *a)


def load_state(jid):
    with open(jpath(jid, "state.json"), encoding="utf-8") as f:
        return json.load(f)


def save_state(jid, st):
    with LOCK:
        tmp = jpath(jid, "state.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, jpath(jid, "state.json"))


def svg_info(svg):
    return {"objects": svg.count("<path"),                     # same count as Saturday's review page
            "kb": round(len(svg.encode("utf-8")) / 1024)}


def work(jid):
    st = load_state(jid)
    st["status"] = "running"; st["started"] = time.time(); save_state(jid, st)
    from vtrace import engine
    import build_new
    rgb = np.asarray(Image.open(jpath(jid, "original.png")).convert("RGB"))
    s16 = None; parts = None

    def step(name, fn):
        st["current"] = name; st["step_started"] = time.time(); save_state(jid, st)
        t = time.perf_counter()
        try:
            extra = fn() or {}
            st["done"][name] = {"time": round(time.perf_counter() - t, 1), **extra}
        except Exception as e:
            traceback.print_exc()
            st["done"][name] = {"error": f"{type(e).__name__}: {e}"[:300], "time": round(time.perf_counter() - t, 1)}
        save_state(jid, st)

    def do16():
        nonlocal s16
        s16 = engine.trace(rgb, engine.Options.from_preset("trace16")).svg
        open(jpath(jid, "trace16.svg"), "w", encoding="utf-8").write(s16)
        return svg_info(s16)
    step("trace16", do16)

    if st["opts"].get("parts") and os.path.exists(SAM_PY):
        def doparts():
            nonlocal parts
            out = jpath(jid, "parts.npy")
            r = subprocess.run([SAM_PY, os.path.join(HERE, "parts_one.py"), jpath(jid, "original.png"), out],
                               capture_output=True, text=True, creationflags=0x08000000)   # no console window
            if r.returncode != 0:
                raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout) else "failed")
            parts = np.load(out).astype(np.int64)
            return {"parts": int(parts.max())}
        step("parts", doparts)
    else:
        st["done"]["parts"] = {"skipped": True}; save_state(jid, st)

    for level in ("smooth", "balanced", "detailed"):
        def dolevel(level=level):
            if s16 is None:
                raise RuntimeError("Today's trace failed, the new method needs it")
            painted = build_new.paint(rgb, s16, level, parts)      # slow part once, then each softness (2-3 s each)
            softs = {}
            for soft in SOFTS:
                svg, info = build_new.build(rgb, s16, level, parts, soft_level=soft, painted=painted,
                                            repair=st["opts"].get("repair", False))
                open(jpath(jid, f"N_{level}_{soft}.svg"), "w", encoding="utf-8").write(svg)
                softs[soft] = {**svg_info(svg), "pen": info.get("pen_lines", 0), "streaks": info.get("streaks", 0)}
            return {"softs": softs}
        step(f"N_{level}", dolevel)

    st["status"] = "done"; st["current"] = None; st["finished"] = time.time(); save_state(jid, st)


def worker():
    while True:
        jid = Q.get()
        try:
            work(jid)
        except Exception:
            traceback.print_exc()
            try:
                st = load_state(jid); st["status"] = "failed"; st["current"] = None; save_state(jid, st)
            except Exception:
                pass


def new_job(payload):
    raw = base64.b64decode(payload["image"].split(",", 1)[-1])
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    rgb = np.asarray(im.convert("RGB"))
    src_rgb = rgb
    h, w = rgb.shape[:2]
    target = int(payload.get("size", 1400))   # largest working size; bigger pictures are reduced to it
    note = ""
    if payload.get("enlarge") and max(h, w) < 700:   # small picture: AI-enlarged + sharpened first (the small jeep)
        from vtrace import enhance
        rgb = enhance.enhance(rgb, target); note = f"small ({w}×{h}), AI-enlarged first"
    elif max(h, w) > target:
        s = target / max(h, w)
        rgb = np.asarray(Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.LANCZOS)); note = f"reduced from {w}×{h}"
    name = re.sub(r"[^\w\- ]+", "", payload.get("name") or "pasted").strip()[:40] or "pasted"
    jid = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    os.makedirs(jpath(jid))
    Image.fromarray(rgb).save(jpath(jid, "original.png"))
    Image.fromarray(src_rgb).save(jpath(jid, "source.png"))     # the picture as pasted, full size
    H, W = rgb.shape[:2]
    st = {"id": jid, "name": name, "w": W, "h": H, "src": [w, h], "note": note,
          "opts": {"parts": bool(payload.get("parts", True)), "size": target, "enlarge": bool(payload.get("enlarge")),
                   "repair": bool(payload.get("repair", True))},
          "status": "queued", "current": None, "done": {}, "created": time.time()}
    save_state(jid, st)
    Q.put(jid)
    return st


def all_jobs():
    out = []
    for d in sorted(os.listdir(JOBS)):
        try:
            out.append(load_state(d))
        except Exception:
            pass
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if p == "/ping":
            return self._send(200, b"paste-test", "text/plain")
        if p == "/jobs":
            return self._send(200, json.dumps({"jobs": all_jobs(), "now": time.time()}).encode(), "application/json")
        LVL = r"(trace16|N_(?:smooth|balanced|detailed)(?:_(?:off|light|strong))?)"
        m = re.fullmatch(r"/files/([\w\-]+)/" + LVL + r"_ai\.svg", p)
        if m and os.path.exists(jpath(m[1], m[2] + ".svg")):     # Illustrator version, made on request
            from ai_export import for_illustrator
            svg = for_illustrator(open(jpath(m[1], m[2] + ".svg"), encoding="utf-8").read())
            return self._send(200, svg.encode("utf-8"), "image/svg+xml")
        if p in ("/regress", "/regress/", "/regress/compare"):   # simple latest-result page; /compare = two-run check
            page = "compare.html" if p.endswith("compare") else "index.html"
            return self._send(200, open(os.path.join(REGRESS, page), "rb").read(), "text/html; charset=utf-8")
        if p == "/regress/runs":                    # every test-set run with its scores
            runs = {}
            rd = os.path.join(REGRESS, "runs")
            for t in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
                sj, rj = os.path.join(rd, t, "scores.json"), os.path.join(rd, t, "run.json")
                if os.path.exists(sj):
                    runs[t] = {"run": json.load(open(rj)) if os.path.exists(rj) else {}, "scores": json.load(open(sj)),
                               "mtime": os.path.getmtime(rj if os.path.exists(rj) else sj)}
            return self._send(200, json.dumps(runs).encode(), "application/json")
        m = re.fullmatch(r"/regress/runs/([\w\-]+)/([\w\-]+)/([\w\-]+\.(?:svg|png))", p)
        if m and os.path.exists(os.path.join(REGRESS, "runs", *m.groups())):
            ct = "image/png" if m[3].endswith(".png") else "image/svg+xml"
            return self._send(200, open(os.path.join(REGRESS, "runs", *m.groups()), "rb").read(), ct)
        m = re.fullmatch(r"/files/([\w\-]+)/(original\.png|" + LVL + r"\.svg)", p)
        if m and os.path.exists(jpath(m[1], m[2])):
            ct = "image/png" if m[2].endswith(".png") else "image/svg+xml"
            return self._send(200, open(jpath(m[1], m[2]), "rb").read(), ct)
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/job":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > 80_000_000:
            return self._send(413, b'{"error":"Image too big"}', "application/json")
        try:
            st = new_job(json.loads(self.rfile.read(n)))
            self._send(200, json.dumps(st).encode(), "application/json")
        except Exception as e:
            traceback.print_exc()
            msg = "This file is not an image (use PNG, JPG or WEBP)." if type(e).__name__ == "UnidentifiedImageError" else f"{type(e).__name__}: {e}"
            self._send(400, json.dumps({"error": msg}).encode(), "application/json")


if __name__ == "__main__":
    for st in all_jobs():                       # finish anything left unfinished last time
        if st.get("status") in ("queued", "running"):
            st["status"] = "queued"; st["done"] = {}; st["current"] = None; save_state(st["id"], st); Q.put(st["id"])
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"paste test running at http://127.0.0.1:{PORT}", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    srv.serve_forever()
