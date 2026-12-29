"""regress.py : the FIXED test set for the new method + a before/after check (user 2026-12-28: a fix for one picture
must not quietly make the others worse).

  run TAG [size=1400] [levels=smooth,balanced,detailed] [softs=off,light,strong] [workers=3] [only=a,b]
      every test picture -> runs/TAG/<pic>/<level>_<soft>.svg + runs/TAG/scores.json
  compare A B
      per picture, level and softness: B against A; prints what got worse and writes runs/B/compare_A.json
The review page (paste test server, http://127.0.0.1:47620/regress/) shows any two runs side by side.

Size rule = the paste page's default: long side over `size` is reduced, smaller pictures stay as they are.
Object parts (MobileSAM) are cached per picture and size in parts/."""
import sys, os, json, time, subprocess, pickle, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
GRAD = os.path.dirname(HERE)
ROOT = r"C:\Aariff\Vector_Tracer"
sys.path.insert(0, ROOT); sys.path.insert(0, GRAD)

SAMPLES = os.path.join(ROOT, "samples")
TEST_SET = [   # the user's own photos first, then single objects from Saturday's set (one of each kind)
    ("coffee_pour", r"my_samples\coffee_pour.png"),
    ("jeep", r"my_samples\jeep.jpg"),
    ("burj_khalifa", r"my_samples\burj_khalifa.webp"),
    ("dates_tree", r"my_samples\dates_tree.jpg"),
    ("oman_building", r"my_samples\oman_building.jpg"),
    ("hilux", r"photos\hilux.png"),              # big photos (over 1000 px): these show what the working size changes
    ("defender", r"photos\defender.png"),
    ("saj_cup", r"photos\saj_cup.png"),
    ("car_jeep", r"objects\car_jeep.png"),
    ("rose_red_bloom", r"objects\rose_red_bloom.png"),
    ("coffee_cup", r"objects\coffee_cup.png"),
    ("leaf_spotted", r"objects\leaf_spotted.png"),
    ("bird_warbler", r"objects\bird_warbler.png"),
    ("logo_gold", r"objects\logo_gold.png"),
    ("handbag_white", r"objects\handbag_white.png"),
    ("woman_beige_abaya", r"objects\woman_beige_abaya.png"),
    ("ink_fort", r"objects\ink_fort.png"),
]
RUNS = os.path.join(HERE, "runs")
PARTS = os.path.join(HERE, "parts")
SAM_PY = os.path.join(ROOT, "dev", "sam", ".venv", "Scripts", "python.exe")
PARTS_ONE = os.path.join(GRAD, "paste_test", "parts_one.py")
OLD_PARTS = os.path.join(ROOT, "dev", "sam", "out")
KEYS = ("geo_rec%", "struct%", "dE_calm", "false%", "tex%")
# what counts as WORSE (B against A, same picture / level / softness)
WORSE = {"geo_rec%": -2.0, "struct%": -2.0, "dE_calm": +0.5, "false%": +0.10}


def load_rgb(rel, size):
    import numpy as np
    from PIL import Image
    im = Image.open(os.path.join(SAMPLES, rel))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB")
    if max(im.size) > size:
        s = size / max(im.size)
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
    return np.asarray(im)


def get_parts(name, rgb, size):
    import numpy as np
    from PIL import Image
    h, w = rgb.shape[:2]
    os.makedirs(PARTS, exist_ok=True)
    p = os.path.join(PARTS, f"{name}_{w}x{h}.npy")
    if not os.path.exists(p):
        old = os.path.join(OLD_PARTS, f"obj_{name}_parts.npy")            # Saturday's, when the size matches
        if os.path.exists(old) and np.load(old).shape == (h, w):
            np.save(p, np.load(old))
        else:
            os.makedirs(PARTS, exist_ok=True)
            tmp = p + ".png"; Image.fromarray(rgb).save(tmp)
            t = time.perf_counter()
            subprocess.run([SAM_PY, PARTS_ONE, tmp, p], check=True, capture_output=True, creationflags=0x08000000)
            os.remove(tmp)
            print(f"  parts {name} {w}x{h}: {time.perf_counter() - t:.0f} s", flush=True)
    return np.load(p).astype(np.int64)


PAINT_CACHE = os.path.join(HERE, "paint_cache")


def paint_key():
    """the slow paint step only changes when these files change"""
    h = hashlib.sha1()
    for f in ("regrad.py", "sharp.py", "layers.py", "build_new.py"):
        h.update(open(os.path.join(GRAD, f), "rb").read())
    return h.hexdigest()[:10]


def cached_paint(name, rgb, s16, level, parts):
    import build_new
    h, w = rgb.shape[:2]
    os.makedirs(PAINT_CACHE, exist_ok=True)
    f = os.path.join(PAINT_CACHE, f"{name}_{w}x{h}_{level}_{paint_key()}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb")), True
    painted = build_new.paint(rgb, s16, level, parts)
    pickle.dump(painted, open(f, "wb"))
    return painted, False


def run_one(tag, name, rel, size, levels, softs, repair=False):
    import numpy as np
    from PIL import Image
    from vtrace import engine
    import build_new
    from detail import masks, scores
    from measure import render
    od = os.path.join(RUNS, tag, name); os.makedirs(od, exist_ok=True)
    rgb = load_rgb(rel, size); h, w = rgb.shape[:2]
    Image.fromarray(rgb).save(os.path.join(od, "original.png"))
    parts = get_parts(name, rgb, size)
    M = masks(rgb)
    res = {"w": w, "h": h}
    t = time.perf_counter()
    s16 = engine.trace(rgb, engine.Options.from_preset("trace16")).svg
    open(os.path.join(od, "today.svg"), "w", encoding="utf-8").write(s16)
    res["today"] = {**scores(rgb, render(s16, w, h), M), "time": round(time.perf_counter() - t, 1), "kb": round(len(s16) / 1024)}
    for level in levels:
        t = time.perf_counter()
        painted, hit = cached_paint(name, rgb, s16, level, parts)
        t_paint = time.perf_counter() - t
        for soft in softs:
            t = time.perf_counter()
            svg, info = build_new.build(rgb, s16, level, parts, soft_level=soft, painted=painted, repair=repair)
            el = t_paint + time.perf_counter() - t
            open(os.path.join(od, f"{level}_{soft}.svg"), "w", encoding="utf-8").write(svg)
            res[f"{level}_{soft}"] = {**scores(rgb, render(svg, w, h), M), "time": round(el, 1), "kb": round(len(svg.encode()) / 1024),
                                      "finish": round(time.perf_counter() - t, 1), "paint_cached": hit}
        print(f"  {name} {level}: paint {t_paint:.1f} s", flush=True)
    json.dump(res, open(os.path.join(od, "scores.json"), "w"), indent=1)
    return res


def collect(tag):
    out = {}
    for name, _ in TEST_SET:
        f = os.path.join(RUNS, tag, name, "scores.json")
        if os.path.exists(f):
            out[name] = json.load(open(f))
    json.dump(out, open(os.path.join(RUNS, tag, "scores.json"), "w"), indent=1)
    return out


def compare(a, b):
    A, B = collect(a), collect(b)
    rows, worse = {}, []
    for name in B:
        if name not in A:
            continue
        for key, sb in B[name].items():
            if not isinstance(sb, dict) or key not in A[name]:
                continue
            sa = A[name][key]
            d = {k: round(sb[k] - sa[k], 2) for k in KEYS}
            bad = [k for k, lim in WORSE.items() if (d[k] < lim if lim < 0 else d[k] > lim)]
            rows.setdefault(name, {})[key] = {"delta": d, "worse": bad, "time": [sa["time"], sb["time"]], "kb": [sa["kb"], sb["kb"]]}
            if bad:
                worse.append((name, key, bad, d))
    json.dump({"a": a, "b": b, "rows": rows, "worse": [list(x[:3]) for x in worse]},
              open(os.path.join(RUNS, b, f"compare_{a}.json"), "w"), indent=1)
    print(f"{b} against {a}: {len(worse)} picture/level results got worse")
    for name, key, bad, d in worse:
        print(f"  WORSE {name:18s} {key:18s} " + ", ".join(f"{k} {d[k]:+}" for k in bad))
    return worse


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "compare":
        compare(sys.argv[2], sys.argv[3]); sys.exit()
    tag = sys.argv[2]
    kv = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    size = int(kv.get("size", 1400))
    levels = kv.get("levels", "smooth,balanced,detailed").split(",")
    softs = kv.get("softs", "off,light,strong").split(",")
    only = kv.get("only", "").split(",") if kv.get("only") else None
    rep = kv.get("repair", "0") == "1"
    todo = [(n, r) for n, r in TEST_SET if not only or n in only]
    if cmd == "worker":                       # one share of the pictures (started by 'run')
        wi, nw = int(kv["wi"]), int(kv["nw"])
        for n, r in todo[wi::nw]:
            t = time.perf_counter()
            try:
                run_one(tag, n, r, size, levels, softs, rep)
                print(f"{n} done {time.perf_counter() - t:.0f} s", flush=True)
            except Exception as e:
                print(f"{n} ERROR {e!r}"[:300], flush=True)
        sys.exit()
    if cmd == "run":
        os.makedirs(os.path.join(RUNS, tag), exist_ok=True)
        json.dump({"size": size, "levels": levels, "softs": softs, "repair": rep, "started": time.strftime("%Y-%m-%d %H:%M")},
                  open(os.path.join(RUNS, tag, "run.json"), "w"), indent=1)
        nw = int(kv.get("workers", 3))
        # parts first, one at a time (MobileSAM is heavy), then the pictures in parallel
        for n, r in todo:
            get_parts(n, load_rgb(r, size), size)
        t = time.perf_counter()
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", tag] + sys.argv[3:] + [f"wi={i}", f"nw={nw}"])
              for i in range(nw)]
        for p in ps:
            p.wait()
        collect(tag)
        print(f"run {tag} finished in {time.perf_counter() - t:.0f} s", flush=True)
