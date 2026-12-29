"""run_vc.py <image> <tag> [preset="16 Colors"] [key=value ...] [enhanced=1] [up=2]
Runs VectorCraft's tracer (dev/vc/vctrace, built from storytold/vectorcraft v0.27.0) on one picture and writes
dev/photo3/out/<tag>.svg. key=value pairs override the preset (noise=15 paths=35 gradients=true ...).
up=N: the picture is enlarged N times first (bicubic) and the SVG is scaled back to the picture's own size."""
import json, os, re, subprocess, sys, tempfile, time
import cv2
EXE = r"C:\Aariff\Vector_Tracer\dev\vc\vctrace\target\release\vctrace.exe"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"


def trace(image, out_svg, preset="16 Colors", over=None, enhanced=False, up=1):
    """-> dict of counts and seconds (wall = whole call, enlarging included)."""
    t0 = time.perf_counter()
    src = image
    tmp = None
    if up > 1:
        im = cv2.imread(image, cv2.IMREAD_UNCHANGED)
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        cv2.imwrite(tmp, cv2.resize(im, (im.shape[1] * up, im.shape[0] * up), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        src = tmp
    cmd = [EXE, src, out_svg, "--preset", preset]
    if enhanced:
        cmd.append("--enhanced")
    if over:
        cmd += ["--set", json.dumps(over)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if tmp:
        os.remove(tmp)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    d = json.loads(r.stdout)
    if up > 1:
        s = open(out_svg, encoding="utf-8").read()
        W, H = d["width"], d["height"]
        s = re.sub(r"<svg [^>]*>", f'<svg xmlns="http://www.w3.org/2000/svg" width="{W // up}" height="{H // up}" viewBox="0 0 {W} {H}">', s, 1)
        open(out_svg, "w", encoding="utf-8").write(s)
    d["wall_s"] = time.perf_counter() - t0
    return d


def val(v):
    if v in ("true", "false"):
        return v == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


if __name__ == "__main__":
    image, tag = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    preset = rest[0] if rest and "=" not in rest[0] else "16 Colors"
    kv = dict(a.split("=", 1) for a in rest if "=" in a)
    up = int(kv.pop("up", 1))
    enhanced = bool(int(kv.pop("enhanced", 0)))
    over = {k: val(v) for k, v in kv.items()}
    d = trace(image, os.path.join(OUT, tag + ".svg"), preset, over, enhanced, up)
    print(f"{tag:28s} {d['width']}x{d['height']}  trace {d['trace_s']:.2f} s  whole call {d['wall_s']:.2f} s  paths {d['paths']}  anchors {d['anchors']}  "
          f"colours {d['colors']}  gradients {d['gradients']}  {d['kb']} KB")
