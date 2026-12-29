"""Batch tracing from the command line.

  .venv\\Scripts\\python.exe trace_cli.py image1.png image2.jpg --preset logo --transparent
  .venv\\Scripts\\python.exe trace_cli.py "C:\\folder\\*.png" --preset illustration --out C:\\out

Presets: auto (default), ink, cartoon, lineart, illustration, logo, c3, c6, c16
"""
import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtrace import engine  # noqa: E402


def one(job):
    path, out_dir, preset, transparent = job
    r = engine.trace(path, engine.Options.from_preset(preset, remove_background=transparent))
    out = os.path.join(out_dir or os.path.dirname(path), os.path.splitext(os.path.basename(path))[0] + "_vector.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write(r.svg)
    return path, out, r.timings["total"], r.stats["paths"], len(r.palette)


def main():
    ap = argparse.ArgumentParser(description="Trace images to SVG (free, offline).")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--preset", default="auto", choices=list(engine.PRESETS))
    ap.add_argument("--transparent", action="store_true", help="remove the background colour")
    ap.add_argument("--out", default="", help="output folder (default: next to each image)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    files = [f for pat in a.inputs for f in (glob.glob(pat) or [pat]) if os.path.isfile(f)]
    if not files:
        sys.exit("No image files found.")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    t = time.perf_counter()
    jobs = [(f, a.out, a.preset, a.transparent) for f in files]
    with ProcessPoolExecutor(max_workers=min(a.workers, len(files))) as ex:
        for src, out, secs, paths, cols in ex.map(one, jobs):
            print(f"{os.path.basename(src)} -> {out}  ({secs:.2f}s, {paths} paths, {cols} colours)")
    print(f"Done: {len(files)} image(s) in {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
