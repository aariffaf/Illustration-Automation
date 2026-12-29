"""Photo -> trace that follows the colours (the job Illustrator's Image Trace does), through VectorCraft's tracer.

The tracer is VectorCraft's own Image Trace crate (`vectorcraft-trace`, github.com/storytold/vectorcraft v0.27.0,
licence MIT OR Apache-2.0, free for paid work). It is built, unchanged, into `bin/vctrace.exe` with a small
command-line wrapper of ours (source: dev/vc/vctrace). The licence texts lie beside it in `bin/`.

Measured on samples/photos/hilux.png (1188x832), preset 16 Colors, noise 15: 0.2 s, 883 paths, 14,056 anchors;
Illustrator's Image Trace "16 Colors" on the same picture: 11.5 s, 864 paths, 9,452 anchors.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile

import cv2
import numpy as np

EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "vctrace.exe")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)      # the app runs without a console: do not flash one


def available() -> bool:
    return os.path.exists(EXE)


def _border_colour(rgb: np.ndarray) -> str:
    """The colour on most of the picture's edge, as #rrggbb (the background a 'transparent' trace leaves out)."""
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int32)
    key = (edge[:, 0] >> 3 << 10) | (edge[:, 1] >> 3 << 5) | (edge[:, 2] >> 3)
    top = np.bincount(key).argmax()
    c = edge[key == top].mean(0).round().astype(int)
    return "#{:02x}{:02x}{:02x}".format(*c)


def trace_photo(rgb: np.ndarray, alpha: np.ndarray | None = None, colors: int = 16, noise: int = 15,
                transparent: bool = False, up: int = 1) -> tuple[str, list[str], dict]:
    """rgb (h, w, 3) uint8 [+ alpha (h, w) uint8] -> (svg, palette as #rrggbb, extra stats).

    colors > 0: that many colours (Illustrator's "16 Colors" kind of trace); colors == 0: as many as the photo's
    tones need ("High Fidelity Photo"). noise: areas smaller than this many pixels join a neighbour.
    transparent: the background colour (most of the picture's edge) is left out where it touches the edge.
    up: the picture is enlarged this many times first (thin details get a middle; JPEG blocks get bigger too).
    """
    if not available():
        raise RuntimeError("The photo tracer (vtrace/bin/vctrace.exe) is missing.")
    h, w = rgb.shape[:2]
    up = max(1, int(up))
    work, a = rgb, alpha
    if up > 1:
        work = cv2.resize(rgb, (w * up, h * up), interpolation=cv2.INTER_CUBIC)
        if a is not None:
            a = cv2.resize(a, (w * up, h * up), interpolation=cv2.INTER_LINEAR)
    over: dict = {"noise": int(max(1, noise) * up * up)}
    if colors > 0:
        preset = "16 Colors"
        over["colors"] = int(min(256, max(2, colors)))
    else:
        preset = "High Fidelity Photo"
    if transparent:
        over.update(ignoreWhite=True, ignoreBackground=True, ignoreColor=_border_colour(rgb))
    bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
    if a is not None:
        bgr = np.dstack([bgr, a])
    d = tempfile.mkdtemp(prefix="vctrace_")
    src, out = os.path.join(d, "in.png"), os.path.join(d, "out.svg")
    try:
        cv2.imwrite(src, bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        r = subprocess.run([EXE, src, out, "--preset", preset, "--set", json.dumps(over)],
                           capture_output=True, text=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError("Photo tracer: " + (r.stderr.strip() or f"exit code {r.returncode}"))
        info = json.loads(r.stdout)
        with open(out, encoding="utf-8") as f:
            svg = f.read()
    finally:
        for p in (src, out):
            if os.path.exists(p):
                os.remove(p)
        os.rmdir(d)
    if up > 1:      # back to the picture's own size; the path numbers stay in enlarged pixels
        svg = re.sub(r"<svg [^>]*>", f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                                     f'viewBox="0 0 {w * up} {h * up}">', svg, 1)
    extra = {"engine": "vectorcraft-trace 0.27.0", "anchors": info["anchors"], "work": f"{w * up}x{h * up}",
             "trace_s": round(info["trace_s"], 3)}
    return svg, info["palette"], extra
