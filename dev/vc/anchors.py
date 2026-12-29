"""anchors.py tag... : anchor points of SVG files counted one way for all (drawn segments = anchors on closed paths)."""
import os, re, sys
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"
PER = {"m": 2, "l": 2, "t": 2, "h": 1, "v": 1, "c": 6, "s": 4, "q": 4, "a": 7}
for tag in sys.argv[1:]:
    svg = open(os.path.join(OUT, tag + ".svg"), encoding="utf-8").read()
    n = 0
    for d in re.findall(r'\sd="([^"]*)"', svg):
        for cmd, args in re.findall(r"([MmLlHhVvCcSsQqTtAa])([^MmLlHhVvCcSsQqTtAaZz]*)", d):
            k = len(re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?", args)) // PER[cmd.lower()]
            n += k - 1 if cmd.lower() == "m" else k      # the first pair after M is the start, not a segment
    print(f"{tag:28s} paths {svg.count('<path'):5d}  anchors {n}")
