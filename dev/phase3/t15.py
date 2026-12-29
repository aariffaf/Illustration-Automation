"""t15.py <cases...>: how the noise settings of the fitting change the result (experiment, engine file untouched)"""
import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
Orig = shapes.Tol
VAR = {"cur k.75 smooth": (0.75, 1.0), "k1.5 smooth": (1.5, 1.0), "k1.5 no smooth": (1.5, 0.0), "k.75 no smooth": (0.75, 0.0),
       "k1.0 smooth": (1.0, 1.0), "k1.5 smooth x0.6": (1.5, 0.6)}


def make(kn, sm):
    class T(Orig):
        def __init__(self, k=1.0, smooth=None):
            if smooth is None:                     # the picture frame
                Orig.__init__(self, k, 0.0)
                return
            noise2 = (k - 1.0) / 0.75
            Orig.__init__(self, 1.0 + kn * noise2, smooth * sm)
    return T


for n in sys.argv[1:]:
    ext = "jpg" if n.endswith("_C") else "png"
    rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
    for name, (kn, sm) in VAR.items():
        shapes.Tol = make(kn, sm)
        svg, hx, st = shapes.trace_clean(rgb)
        print(f"{n:18s} {name:18s} lines {st['lines']:3d} arcs {st['arcs']:3d} curves {st['curves']:3d} circles {st['circles']:2d}  fit {st['steps']['fit']:.2f}s")
shapes.Tol = Orig
