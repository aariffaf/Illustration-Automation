import sys
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine, shapes
import numpy as np, cv2
np.set_printoptions(precision=2, suppress=True)
n = sys.argv[1]
ext = "jpg" if n.endswith("_C") else "png"
rgb = engine.load(rf"C:\Aariff\Vector_Tracer\exam\inputs\{n}.{ext}")
h, w = rgb.shape[:2]
S = 4
noise = shapes.noise_level(rgb)
pal = shapes.find_palette(rgb, 24, noise)
labels, other, fown = shapes.label_fine(rgb, pal, S, noise)
labels, other, fown, reg = shapes.clean_labels(labels, other, fown, S * S)
chains, loops, W1 = shapes.planar_map(reg, labels, other, fown, S)
ends, partner = shapes.link_chains(chains, 1 / S)
for node, lst in ends.items():
    print("node", np.array([node % W1, node // W1]) / S, [(k, e, chains[k].left, chains[k].right, chains[k].pts[0 if e == 0 else -1]) for k, e in lst])
    print("     partners", {x: partner.get(x) for x in lst})
