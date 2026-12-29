"""auto_exam.py : what Auto chooses for every exam picture (must stay: clean 42, illustration 2, lineart 3, ink 1)."""
import glob, os, sys, collections
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine
c = collections.Counter()
odd = []
for f in sorted(glob.glob(os.path.join(r"C:\Aariff\Vector_Tracer\exam\inputs", "*.*"))):
    p = engine.auto_pick(engine.load(f))
    c[p] += 1
    if p != "clean":
        odd.append(os.path.basename(f) + "->" + p)
print(dict(c))
print(odd)
