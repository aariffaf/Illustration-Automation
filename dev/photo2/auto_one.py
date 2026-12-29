import sys, glob, os
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
from vtrace import engine
fs = [r"C:\Aariff\Vector_Tracer\exam\inputs\text_bold_C.jpg", r"C:\Aariff\Vector_Tracer\exam\inputs\text_bold_A.png",
      r"C:\Aariff\Vector_Tracer\exam\inputs\badge_C.jpg", r"C:\Aariff\Vector_Tracer\exam\inputs\rings_C.jpg",
      r"C:\Aariff\Vector_Tracer\exam\inputs\text_small_C.jpg"]
fs += sorted(glob.glob(r"C:\Aariff\Vector_Tracer\samples\photos\*.*"))
for f in fs:
    rgb = engine.load(f)
    print(os.path.basename(f), engine.auto_pick(rgb), engine.analyse(rgb))
