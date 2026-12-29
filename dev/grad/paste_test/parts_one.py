"""parts_one.py : MobileSAM object parts for ONE picture (run with dev/sam/.venv/Scripts/python.exe).
usage: parts_one.py in.png out.npy"""
import sys, os
sys.path.insert(0, r"C:\Aariff\Vector_Tracer\dev\sam")
import numpy as np
from PIL import Image
import parts as P

rgb = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
lab, ms = P.parts(rgb)
np.save(sys.argv[2], lab)
print(int(lab.max()), "parts", flush=True)
