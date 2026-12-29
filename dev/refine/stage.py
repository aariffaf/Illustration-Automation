import sys, os, json, shutil
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import svgjson
R = r"C:\Aariff\Vector_Tracer\dev\grad\regress\runs\r1"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_data")
PICS = ["bird_warbler", "coffee_cup", "leaf_spotted", "rose_red_bloom"]     # public sample pictures only (never my_samples / hilux)
for p in PICS:
    J = svgjson.to_json(open(os.path.join(R, p, "balanced_off.svg"), encoding="utf-8").read())
    json.dump(J, open(os.path.join(D, p + ".json"), "w"))
    shutil.copy(os.path.join(R, p, "original.png"), os.path.join(D, p + ".png"))
shutil.copy(os.path.join(os.path.dirname(D), "kaggle_fit", "fit.py"), os.path.join(D, "fit.py"))
json.dump({"title": "vt-refine-input", "id": "YOUR_KAGGLE_USERNAME/vt-refine-input", "licenses": [{"name": "other"}]},
          open(os.path.join(D, "dataset-metadata.json"), "w"))
print(os.listdir(D))
