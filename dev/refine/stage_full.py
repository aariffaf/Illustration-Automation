# the user's own 4 photos (OK'd for a PRIVATE Kaggle dataset on 2026-12-29); delete the dataset after the test
import sys, os, json, shutil
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import svgjson
R = r"C:\Aariff\Vector_Tracer\dev\grad\regress\runs\r1"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_data_full")
PICS = ["burj_khalifa", "dates_tree", "jeep", "oman_building"]
for p in PICS:
    J = svgjson.to_json(open(os.path.join(R, p, "balanced_off.svg"), encoding="utf-8").read())
    json.dump(J, open(os.path.join(D, p + ".json"), "w"))
    shutil.copy(os.path.join(R, p, "original.png"), os.path.join(D, p + ".png"))
    print(p, len(J["shapes"]) if "shapes" in J else "", "shapes")
shutil.copy(os.path.join(os.path.dirname(D), "kaggle_fit", "fit.py"), os.path.join(D, "fit.py"))
json.dump({"title": "vt-refine-mine", "id": "YOUR_KAGGLE_USERNAME/vt-refine-mine", "licenses": [{"name": "other"}]},
          open(os.path.join(D, "dataset-metadata.json"), "w"))
print(os.listdir(D))
