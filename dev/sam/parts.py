"""parts.py : STEP 1 - the tool 'sees' objects. MobileSAM (Apache-2.0, dev/sam/third_party) splits a picture into
parts (petals, feather groups, leaves) without being told what they are.
usage (run with dev/sam/.venv/Scripts/python.exe):  parts.py [crop ...] [pps=32] [iou=0.86] [stab=0.90]
writes dev/sam/out/<crop>_parts.npy (int32 label map, 0 = no part) and <crop>_parts.png (picture + part borders)"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shims"))          # torchvision / timm stand-ins (tiny, ours)
sys.path.insert(0, os.path.join(HERE, "third_party"))
import numpy as np, cv2, torch
from PIL import Image
from mobile_sam.build_sam import build_sam_vit_t
from mobile_sam import SamAutomaticMaskGenerator

CROPS = r"C:\Aariff\Vector_Tracer\samples\botanical\crops"
OUT = os.path.join(HERE, "out")
torch.manual_seed(0)
_model = None


def model():
    global _model
    if _model is None:
        m = build_sam_vit_t(checkpoint=None)
        sd = torch.load(os.path.join(HERE, "third_party", "mobile_sam.pt"), map_location="cpu", weights_only=True)
        m.load_state_dict(sd); m.eval()
        _model = m
    return _model


def parts(rgb, pps=32, iou=0.86, stab=0.90, min_area=40):
    """-> int32 label map (0 = not covered), list of mask dicts. Bigger parts first, smaller parts drawn over them,
    so a feather inside the wing keeps its own label."""
    gen = SamAutomaticMaskGenerator(model(), points_per_side=pps, pred_iou_thresh=iou, stability_score_thresh=stab,
                                    min_mask_region_area=min_area, crop_n_layers=0)
    with torch.no_grad():
        ms = gen.generate(rgb)
    ms = sorted(ms, key=lambda m: -m["area"])
    lab = np.zeros(rgb.shape[:2], np.int32)
    for i, m in enumerate(ms, 1):
        lab[m["segmentation"]] = i
    # relabel 1..n (parts fully hidden by smaller ones disappear)
    u, inv = np.unique(lab, return_inverse=True)
    lab = inv.reshape(lab.shape).astype(np.int32)
    if u[0] != 0:
        lab += 1
    return lab, ms


def show(rgb, lab):
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]; edge[1:] |= lab[1:] != lab[:-1]
    rng = np.random.default_rng(3)
    col = rng.integers(40, 230, (lab.max() + 1, 3)).astype(np.uint8); col[0] = 255
    tint = (0.55 * rgb + 0.45 * col[lab]).astype(np.uint8)
    tint[lab == 0] = (0.5 * rgb[lab == 0] + 127).astype(np.uint8)
    big = cv2.resize(tint, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    e2 = cv2.resize(edge.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
    big[e2] = (20, 20, 20)
    o2 = cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return np.hstack([o2, np.full((o2.shape[0], 8, 3), 255, np.uint8), big])


if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    crops = [a for a in sys.argv[1:] if "=" not in a] or ["bird", "rose_flower"]
    os.makedirs(OUT, exist_ok=True)
    for c in crops:
        rgb = np.asarray(Image.open(os.path.join(kv.get("dir", CROPS), c + ".png")).convert("RGB"))
        t = time.perf_counter()
        lab, ms = parts(rgb, int(kv.get("pps", 32)), float(kv.get("iou", 0.86)), float(kv.get("stab", 0.90)))
        el = time.perf_counter() - t
        np.save(os.path.join(OUT, c + "_parts.npy"), lab)
        Image.fromarray(show(rgb, lab)).save(os.path.join(OUT, c + "_parts.png"))
        cover = (lab > 0).mean() * 100
        print(f"{c}: {len(ms)} masks -> {lab.max()} parts, covers {cover:.0f}% of the picture, {el:.1f} s", flush=True)
