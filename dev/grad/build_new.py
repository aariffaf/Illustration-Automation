"""build_new.py : the FIXED pipeline (2026-12-26 car feedback) for every test picture, three levels.
  - merge2: smooth panels become one shape with one many-stop gradient (fewer contour-band lines)
  - object parts (MobileSAM) when available
  - sharp letters/logos (sharp.py) from the flat trace16 file, with the gradient paint running on under them
  - pen lines (Balanced / Detailed), never on the letters
  - Step 2a soft shading (soft.py): fake band borders blended, real edges crisp (object-part borders count too)
  - Step 3 brush streaks (hatch.py): faint painted streaks as tapered strokes (Balanced / Detailed)
Writes out/<crop>/N_<level>.svg, adds times to times.json and scores to levels.json (key 'N_<level>').
Usage: build_new.py [crop ...]"""
import sys, os, re, time, json
import numpy as np, cv2
from PIL import Image
import regrad, pen_lines, sharp, soft, hatch, repair as repair_mod
from detail import masks, scores, svg_stats
from measure import render, CROPS, OUT

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "..", "sam", "out")
SOFT = True
HATCH = True


# Softness setting chosen by the user (2026-12-28). "strong" = the Saturday result (blur 5); "off" = no blur, no mask,
# so the browser and Illustrator show the same file.
SOFT_BLUR = {"off": 0.0, "light": 2.5, "strong": 5.0}


def paint(rgb, s16, level, parts=None):
    """The slow part: gradient colour shapes + the sharp letters zone. Does not depend on the softness setting."""
    h, w = rgb.shape[:2]
    keep = {}

    def under(svg):
        frag, zone, info = sharp.select(rgb, render(svg, w, h), s16)
        keep.update(frag=frag, zone=zone, info=info)
        return zone
    P = {"merge2": 1, "dirs": 1, "stops": 12, "m2_slack": 3.0, "under_fn": under}
    if level != "smooth":
        P["pre"] = 2 if level == "balanced" else 0
    if parts is not None:
        P["parts_map"] = parts
    svg, info = regrad.run(rgb, P)
    return svg, info, keep


def build(rgb, s16, level, parts=None, soft_level="strong", painted=None, repair=False):
    """painted: the result of paint() for the same picture / level / parts, to skip the slow part.
    repair: Idea 1 "check and repair" (repair.py) on Balanced / Detailed: put back fine detail where it went missing."""
    svg, info, keep = painted or paint(rgb, s16, level, parts)
    h, w = rgb.shape[:2]
    sinfo = {}
    blur = SOFT_BLUR[soft_level]
    if SOFT and blur > 0:    # Step 2a: soft brush on smooth panels, real edges crisp (soft.py)
        svg, sinfo = soft.soften(svg, rgb, blur=blur, grow=4, feather=3.0, mode="both", flat_max=12, leak_near=1.5, strong_thr=0,
                                   parts=parts, step_ratio=1.6)
    nl = {"lines": 0}
    if level != "smooth":
        ex = cv2.dilate(keep["zone"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pl, nl = pen_lines.lines(rgb, render(svg, w, h), level, exclude=ex)
        svg = svg.replace("</svg>", pl + "\n</svg>")
        if HATCH:            # Step 3: faint painted streaks as tapered brush strokes (hatch.py)
            hs, hi = hatch.hatch(rgb, render(svg, w, h), exclude=ex, min_len=8, wk=1.2, wmin=0.5, wmax=1.6,
                                 dt=1.5 if level == "balanced" else 1.3)
            svg = svg.replace("</svg>", hs + "\n</svg>")
            sinfo["streaks"] = hi.get("streaks", 0)
        if repair:           # Idea 1: compare with the photo, add the missing specks / streaks (never over the letters)
            rf, ri = repair_mod.repair(rgb, svg, exclude=ex, rounds=3, d=(3.0, 2.0, 1.5), kept_max=0.75, e_min=1.5)
            svg = svg.replace("</svg>", rf + "\n</svg>")
            sinfo["repair_marks"] = ri["marks"]
    W = float(re.search(r'viewBox="0 0 ([\d.]+)', svg).group(1))
    svg = sharp.compose(svg, keep["frag"], W / w)
    return svg, {"regions": info["regions"], "sharp": keep["info"], "pen_lines": nl.get("lines", 0), **sinfo}


if __name__ == "__main__":
    crops = sys.argv[1:] or ["hilux", "rose_flower", "bird", "leaf_green", "leaf_yellow", "rose_leaves"]
    lj = os.path.join(OUT, "levels.json")
    for crop in crops:
        rgb = np.asarray(Image.open(os.path.join(CROPS, crop + ".png")).convert("RGB")); h, w = rgb.shape[:2]
        od = os.path.join(OUT, crop)
        s16 = open(os.path.join(od, "trace16.svg"), encoding="utf-8").read()
        pp = os.path.join(PARTS, crop + "_parts.npy")
        parts = np.load(pp).astype(np.int64) if os.path.exists(pp) else None
        M = masks(rgb)
        for level in ("smooth", "balanced", "detailed"):
            t = time.perf_counter()
            svg, info = build(rgb, s16, level, parts)
            el = round(time.perf_counter() - t, 2)
            open(os.path.join(od, f"N_{level}.svg"), "w", encoding="utf-8").write(svg)
            s = {**svg_stats(svg), **scores(rgb, render(svg, w, h), M)}
            tj = os.path.join(od, "times.json")
            times = json.load(open(tj)); times[f"N_{level}"] = el
            json.dump(times, open(tj, "w"), indent=1)
            res = json.load(open(lj)); res.setdefault(crop, {})[f"N_{level}"] = {**info, **s, "time": el}
            json.dump(res, open(lj, "w"), indent=1)
            print(crop, level, f"{el}s", info, {k: s[k] for k in ("paths", "KB", "geo_rec%", "struct%", "dE_calm", "false%")}, flush=True)
