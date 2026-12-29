# Illustration Automation

**Turn photos, artwork and logos into clean, editable SVG vectors. It's free, runs locally, and needs no paid software.**

This is a vector tracer built from scratch to beat the "image trace" button in commercial design tools. That button gives wobbly edges, blobs and lost detail. This one is built for designers who need a separate object (a product, a flower, a logo, a car) as a vector they can actually edit.


---

## Highlights

| | |
|---|---|
| **Logo / flat-art engine** | Sub-pixel edges and clean curves, with no "splash" around shapes. On our own 48-point tracing exam it scored **33/48**. The best single setting of a leading commercial tracer scored **24/48**. |
| **Photo → trace** | Built on the open VectorCraft tracer (Rust). **0.2 s** on a car photo, where the commercial tool took 11.5 s, with a similar look. |
| **Gradient "new method"** | Regions are merged where one smooth colour model fits, then filled with fitted linear or radial gradients. This halves the colour error and the stray edges compared with flat-colour tracing. |
| **Check & repair** | Renders the SVG, finds where it lost detail compared with the photo, and adds small shapes only there. Detail kept goes up about 7 points on average, and no test picture got worse. |
| **GPU refinement (diffvg)** | Every point and colour of the finished SVG is nudged until the render matches the photo. Detail kept goes from **~60% to ~90%**. Runs on a free Kaggle T4 GPU. |
| **Measured, not eyeballed** | A fixed 17-picture regression set scores every change on edge accuracy, detail kept, colour error (ΔE) and false edges, and flags anything that gets worse. |

## Results: GPU refinement

Same SVG before and after refinement, scored against the original picture:

| Picture | Detail kept | Colour error ΔE | Shape accuracy |
|---|---|---|---|
| Bird (Audubon) | 58.9% → **91.8%** | 0.97 → **0.65** | 99.6% → **100%** |
| Rose (Redouté) | 68.3% → **88.0%** | 1.70 → 1.74 | 99.8% → **100%** |
| Spotted leaf (Redouté) | 61.6% → **90.2%** | 1.20 → **0.92** | 99.9% → **100%** |

On four complex full-size photos (a tower, a palm tree, an SUV, a building), detail kept went from **66–75% to 89–92%**.


## How it works

```
picture ─► repair & enlarge (Real-ESRGAN for small inputs)
        ─► choose an engine:  Clean (logos / flat art)  ·  Photo → trace (VectorCraft)  ·  Gradient method
        ─► check & repair (put back lost fine detail)
        ─► optional: GPU refine with diffvg (Kaggle)
        ─► SVG (plain paths + gradients, opens in any vector editor)
```

## Project layout

| Path | What it is |
|---|---|
| `app.py`, `ui/` | Local web app at http://127.0.0.1:47615: paste or drop a picture, get an SVG |
| `vtrace/` | The engines: `engine.py`, `shapes.py`, `fastfit.py`, `photo.py`, `strokes.py`, `vc.py`, `enhance.py`, `neural.py` |
| `exam.py` | The 48-point tracing exam (edges, corners, small text, noise, JPEG damage) |
| `dev/grad/` | Gradient method (`regrad.py`, `build_new.py`, `repair.py`), the regression set (`regress/`) and a paste-to-test page |
| `dev/refine/` | GPU refinement: SVG ⇄ shape list (`svgjson.py`), the diffvg fitter, and Kaggle job scripts |
| `dev/phase3/`, `dev/photo2/`, `dev/photo3/` | Research prototypes and measurement tools |
| `dev/vc/vctrace/` | Command-line wrapper around the VectorCraft tracer (Rust) |
| `dev/sam/` | Object-part masks with MobileSAM (optional) |

## Setup

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
# photo tracer: build the Rust wrapper and copy it to vtrace/bin/vctrace.exe
cargo build --release --manifest-path dev/vc/vctrace/Cargo.toml
python app.py        # opens http://127.0.0.1:47615
```

Model weights are not included. Put them in `models/`:
- `realesr-general-x4v3.pth` from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause)
- MobileSAM weights (optional) from [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) (Apache-2.0)

GPU refinement runs on Kaggle. Set your username in `dev/refine/**/kernel-metadata.json` and `stage*.py` (`YOUR_KAGGLE_USERNAME`).

## Licence

MIT, see [LICENSE](LICENSE). Bundled VectorCraft code keeps its own MIT OR Apache-2.0 licence.

## Credits

- [VectorCraft](https://github.com/storytold/vectorcraft): open tracer, MIT OR Apache-2.0. Licence and notice files are kept in `dev/vc/vctrace/trace/` and `vtrace/bin/`.
- [diffvg](https://github.com/BachiLi/diffvg) (Apache-2.0): differentiable vector rendering.
- [vtracer](https://github.com/visioncortex/vtracer), [resvg](https://github.com/RazrFalcon/resvg), [scikit-image](https://scikit-image.org/), [OpenCV](https://opencv.org/), [Numba](https://numba.pydata.org/).
- Test art used for the numbers above: J. J. Audubon, *Birds of America* (public domain); Henry Joseph Redouté, *Les Roses* (Cleveland Museum of Art, CC0).
