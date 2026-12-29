"""app_check.py : the new "Photo -> trace" methods through the app's own engine (vtrace/engine.py)."""
import io, os, sys, time
sys.path.insert(0, r"C:\Aariff\Vector_Tracer")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cv2
from PIL import Image
import resvg_py
from vtrace import engine
P = r"C:\Aariff\Vector_Tracer\samples\photos\hilux.png"
OUT = r"C:\Aariff\Vector_Tracer\dev\photo3\out"


def show(tag, r, dt):
    st = r.stats
    print(f"{tag:26s} {dt:5.2f} s  paths {st['paths']}  points {st['points']}  anchors {st.get('anchors')}  colours {st['colors']}  "
          f"{st['kb']} KB  work {st.get('work')}  timings {r.timings}")
    open(os.path.join(OUT, f"app_{tag}.svg"), "w", encoding="utf-8").write(r.svg)


def on_magenta(svg, w, h):
    return np.asarray(Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h, background="#ff00ff")))).convert("RGB"))


for tag, preset, kw in [("trace16", "trace16", {}), ("trace_hi", "trace_hi", {}), ("trace16_c6_n40", "trace16", dict(max_colors=6, min_speck_px=40)),
                        ("trace16_on", "trace16", dict(upscale=3)), ("trace16_transp", "trace16", dict(remove_background=True)),
                        ("trace_hi_transp", "trace_hi", dict(remove_background=True))]:
    t = time.perf_counter()
    r = engine.trace(P, engine.Options.from_preset(preset, **kw))
    show(tag, r, time.perf_counter() - t)
    if "transp" in tag:
        im = on_magenta(r.svg, 1188, 832)
        mag = (im[..., 0] > 240) & (im[..., 1] < 15) & (im[..., 2] > 240)
        print(f"    see-through share of the picture {mag.mean():.3f}; corner pixel {im[3, 3]}; a pixel on the truck {im[430, 600]}")
        cv2.imwrite(os.path.join(OUT, f"app_{tag}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))

# a see-through PNG made from the sample photo: white-ish pixels -> alpha 0
rgb = engine.load(P)
a = np.where(rgb.min(2) > 235, 0, 255).astype(np.uint8)
tmp = os.path.join(OUT, "_seethrough.png")
cv2.imwrite(tmp, np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), a]))
t = time.perf_counter()
r = engine.trace(tmp, engine.Options.from_preset("trace16"))
show("trace16_alpha_png", r, time.perf_counter() - t)
im = on_magenta(r.svg, 1188, 832)
mag = (im[..., 0] > 240) & (im[..., 1] < 15) & (im[..., 2] > 240)
print(f"    see-through share: picture {np.mean(a == 0):.3f}, result {mag.mean():.3f}; corner pixel {im[3, 3]}")
# raw bytes, the way the app passes a picture
t = time.perf_counter()
r = engine.trace(open(P, "rb").read(), engine.Options.from_preset("trace16"))
show("trace16_bytes", r, time.perf_counter() - t)
# Auto must be unchanged for this photo
print("auto picks:", engine.auto_pick(rgb, False))
