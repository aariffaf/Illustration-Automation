# Step 3 trial: nudge every point and colour of our finished SVG so its picture matches the photo (diffvg).
# usage: python fit.py <in.json> <photo.png> <out.json> [iters] [minutes]
import sys, json, time, math
import numpy as np, torch
from PIL import Image
import pydiffvg

pydiffvg.set_use_gpu(torch.cuda.is_available()); dev = pydiffvg.get_device()
src, photo, out = sys.argv[1:4]
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
budget = float(sys.argv[5]) * 60 if len(sys.argv) > 5 else 1e9
J = json.load(open(src))
tgt = torch.tensor(np.asarray(Image.open(photo).convert("RGB")), dtype=torch.float32, device=dev) / 255
H, W = tgt.shape[:2]
k = W / J["W"]
T = lambda a: torch.tensor(a, dtype=torch.float32)

# gradients (shared between shapes that use the same id)
G = {}
for gid, g in J["grads"].items():
    st = np.array(g["stops"], np.float32)
    offs, cols = T(st[:, 0]), T(st[:, 1:5]).requires_grad_(True)
    if g["type"] == "linear":
        p = [T([g["x1"] * k, g["y1"] * k]).requires_grad_(True), T([g["x2"] * k, g["y2"] * k]).requires_grad_(True)]
        obj = pydiffvg.LinearGradient(begin=p[0], end=p[1], offsets=offs, stop_colors=cols)
    else:
        p = [T([g["cx"] * k, g["cy"] * k]).requires_grad_(True), T([g["r"] * k, g["r"] * k]).requires_grad_(True)]
        obj = pydiffvg.RadialGradient(center=p[0], radius=p[1], offsets=offs, stop_colors=cols)
    G[gid] = {"obj": obj, "cols": cols, "geo": p, "type": g["type"]}

shapes, groups, P, P0, solid, sws = [], [], [], [], [], []
for s in J["shapes"]:
    ids = []
    for sub in s["subs"]:
        pts = T(sub["pts"]) * k
        pts.requires_grad_(True); P.append(pts); P0.append(pts.detach().clone())
        sw = T(max(s["sw"] * k, 0.05)).requires_grad_(bool(s["stroke"]))
        if s["stroke"]:
            sws.append(sw)
        shapes.append(pydiffvg.Path(num_control_points=torch.tensor(sub["ncp"], dtype=torch.int32), points=pts,
                                    is_closed=sub["closed"], stroke_width=sw))
        ids.append(len(shapes) - 1)
    f = s["fill"]
    if f is None:
        fill = None
    elif "grad" in f:
        fill = G[f["grad"]]["obj"]
    else:
        fill = T(f["rgba"][:3] + [f["rgba"][3] * s.get("fill_op", 1)]).requires_grad_(True); solid.append(fill)
    stroke = T(s["stroke"]).requires_grad_(True) if s["stroke"] else None
    if stroke is not None:
        solid.append(stroke)
    groups.append(pydiffvg.ShapeGroup(shape_ids=torch.tensor(ids), fill_color=fill, stroke_color=stroke, use_even_odd_rule=False))

render = pydiffvg.RenderFunction.apply
def draw(seed, spp=2):
    sa = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, groups)
    img = render(W, H, spp, spp, seed, None, *sa)
    return img[:, :, 3:] * img[:, :, :3] + (1 - img[:, :, 3:])      # on white, like the page

def loss_of(img):
    l = ((img - tgt) ** 2).mean()
    a = torch.nn.functional.avg_pool2d(img.permute(2, 0, 1)[None], 2); b = torch.nn.functional.avg_pool2d(tgt.permute(2, 0, 1)[None], 2)
    return l + 0.5 * ((a - b) ** 2).mean()

gcols = [g["cols"] for g in G.values()]; ggeo = [p for g in G.values() for p in g["geo"]]
opt = torch.optim.Adam([{"params": P, "lr": 0.25}, {"params": solid + gcols, "lr": 0.004},
                        {"params": ggeo, "lr": 0.25}, {"params": sws, "lr": 0.02}])
LAM = 2e-4                                     # keep points near where they started (no wild drift, no tangles)
log = {"w": W, "h": H, "shapes": len(J["shapes"]), "paths": len(shapes), "loss": []}
with torch.no_grad():
    img0 = draw(0, 4)
log["mse0"] = float(((img0 - tgt) ** 2).mean())
Image.fromarray((img0.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(out.replace(".json", "_start.png"))
t0 = time.time()
for i in range(iters):
    for gp in opt.param_groups[:1] + opt.param_groups[2:3]:
        gp["lr"] = 0.25 * (0.5 * (1 + math.cos(math.pi * i / iters)) * 0.9 + 0.1)
    opt.zero_grad()
    img = draw(i + 1)
    l = loss_of(img)
    reg = sum(((p - q) ** 2).sum() for p, q in zip(P, P0)) / sum(q.numel() for q in P0)
    (l + LAM * reg).backward()
    opt.step()
    with torch.no_grad():
        for c in solid + gcols:
            c.clamp_(0, 1)
        for g in G.values():
            if g["type"] == "radial":
                g["geo"][1].clamp_(min=1.0)
        for s in sws:
            s.clamp_(0.1, 20)
    if i % 10 == 0 or i == iters - 1:
        el = time.time() - t0
        log["loss"].append([i, round(float(l), 6), round(el, 1)])
        print(f"PROGRESS {out} it {i} loss {float(l):.6f} drift {float(reg) ** 0.5:.2f}px {el:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    if time.time() - t0 > budget:
        print("time budget reached at", i, flush=True); break
log["iters"] = i + 1; log["seconds"] = round(time.time() - t0, 1)
with torch.no_grad():
    img1 = draw(0, 4)
log["mse1"] = float(((img1 - tgt) ** 2).mean())
Image.fromarray((img1.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(out.replace(".json", "_end.png"))

# write back (viewBox units)
pi = 0
for s, grp in zip(J["shapes"], groups):
    for sub in s["subs"]:
        sub["pts"] = (P[pi].detach().cpu().numpy() / k).round(3).tolist()
        if s["stroke"]:
            s["sw"] = float(shapes[pi].stroke_width.detach()) / k
        pi += 1
    if s["fill"] is not None and "rgba" in s["fill"]:
        c = grp.fill_color.detach().cpu().numpy().tolist()
        s["fill"]["rgba"] = c[:3] + [1.0]; s["fill_op"] = c[3]
    if s["stroke"]:
        s["stroke"] = grp.stroke_color.detach().cpu().numpy().tolist()
for gid, g in G.items():
    jg = J["grads"][gid]
    cols = g["cols"].detach().cpu().numpy()
    jg["stops"] = [[st[0], *map(float, c)] for st, c in zip(jg["stops"], cols)]
    a, b = (x.detach().cpu().numpy() / k for x in g["geo"])
    if g["type"] == "linear":
        jg.update(x1=float(a[0]), y1=float(a[1]), x2=float(b[0]), y2=float(b[1]))
    else:
        jg.update(cx=float(a[0]), cy=float(a[1]), r=float(b.mean()))
json.dump(J, open(out, "w"))
json.dump(log, open(out.replace(".json", "_log.json"), "w"), indent=1)
print("FIT DONE", out, "mse", round(log["mse0"], 6), "->", round(log["mse1"], 6), log["seconds"], "s", flush=True)
