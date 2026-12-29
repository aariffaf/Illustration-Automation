"""make_review_obj.py : dev/grad/review_obj/index.html for the single-object tests (test_objects.py)."""
import json, os, shutil, glob, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "out_obj")
REV = os.path.join(HERE, sys.argv[2] if len(sys.argv) > 2 else "review_obj")
LEVELS = ["trace16", "cartoon", "N_smooth", "N_balanced", "N_detailed"]
os.makedirs(REV, exist_ok=True)
data = {}
for rj in sorted(glob.glob(os.path.join(OUT, "*", "result.json"))):
    od = os.path.dirname(rj); name = os.path.basename(od); r = json.load(open(rj))
    d = os.path.join(REV, name); os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(od, "original.png"), os.path.join(d, "original.png"))
    info = {}
    for f in LEVELS:
        src = os.path.join(od, f + ".svg")
        if not os.path.exists(src) or "error" in r.get(f, {}):
            continue
        shutil.copy(src, os.path.join(d, f + ".svg"))
        svg = open(src, encoding="utf-8").read()
        info[f] = {"objects": svg.count("<path"), "kb": round(len(svg.encode()) / 1024), "time": r.get(f, {}).get("time"),
                   "pen": r.get(f, {}).get("pen_lines", 0)}
    data[name] = {"name": name.replace("_", " "), "w": r["w"], "h": r["h"], "info": info}

html = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Object Tests Review</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#dcdad5;--accent:#2f6f5e}
@media (prefers-color-scheme: dark){:root{--bg:#18181a;--panel:#232326;--ink:#ececee;--muted:#a0a0a6;--line:#3a3a3e;--accent:#6fc2a8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,Segoe UI,Arial,sans-serif}
header{padding:14px 16px 6px}h1{font-size:19px;margin:0 0 4px}p.sub{margin:0;color:var(--muted)}
.bar{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;padding:10px 16px}
.pics button{font-size:13px;padding:5px 9px}
.pics button,.zoom button{border:1px solid var(--line);background:var(--panel);color:var(--ink);padding:6px 11px;border-radius:7px;cursor:pointer;font:inherit}
.pics button.on,.zoom button.on{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);font-weight:600}
.slider{display:flex;align-items:center;gap:10px}.slider input{width:260px;accent-color:var(--accent)}
.ticks{display:flex;justify-content:space-between;width:260px;font-size:12px;color:var(--muted);margin-left:auto}
.lvl{font-weight:700;color:var(--accent);min-width:130px}
.panes{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:6px 16px 16px}
@media (max-width:760px){.panes{grid-template-columns:1fr}.slider input,.ticks{width:200px}}
.pane{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.pane .t{padding:7px 11px;border-bottom:1px solid var(--line);font-size:13px;display:flex;justify-content:space-between;gap:8px}
.view{position:relative;height:66vh;overflow:hidden;cursor:grab;background:#fff;touch-action:none}
.view img{position:absolute;max-width:none;user-select:none;-webkit-user-drag:none}
.stats{color:var(--muted)}
footer{padding:0 16px 18px;color:var(--muted);font-size:13px}
</style></head><body>
<header><h1>__TITLE__</h1>
<p class="sub">Left: the original picture. Right: the vector at the chosen level. Scroll to zoom, drag to move (both sides follow).</p></header>
<div class="bar pics" id="pics"></div>
<div class="bar">
  <div class="slider"><span>Detail</span><div><input id="lv" type="range" min="0" max="4" step="1" value="3">
  <div class="ticks"><span>Trace</span><span>Colour</span><span>Smooth</span><span>Bal.</span><span>Detail</span></div></div>
  <span class="lvl" id="lvname"></span></div>
  <div class="zoom" id="zoom"></div>
</div>
<div class="panes">
  <div class="pane"><div class="t"><b>Original</b><span class="stats">pixels</span></div><div class="view" id="v0"><img id="i0" alt="original"></div></div>
  <div class="pane"><div class="t"><b id="vt">Vector</b><span class="stats" id="st"></span></div><div class="view" id="v1"><img id="i1" alt="vector"></div></div>
</div>
<footer>Trace / Colour = the app today ("Photo → trace, 16 colours" / "Photo → colour illustration"). Small photos are AI-enlarged first. New = the new method (smooth gradients, sharp letters, soft shading with crisp edges); Balanced and Detailed add thin pen lines and fine brush streaks. Objects = paths in the file.</footer>
<script>
const DATA = __DATA__;
const LV = [["trace16","App today: trace 16 colours"],["cartoon","App today: Photo → colour illustration"],["N_smooth","New Smooth"],["N_balanced","New Balanced"],["N_detailed","New Detailed"]];
let crop = Object.keys(DATA)[0], zoom = 1, cx = 0.5, cy = 0.5;
const pics = document.getElementById("pics"), zb = document.getElementById("zoom");
for (const k in DATA){const b=document.createElement("button");b.textContent=DATA[k].name;b.onclick=()=>{crop=k;zoom=1;cx=cy=.5;load()};b.dataset.k=k;pics.appendChild(b)}
for (const z of [1,2,4,8]){const b=document.createElement("button");b.textContent=z+"×";b.onclick=()=>{zoom=z;place()};b.dataset.z=z;zb.appendChild(b)}
const lv = document.getElementById("lv"); lv.oninput = load;
function load(){
  const d = DATA[crop]; let [f,name] = LV[+lv.value];
  document.getElementById("i0").src = crop + "/original.png";
  document.getElementById("i1").src = crop + "/" + f + ".svg";
  document.getElementById("lvname").textContent = name;
  document.getElementById("vt").textContent = "Vector: " + name;
  const s = d.info[f]; if(!s){document.getElementById("st").textContent="(failed)";return;}
  document.getElementById("st").textContent = s.objects + " objects" + (s.pen ? " (" + s.pen + " pen lines inside)" : "") + " · " + s.kb + " KB · " + s.time + " s";
  [...pics.children].forEach(b=>b.classList.toggle("on", b.dataset.k===crop));
  place();
}
function place(){
  const d = DATA[crop];
  for (const i of [0,1]){
    const v = document.getElementById("v"+i), im = document.getElementById("i"+i);
    const fit = Math.min(v.clientWidth / d.w, v.clientHeight / d.h);
    const W = d.w * fit * zoom, H = d.h * fit * zoom;
    im.style.width = W + "px"; im.style.height = H + "px";
    im.style.left = (v.clientWidth / 2 - cx * W) + "px"; im.style.top = (v.clientHeight / 2 - cy * H) + "px";
  }
  [...zb.children].forEach(b=>b.classList.toggle("on", +b.dataset.z===zoom));
}
for (const i of [0,1]){
  const v = document.getElementById("v"+i);
  v.addEventListener("wheel", e=>{e.preventDefault(); zoom = Math.min(16, Math.max(1, zoom * (e.deltaY < 0 ? 1.25 : 0.8))); place()}, {passive:false});
  let drag = null;
  v.addEventListener("pointerdown", e=>{drag={x:e.clientX,y:e.clientY,cx,cy};v.setPointerCapture(e.pointerId);v.style.cursor="grabbing"});
  v.addEventListener("pointermove", e=>{if(!drag)return; const d=DATA[crop], fit=Math.min(v.clientWidth/d.w, v.clientHeight/d.h);
    cx = drag.cx - (e.clientX-drag.x)/(d.w*fit*zoom); cy = drag.cy - (e.clientY-drag.y)/(d.h*fit*zoom); place()});
  v.addEventListener("pointerup", ()=>{drag=null; v.style.cursor="grab"});
}
addEventListener("resize", place);
load();
</script></body></html>"""
open(os.path.join(REV, "index.html"), "w", encoding="utf-8").write(html.replace("__DATA__", json.dumps(data)).replace("__TITLE__", f"{len(data)} pictures: check by eye"))
print(os.path.join(REV, "index.html"), len(data), "objects")
