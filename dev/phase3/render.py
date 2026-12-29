import sys,io
sys.path.insert(0,sys.argv[1])
import resvg_py
from PIL import Image
out=sys.argv[2]
orig=Image.open(f"{out}/hut.png").convert("RGB")
for name in ["native","native_detail"]:
    png=resvg_py.svg_to_bytes(svg_path=f"{out}/hut_{name}.svg")
    r=Image.open(io.BytesIO(bytes(png))).convert("RGB").resize(orig.size)
    # side-by-side crop of thatch + window area, 2x zoom
    box=(150,60,650,420)
    a=orig.crop(box); b=r.crop(box)
    w,h=a.size; c=Image.new("RGB",(w*2+10,h),"white"); c.paste(a,(0,0)); c.paste(b,(w+10,0))
    c=c.resize((c.width*2//1,c.height*2//1),Image.NEAREST); c.save(f"{out}/compare_{name}.png")
    import math
    d=sum(abs(x-y) for p,q in zip(orig.getdata(),r.getdata()) for x,y in zip(p,q))/(orig.width*orig.height*3)
    print(name,"mean pixel diff",round(d,2))
