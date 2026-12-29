import sys,time,os,re
sys.path.insert(0,sys.argv[1])
import vtracer
from PIL import Image
out=sys.argv[2]; src=f"{out}/hut.png"
im=Image.open(src).convert("RGB"); print("input",im.size)
def stats(svg):
    t=open(svg).read()
    paths=t.count("<path"); nodes=len(re.findall(r'[MLCQ]',t))
    return paths,nodes,os.path.getsize(svg)//1024
runs=[("native",1.0,{}),("2x",2.0,{}),("native_detail",1.0,dict(filter_speckle=2,color_precision=7,layer_difference=8)),("2x_detail",2.0,dict(filter_speckle=2,color_precision=7,layer_difference=8))]
for name,sc,kw in runs:
    t=im.resize((int(im.width*sc),int(im.height*sc)),Image.LANCZOS) if sc!=1 else im
    p=f"{out}/hut_{name}.png"; t.save(p); o=f"{out}/hut_{name}.svg"
    t0=time.perf_counter(); vtracer.convert_file(p,o,vtracer.Config(**kw)); dt=time.perf_counter()-t0
    print(f"{name:14s} {t.size}  {dt:6.2f}s  paths={stats(o)[0]} nodes~{stats(o)[1]} svg={stats(o)[2]}KB")
