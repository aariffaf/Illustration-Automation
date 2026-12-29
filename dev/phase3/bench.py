import sys,time,os
sys.path.insert(0,sys.argv[1])
import vtracer
from PIL import Image
src=sys.argv[2]; out=sys.argv[3]
im=Image.open(src); print("image",os.path.basename(src),im.size)
for size in [512,1024,2048]:
    w,h=im.size; s=size/max(w,h)
    t=im.convert("RGBA").resize((int(w*s),int(h*s)))
    p=f"{out}/in_{size}.png"; t.save(p)
    t0=time.perf_counter()
    vtracer.convert_file(p,f"{out}/out_{size}.svg",vtracer.Config())
    dt=time.perf_counter()-t0
    print(f"{size}px: {dt:.2f}s  svg={os.path.getsize(f'{out}/out_{size}.svg')//1024}KB")
