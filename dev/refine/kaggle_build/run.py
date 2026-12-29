# Step 3 trial, job 1: can diffvg (Apache-2.0, github.com/BachiLi/diffvg) be built here? Then a tiny fit test.
import subprocess, sys, os, time
def sh(c, check=True):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-6000:], flush=True)
    if check and r.returncode: raise SystemExit("FAILED: " + c)
    return r
t0 = time.time()
sh("nvidia-smi; python --version; which nvcc; nvcc --version | tail -2; ls /usr/local | grep -i cuda; cmake --version | head -1", check=False)
import torch; print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)
os.chdir("/kaggle/working")
sh("git clone -q https://github.com/BachiLi/diffvg.git && cd diffvg && git submodule update --init --recursive -q && git log -1 --format=%H")
# newer pybind11 for this Python; old CMake FindCUDA rules
sh("cd diffvg/pybind11 && git fetch -q --tags && git checkout -q v2.13.6")
sh("pip install -q 'cmake<3.27' svgwrite svgpathtools cssutils", check=False)
env = "CMAKE_POLICY_VERSION_MINIMUM=3.5 DIFFVG_CUDA=1"
r = sh(f"cd diffvg && {env} python setup.py install > build.log 2>&1; echo rc=$?; tail -60 build.log", check=False)
sh("ls diffvg/build 2>/dev/null | head; pip list 2>/dev/null | grep -i diffvg", check=False)
os.chdir("/kaggle/working")
try:
    import pydiffvg
except Exception as e:
    sh("find / -name 'diffvg*.so' 2>/dev/null | head", check=False)
    raise SystemExit(f"FAILED import pydiffvg: {e}")
pydiffvg.set_use_gpu(torch.cuda.is_available()); dev = pydiffvg.get_device()
print("BUILD OK", round(time.time() - t0), "s", flush=True)
# tiny fit: a blue square should move onto a red-target circle-ish blob
W = H = 128
tgt = torch.zeros(H, W, 3, device=dev); yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
tgt[((xx - 80) ** 2 + (yy - 70) ** 2 < 900).to(dev)] = torch.tensor([1.0, 0.2, 0.1], device=dev)
pts = torch.tensor([[30., 30.], [50., 30.], [50., 50.], [30., 50.]], requires_grad=True)
path = pydiffvg.Path(num_control_points=torch.zeros(4, dtype=torch.int32), points=pts, is_closed=True)
col = torch.tensor([0.1, 0.3, 1.0, 1.0], requires_grad=True)
grp = pydiffvg.ShapeGroup(shape_ids=torch.tensor([0]), fill_color=col)
render = pydiffvg.RenderFunction.apply
opt = torch.optim.Adam([{"params": [pts], "lr": 1.0}, {"params": [col], "lr": 0.02}])
for i in range(200):
    opt.zero_grad()
    sa = pydiffvg.RenderFunction.serialize_scene(W, H, [path], [grp])
    img = render(W, H, 2, 2, i, None, *sa)
    img = img[:, :, 3:] * img[:, :, :3]
    loss = ((img - tgt) ** 2).mean(); loss.backward(); opt.step()
    if i % 50 == 0 or i == 199: print("fit", i, float(loss), pts.detach().mean(0).tolist(), col.detach()[:3].tolist(), flush=True)
print("ALL DONE", round(time.time() - t0), "s", flush=True)
