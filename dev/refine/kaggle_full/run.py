# Step 3 trial: build diffvg (patched for CUDA 13 / Python 3.13), then refine our 4 SVGs on the 2 GPUs.
import subprocess, sys, os, time, glob, shutil, sysconfig
def sh(c, check=True, tail=4000):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-tail:], flush=True)
    if check and r.returncode: raise SystemExit("FAILED: " + c)
    return r
t0 = time.time()
INP = glob.glob("/kaggle/input/**/fit.py", recursive=True)[0].rsplit("/", 1)[0]
print("input", INP, os.listdir(INP), flush=True)
inc = sysconfig.get_paths()["include"]; print("python include", inc, os.path.exists(os.path.join(inc, "Python.h")), flush=True)
os.chdir("/kaggle/working")
sh("git clone -q https://github.com/BachiLi/diffvg.git && cd diffvg && git submodule update --init --recursive -q")
sh("cd diffvg/pybind11 && git fetch -q --tags && git checkout -q -f v2.13.6")
py = sys.executable
patch = r'''
import re
p = "diffvg/CMakeLists.txt"; s = open(p).read()
s = s.replace("set(CMAKE_CUDA_STANDARD 11)", "set(CMAKE_CUDA_STANDARD 17)")
s = s.replace('-std=c++11")', '-std=c++17 -arch=sm_75 --expt-relaxed-constexpr")')
s = s.replace("CXX_STANDARD 11)", "CXX_STANDARD 17)")
s = s.replace("find_package(TensorFlow)", "set(TensorFlow_FOUND OFF)")
s = s.replace("find_package(Python 3.7 COMPONENTS Development REQUIRED)", "find_package(Python 3.7 COMPONENTS Interpreter Development REQUIRED)")
open(p, "w").write(s)
p = "diffvg/setup.py"; s = open(p).read()
s = s.replace('tf_spec = importlib.util.find_spec("tensorflow")', "tf_spec = None")
s = s.replace("'-DPYTHON_INCLUDE_PATH=' + include_path]", "'-DPYTHON_INCLUDE_PATH=' + include_path, '-DPython_EXECUTABLE=' + sys.executable, '-DPYTHON_EXECUTABLE=' + sys.executable, '-DPython_ROOT_DIR=' + sys.prefix]")
open(p, "w").write(s)
print("patched")
'''
open("patch.py", "w").write(patch); sh(f"{py} patch.py")
sh(r"grep -n 'c++17\|TensorFlow_FOUND OFF\|Interpreter Development' diffvg/CMakeLists.txt; grep -n 'Python_EXECUTABLE\|tf_spec = None' diffvg/setup.py", check=False)
env = "unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH; export CMAKE_POLICY_VERSION_MINIMUM=3.5 CCCL_IGNORE_DEPRECATED_CPP_DIALECT=1"
r = sh(f"cd diffvg && {env} && {py} setup.py install > build.log 2>&1; echo rc=$?; grep -n -m 40 ' error' build.log; tail -15 build.log", check=False)
sh("cp diffvg/build.log /kaggle/working/build.log", check=False)
os.chdir("/kaggle/working/out" if os.path.isdir("/kaggle/working/out") else "/kaggle/working")
sh(f"{py} -m pip install -q svgpathtools cssutils scikit-image 2>&1 | tail -3", check=False)
r = subprocess.run([py, "-c", "import pydiffvg, torch; pydiffvg.set_use_gpu(True); print('pydiffvg OK', pydiffvg.__file__)"], text=True, capture_output=True)
print(r.stdout, r.stderr[-3000:], flush=True)
if r.returncode:
    raise SystemExit("FAILED import pydiffvg")
print("BUILD OK", round(time.time() - t0), "s", flush=True)
shutil.rmtree("/kaggle/working/diffvg", ignore_errors=True)   # keep the output small: source tree not needed after install
os.makedirs("/kaggle/working/out", exist_ok=True); os.chdir("/kaggle/working/out")
pics = sorted(os.path.basename(f)[:-5] for f in glob.glob(INP + "/*.json") if not f.endswith("metadata.json"))
lanes = [["burj_khalifa", "oman_building"], ["jeep", "dates_tree"]]   # balanced by picture area (2 GPUs)
procs = []
for gpu, lane in enumerate(lanes):
    cmd = " && ".join(f"{py} {INP}/fit.py {INP}/{p}.json {INP}/{p}.png {p}_fit.json 300 50 > {p}_fit.txt 2>&1" for p in lane)
    procs.append(subprocess.Popen(cmd, shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
while any(p.poll() is None for p in procs):
    time.sleep(60)
    for f in sorted(glob.glob("*_fit.txt")):
        last = [l for l in open(f).read().splitlines() if l.strip()][-1:] 
        print(f, last[0][:200] if last else "", flush=True)
for f in sorted(glob.glob("*_fit.txt")):
    print("=====", f); print(open(f).read()[-2500:], flush=True)
print("ALL DONE", round(time.time() - t0), "s", flush=True)
