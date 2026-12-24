"""一键重建：雕头 → 绘脸谱/刺绣 → 布料模拟 → Blender 装配导出 → 缩略图。

用法：python build_all.py [--blender D:/Blender/blender.exe] [--only heads|costumes|textures|sim|thumbs] [--jobs 4]
全部重建大约十来分钟（RTX 5080 笔记本）。
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
HEADS = ["guanyu", "baozheng", "caocao", "zhangfei", "douerdun", "sunwukong", "xiangyu", "yangguifei"]
COSTUMES = ["guanyu", "caocao", "xiangyu", "yangguifei", "sunwukong"]
ap = argparse.ArgumentParser()
ap.add_argument("--blender", default="D:/Blender/blender.exe")
ap.add_argument("--only", default="")
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
for d in ("build/tex", "build/mesh", "build/preview", "site/models", "site/thumbs", "site/textures"):
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)


def run(name, cmd):
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    bad = r.returncode or "Traceback" in r.stdout + r.stderr
    print(f"{'失败' if bad else '完成'} {name} {time.time() - t:.0f}s", flush=True)
    if bad:
        print((r.stdout + r.stderr)[-3000:])
        raise SystemExit(1)


def many(jobs, n):
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda j: run(*j), jobs))


bl = lambda script, *args: [a.blender, "-b", "--factory-startup", "-P", f"blender/{script}.py", "--", *args]
py = lambda s, *args: [sys.executable, s, *args]
want = lambda k: not a.only or a.only == k
if want("textures"):
    many([("雕头", py("sculpt/heads.py")), ("手型", py("sculpt/hands.py"))], 1)
    many([("脸谱", py("textures/faces.py")), ("刺绣", py("textures/embroider.py")), ("发丝锦缎", py("textures/misc.py"))], 1)
if want("sim"):
    many([(f"布料 {c}", bl("sim_all", c)) for c in COSTUMES + ["tiger"]], a.jobs)
if want("heads"):
    many([(f"头像 {c}", bl("build_heads", c, "--export")) for c in HEADS], a.jobs)
if want("costumes"):
    many([(f"戏服 {c}", bl("build_costumes", c, "--export")) for c in COSTUMES], a.jobs)
if want("thumbs"):
    many([(f"缩略图 {c}", bl("build_heads", c, "--thumb")) for c in HEADS] + [(f"剧照 {c}", bl("build_costumes", c, "--thumb")) for c in COSTUMES], a.jobs)
if want("thumbs") or want("textures"):
    run("WebP", py("tools/to_webp.py"))
