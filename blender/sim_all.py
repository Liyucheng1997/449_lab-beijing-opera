"""blender -b --factory-startup -P sim_all.py -- name [--preview]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
import blib, garment
from pattern import MANG, NVMANG, HOUYI, KAO
from costumes import WK_LEGS
JOBS = dict(
    guanyu=lambda: garment.simulate("guanyu", MANG, "guanyu", 14, (0, 0)),
    caocao=lambda: garment.simulate("caocao", MANG, "caocao", 14, (430, 0), belly=18, hold=(1, 0)),
    yangguifei=lambda: garment.simulate("yangguifei", NVMANG, "yangguifei", 13, (0, 470), k=0.86, bend=1.2, mass=0.3, hold=(0, 1)),
    sunwukong=lambda: garment.simulate("sunwukong", HOUYI, "sunwukong", 11, k=0.92, bend=0.6, mass=0.25, legs=False, hold=(1, 1)),
    xiangyu=lambda: garment.simulate("xiangyu", KAO, "xiangyu", 12, bend=4.0, legs=False, hold=(1, 1)),
    tiger=lambda: garment.simulate_skirt("tiger", 186, 142, 985, 390, 95, WK_LEGS, 44),
)
a = sys.argv[sys.argv.index("--") + 1:]
blib.reset()
t = time.time()
X, T = JOBS[a[0]]()
print(f"[{a[0]}] {time.time() - t:.1f}s", flush=True)
if "--preview" in a:
    for o in list(bpy.data.objects):
        if not o.name.startswith("ha"):
            bpy.data.objects.remove(o)
    ob = blib.np_mesh("g", X / 1000, T); ob.data.materials.append(blib.pbr("c", color=(0.3, 0.35, 0.3, 1), rough=0.5, double=True))
    ob.modifiers.new("s", "SUBSURF").render_levels = 1
    area, _ = blib.studio(bg=(0.05, 0.05, 0.05))
    area("k", (-2, -3, 3.4), 1.2, 260); area("f", (3, -2, 1.4), 2, 50); area("r", (1.5, 3, 3), 1, 200)
    blib.render_setup((620, 760), 24)
    for i, loc in enumerate(((-0.9, -5.4, 1.2), (3.4, -4.2, 1.2))):
        blib.camera(loc, (0, 0, 0.86), 85); blib.render(os.path.join(blib.PREVIEW, f"sim_{a[0]}_{i}.png"))
