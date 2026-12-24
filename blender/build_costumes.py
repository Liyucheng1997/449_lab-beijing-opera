"""构建戏服。blender -b --factory-startup -P build_costumes.py -- [id ...] [--preview] [--export] [--thumb]"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import blib
import costumes
import heads
import mats

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fl = {x for x in a if x.startswith("--")}
ids = [x for x in a if not x.startswith("--")] or list(costumes.COSTUMES)


def studio():
    area, _ = blib.studio(bg=(0.035, 0.03, 0.03))
    area("key", (-2.6, -4.2, 3.6), 1.4, 520, (1.0, 0.93, 0.84))
    area("fill", (3.6, -3.0, 1.2), 2.4, 130, (0.85, 0.9, 1.0))
    area("rimL", (-2.6, 2.8, 2.6), 1.4, 380, (1.0, 0.82, 0.6))
    area("rimR", (2.6, 2.6, 2.8), 1.4, 420, (0.75, 0.85, 1.0))


for cid in ids:
    t = time.time()
    blib.reset()
    mats._cache.clear()
    root = costumes.build(cid)
    obs = [root] + list(root.children_recursive)
    print(f"[{cid}] {len(obs)} objs {time.time() - t:.1f}s", flush=True)
    if "--export" in fl:
        for o in obs:  # 细分落地后再烘 AO
            if o.type == "MESH" and o.modifiers:
                bpy.context.view_layer.objects.active = o
                with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
                    for m in list(o.modifiers):
                        bpy.ops.object.modifier_apply(modifier=m.name)
        blib.bake_ao(obs, 0.16)
        blib.export_glb(os.path.join(blib.OUT_MODELS, f"costume_{cid}.glb"), obs)
        print(f"[{cid}] exported {time.time() - t:.1f}s", flush=True)
    if fl & {"--preview", "--thumb"}:
        h = heads.build(cid)
        for o in h.children_recursive:
            if o.name.startswith("Bust"):
                o.hide_render = True
        h.parent = bpy.data.objects["HeadSocket"]
        studio()
        wide = cid in ("xiangyu", "sunwukong")
        tz = {"xiangyu": 1.12, "sunwukong": 1.12, "guanyu": 1.04}.get(cid, 0.98)
        dist = 9.6 if wide else 8.0
        if "--thumb" in fl:
            blib.render_setup((720, 960), 96, transparent=True)
            blib.camera((-0.30 * dist, -0.95 * dist, 1.7), (-0.02 if cid != "yangguifei" else -0.12, 0, {"xiangyu": 1.62, "sunwukong": 1.42}.get(cid, 1.44)), {"xiangyu": 168, "sunwukong": 190}.get(cid, 190))
            blib.render(os.path.join(blib.OUT_THUMBS, f"costume_{cid}.png"))
        if "--preview" in fl:
            blib.render_setup((720, 960), 28)
            for nm, v in (("a", (-0.32, -0.94)), ("b", (0.72, -0.68))):
                blib.camera((v[0] * dist, v[1] * dist, tz + 0.25), (0, 0, tz), 100 if not wide else 96)
                blib.render(os.path.join(blib.PREVIEW, f"costume_{cid}_{nm}.png"))
