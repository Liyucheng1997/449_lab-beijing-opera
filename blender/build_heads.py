"""构建脸谱头像。blender -b --factory-startup -P build_heads.py -- [id ...] [--preview] [--export] [--thumb]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import blib
import heads

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fl = {x for x in a if x.startswith("--")}
ids = [x for x in a if not x.startswith("--")] or list(heads.CHARS)
for cid in ids:
    t = time.time()
    blib.reset()
    import mats
    mats._cache.clear()
    root = heads.build(cid)
    obs = heads.all_objects(root)
    tri = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in obs if o.type == "MESH")
    print(f"[{cid}] {len(obs)} objs {tri / 1000:.0f}k tris {time.time() - t:.1f}s", flush=True)
    if "--export" in fl:
        blib.bake_ao(obs, 0.05)
        blib.export_glb(os.path.join(blib.OUT_MODELS, f"head_{cid}.glb"), obs)
        print(f"[{cid}] exported {time.time() - t:.1f}s", flush=True)
    if "--preview" in fl or "--thumb" in fl:
        blib.head_studio()
        if "--thumb" in fl:
            blib.render_setup((760, 760), 96, transparent=True)
            blib.camera((-0.62, -1.90, 0.10), (0, 0, 0.03 if cid not in ("sunwukong", "yangguifei") else 0.045), 128 if cid not in ("baozheng", "caocao") else 112)
            blib.render(os.path.join(blib.OUT_THUMBS, f"head_{cid}.png"))
        if "--preview" in fl:
            blib.render_setup((760, 860), 24)
            blib.camera((-0.72, -1.85, 0.10), (0, 0, -0.03), 92 if cid not in ('baozheng', 'caocao') else 80)
            blib.render(os.path.join(blib.PREVIEW, f"head_{cid}.png"))
            if "--close" in fl:
                blib.camera((0, -1.2, 0.02), (0, 0, 0.02), 110)
                blib.render(os.path.join(blib.PREVIEW, f"head_{cid}_close.png"))
