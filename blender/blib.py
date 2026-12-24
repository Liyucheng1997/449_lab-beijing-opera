"""Blender 通用工具：清场、材质、渲染、导出。"""
import math
import os
import bpy
import mathutils
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "build", "tex")
OUT_MODELS = os.path.join(ROOT, "site", "models")
OUT_THUMBS = os.path.join(ROOT, "site", "thumbs")
PREVIEW = os.path.join(ROOT, "build", "preview")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def enable_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = t
            prefs.get_devices()
            ok = False
            for d in prefs.devices:
                d.use = d.type != "CPU"
                ok |= d.use
            if ok:
                return t
        except Exception:
            pass
    return "CPU"


def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def img(path, colorspace="sRGB"):
    name = os.path.basename(path)
    im = bpy.data.images.get(name)
    if im is None:
        im = bpy.data.images.load(path)
    im.colorspace_settings.name = colorspace
    return im


def pbr(name, color=(0.8, 0.8, 0.8, 1), rough=0.5, metal=0.0, base_tex=None, rough_tex=None,
        normal_tex=None, normal_strength=1.0, alpha_tex=None, sheen=0.0, sss=0.0, coat=0.0,
        emission=None, double=False, alpha_clip=False, extend=False):
    """生成 glTF 兼容的 Principled BSDF 材质（导出器能识别的节点结构）。"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if sheen:
        bsdf.inputs["Sheen Weight"].default_value = sheen
        bsdf.inputs["Sheen Roughness"].default_value = 0.4
        bsdf.inputs["Sheen Tint"].default_value = tuple(min(1.0, c * 1.6 + 0.05) for c in color[:3]) + (1,)
    if sss:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.2)
        bsdf.inputs["Subsurface Scale"].default_value = 0.004
    if coat:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.15
    x = -500
    if base_tex:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img(base_tex)
        t.location = (x, 300)
        if extend:
            t.extension = "EXTEND"
        if color != (0.8, 0.8, 0.8, 1) and color is not None and tuple(color[:3]) != (1, 1, 1):
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs[7].default_value = color
            nt.links.new(t.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_tex == "same":
            nt.links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
    if rough_tex:
        # glTF：粗糙度 = G 通道，金属度 = B 通道
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img(rough_tex, "Non-Color")
        t.location = (x, 0)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (x + 250, 0)
        nt.links.new(t.outputs["Color"], sep.inputs[0])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    if normal_tex:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img(normal_tex, "Non-Color")
        t.location = (x, -300)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nm.location = (x + 250, -300)
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if emission:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = 1.0
    if alpha_tex:
        
        try:
            m.surface_render_method = "DITHERED"
        except Exception:
            pass
    m.use_backface_culling = not double
    return m


def look_at(ob, target):
    d = mathutils.Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def studio(scene=None, strength=1.0, floor=False, bg=(0.02, 0.02, 0.022)):
    """三点布光 + 柔和环境，用于缩略图与检查渲染。"""
    scene = scene or bpy.context.scene
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bgn = world.node_tree.nodes["Background"]
    bgn.inputs[0].default_value = (*bg, 1)
    bgn.inputs[1].default_value = 1.0
    lights = []

    def area(name, loc, size, energy, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.energy = energy * strength
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        link(lo)
        lights.append(lo)
        return lo

    return area, lights


def camera(loc, target, lens=85, name="Cam"):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    co = bpy.data.objects.new(name, cd)
    co.location = loc
    link(co)
    look_at(co, target)
    bpy.context.scene.camera = co
    return co


def render_setup(res=(900, 900), samples=96, transparent=False):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    dev = enable_gpu()
    sc.cycles.device = "GPU" if dev != "CPU" else "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.film_transparent = transparent
    for vt in ("Khronos PBR Neutral", "Standard"):
        try:
            sc.view_settings.view_transform = vt
            print("view transform:", vt)
            break
        except TypeError:
            pass
    sc.render.image_settings.file_format = "PNG"
    return dev


def render(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def export_glb(path, objects):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_image_format="WEBP",
        export_image_quality=86,
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_materials="EXPORT",
    )


def np_mesh(name, verts, faces, uvs=None, smooth=True, parent=None):
    """numpy 数组直接建网格（四边或三角面，逐顶点 UV）。"""
    faces = np.asarray(faces, np.int32)
    k = faces.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32) * k)
    me.update(calc_edges=True)
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, np.float32)[faces.ravel()].ravel())
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = parent
    return ob


def head_studio():
    area, _ = studio(bg=(0.035, 0.03, 0.03))
    area("key", (-0.75, -1.1, 0.75), 0.45, 38, (1.0, 0.93, 0.84))
    area("fill", (1.2, -0.9, 0.0), 1.2, 9, (0.85, 0.9, 1.0))
    area("rimL", (-0.9, 0.9, 0.5), 0.5, 40, (1.0, 0.82, 0.6))
    area("rimR", (0.9, 0.8, 0.6), 0.5, 46, (0.75, 0.85, 1.0))
    area("top", (0, -0.2, 1.3), 0.7, 14)


def bake_ao(obs, dist, skip=("Hair_", "Feather", "Eye_")):
    """环境光遮蔽烘到顶点色（COLOR_0），网页里零成本获得缝隙阴影。"""
    sc = bpy.context.scene
    render_setup((64, 64), 24)
    if sc.world is None:
        sc.world = bpy.data.worlds.new("W")
    sc.world.light_settings.distance = dist
    hid = []
    for o in obs:
        if o.type != "MESH":
            continue
        nm = o.data.materials[0].name
        if nm.startswith(skip):
            o.hide_render = True
            hid.append(o)
    for o in obs:
        if o.type != "MESH" or o in hid or not len(o.data.vertices):
            continue
        me = o.data
        ca = me.color_attributes.new("Col", "BYTE_COLOR", "POINT")
        me.color_attributes.active_color = ca
        me.color_attributes.render_color_index = 0
        for x in bpy.context.selected_objects:
            x.select_set(False)
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
        n = len(me.vertices)
        c = np.empty(n * 4, np.float32)
        ca.data.foreach_get("color", c)
        c = c.reshape(-1, 4)
        ao = 0.22 + 0.78 * np.clip(c[:, :1], 0, 1) ** 0.9
        c = np.concatenate([ao, ao, ao, np.ones((n, 1), np.float32)], 1)
        ca.data.foreach_set("color", c.astype(np.float32).ravel())
    for o in hid:
        o.hide_render = False
