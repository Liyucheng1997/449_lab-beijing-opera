"""角色头像：雕刻头部 + 眼球 + 水纱 + 盔头 + 髯口 + 胸像领口。"""
import math
import os
import numpy as np
import bpy
import mathutils
from mathutils.bvhtree import BVHTree

import blib
import mats
import hair
from kit import MB, DEG, unit, spline, tube, ring, ball, loft, basis, tf
from ornament import Bin, pearls, cui_flower, cabochon, tassel
from headgear import HG
from face_params import CHAR, R_UV, TEX_S, TEX_Z0


def empty(name, parent=None):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = parent
    return e


class Shell:
    """在真实头部表面取样（毫米）。theta 自头顶向下，phi 自正前方。"""

    def __init__(self, ob, c=(0, 13, 0)):
        self.b = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
        self.c = mathutils.Vector(c) / 1000

    def surf(self, th, ph, off=0.0):
        d = mathutils.Vector((math.sin(th) * math.sin(ph), -math.sin(th) * math.cos(ph), math.cos(th)))
        p, n, _, _ = self.b.ray_cast(self.c + d * 0.4, -d, 0.6)
        if p is None:
            p, n = self.c + d * 0.09, d
        n = np.array(n)
        return np.array(p) * 1000 + n * off, n


def face(cid, root):
    d = np.load(os.path.join(blib.ROOT, "build", "mesh", f"head_{cid}.npz"))
    ob = blib.np_mesh("Face", d["v"], d["q"], parent=root)
    bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new("dec", "DECIMATE")
    m.ratio = 0.075
    m.use_symmetry = True
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier=m.name)
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) * 1000
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    pt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", pt)
    fi = np.repeat(np.arange(len(pt)), pt)
    phi = np.arctan2(co[:, 0], -co[:, 1])[vi]
    cx = np.bincount(fi, co[vi, 0]) / pt
    # 脑后接缝：整片面统一归到同一侧，避免贴图被横穿
    sgn = np.sign(cx)[fi]
    phi = np.where((np.abs(phi) > 2.2) & (np.sign(phi) != sgn), sgn * np.pi, phi)
    u = np.clip(phi * R_UV / TEX_S + 0.5, 0.002, 0.998)
    v = np.clip((co[vi, 2] - TEX_Z0) / TEX_S, 0.002, 0.998)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.stack([u, v], 1).astype(np.float32).ravel())
    me.shade_smooth()
    me.materials.clear()
    me.materials.append(mats.get(f"face_{cid}"))
    return ob


def eyes(cid, root):
    p = CHAR[cid]
    mb = MB()
    r = p["eye_r"]
    for s in (1, -1):
        v, f, uv = ball((0, 0, 0), r, 36, 24)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
        # 角膜微凸；视线略向内收、微抬
        k = np.clip((-v[:, 1] / r - 0.80) / 0.2, 0, 1)
        v = v * (1 + 0.05 * k * k * (3 - 2 * k))[:, None]
        uv = np.stack([0.5 + v[:, 0] / (2.1 * r), 0.5 + v[:, 2] / (2.1 * r)], 1)
        a = -s * 1.5 * DEG
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        mb.add(v @ R.T + [p["eye"][0] * s, p["eye"][1], p["eye"][2] + 0.6], f, uv)
    return mb.obj("Eyes", mats.get("eye_gold" if cid == "sunwukong" else "eye_brown"), root)


def wangzi(sh, b):
    """水纱网子：勒在额际，露出盔檐一线黑。"""
    ph = np.linspace(-np.pi, np.pi, 120, endpoint=False)
    tab = np.array([(0, 53), (25, 54), (50, 60), (75, 74), (95, 82), (120, 110), (150, 134), (180, 142)], float) * DEG
    lim = np.interp(np.abs(ph), tab[:, 0], tab[:, 1])
    R = np.array([[sh.surf(max(0.02, l * t), p, 1.5)[0] for p, l in zip(ph, lim)] for t in np.linspace(0.02, 1, 26)])
    b["wangzi"].add(*(lambda q: (q[0], [f[:, ::-1] for f in q[1]], q[2]))(loft(R, True)))
    b["wangzi"].add(*ring(R[-1], 1.3, 6))


CLOTH = dict(guanyu="green", baozheng="black", caocao="red", zhangfei="black", douerdun="blue", sunwukong="yellow", xiangyu="black", yangguifei="yellow")


def bust(cid, b):
    """胸像：白护领 + 圆领锦袍肩部，底边收进金圈。"""
    col = f"brocade_{CLOTH[cid]}"
    fem = cid == "yangguifei"
    k = 0.86 if fem else 1.0
    neck = CHAR[cid]["neck"]
    n = 160
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)  # 0 正前
    prof = [(-176, neck + 7, neck + 9, 20, 2.0), (-184, neck + 12, neck + 13, 20, 2.0), (-194, 92 * k, 76 * k, 20, 2.05), (-206, 128 * k, 90 * k, 18, 2.15), (-222, 164 * k, 102 * k, 14, 2.3),
            (-246, 192 * k, 114 * k, 10, 2.4), (-280, 208 * k, 124 * k, 5, 2.4), (-318, 214 * k, 130 * k, 2, 2.4), (-352, 215 * k, 133 * k, 0, 2.4), (-372, 213 * k, 133 * k, 0, 2.4)]
    P = spline(np.array(prof), 60)
    rows = []
    for z, w, d, y, pw in P:
        q = 2 / pw
        x = w * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** q
        yy = y - d * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** q
        t = np.clip((-190 - z) / 120, 0, 1)
        fo = t * (5.0 * np.sin(a * 13 + z * 0.010) + 3.2 * np.sin(a * 21 + 1.3 - z * 0.016) + 2.0 * np.sin(a * 5 + 0.7))
        rr = np.hypot(x, yy - y) + 1e-6
        rows.append(np.stack([x + x / rr * fo, yy + (yy - y) / rr * fo, np.full(n, z)], 1))
    R = np.array(rows)
    v, f, uv = loft(R, True, us=20, vs=6)
    b[col].add(v, [q[:, ::-1] for q in f], uv)
    ncol = R[6]
    b["gold"].add(*ring(R[5], 2.2, 8))
    b["gold"].add(*ring(R[13], 1.6, 6))
    pearls(b, np.vstack([(R[9]), R[9][:1]]) + [0, 0, 1.2], 1.9, 5.5)
    b["gold"].add(*ring(R[-1], 5.0, 10))
    b["gold"].add(*ring(R[-6], 1.6, 6))
    # 护领：三层交叠的白领，右衽
    for j, (w0, dz, m) in enumerate(((neck + 5.5, 0, "satin_white"), (neck + 9.5, -9, "satin_white"))):
        rows = []
        for u in np.linspace(-1, 1, 7):
            aa = np.linspace(-np.pi * 1.0, np.pi * 1.0, 90)
            z = -166 + dz + 13 * u - 26 * np.exp(-(aa / 0.62) ** 2) * (1.0 + 0.1 * j) + 12 * (1 - np.cos(aa)) * 0.5
            rr = w0 + 2.4 * (1 - u * u) + (1 - u) * 3.4 + 2.0 * (aa > 0) * np.exp(-(aa / 0.5) ** 2)
            rows.append(np.stack([np.sin(aa) * rr, 20 - np.cos(aa) * (rr + 1), z], 1))
        b[m].add(*loft(np.array(rows), False, us=6, vs=1))
    if fem:  # 云肩：四合如意，珠边流苏
        yunjian(b, R, a, P)


def yunjian(b, R, a, P):
    from hair import cards
    c = np.array([0, 16, 0.0])
    lob = 0.5 + 0.5 * np.cos(a * 8)
    end = 24 + 9 * lob ** 0.7
    rows = []
    for t in np.linspace(0, 1, 22):
        i = 5 + (end - 5) * t
        i0 = np.floor(i).astype(int)
        fr = (i - i0)[:, None]
        k = np.arange(len(a))
        p = R[i0, k] * (1 - fr) + R[i0 + 1, k] * fr
        o = unit((p - c) * [1, 1, 0] + [0, 0, 60])
        rows.append(p + o * (3.0 + 2.2 * t))
    Y = np.array(rows)
    v, f, uv = loft(Y, True, us=1, vs=1)
    uv[:, 1] = 1 - uv[:, 1]
    b["yunjian"].add(v, [q[:, ::-1] for q in f], uv)
    b["gold"].add(*ring(Y[-1], 1.6, 6))
    pearls(b, np.vstack([Y[-1], Y[-1][:1]]) + [0, 0, 1.8], 1.7, 4.4)
    q = np.vstack([Y[-1], Y[-1][:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    m = int(s[-1] / 2.0)
    o = np.stack([np.interp(np.linspace(0, s[-1], m), s, q[:, j]) for j in range(3)], 1)
    t = np.linspace(0, 1, 6)[None, :, None]
    out = unit((o - c) * [1, 1, 0])
    PP = o[:, None] + out[:, None] * 5 * t + np.array([0, 0, -44.0]) * t + b.rs.randn(m, 1, 3) * 1.5 * t
    cards(b["hair_redtassel"], PP, 3.4, out, b.rs, taper=0.8)


def monkey_fur(sh, b):
    """悟空：沿脸框一圈金毛，鬓角外翻。"""
    rs = b.rs
    for w, n in ((6, 420), (3.5, 620)):
        s = rs.choice([-1, 1], n)
        th = rs.uniform(66, 148, n) * DEG
        edge = np.interp(th / DEG, [60, 85, 105, 125, 150], [0.98, 1.02, 0.98, 0.80, 0.30])
        ph = edge + rs.uniform(0, 0.62, n)
        o, d = [], []
        for a, p, sd in zip(th, ph, s):
            q, nr = sh.surf(a, sd * p, 0.0)
            o.append(q)
            d.append(unit(nr * 0.65 + np.array([sd * 0.55, 0.35, -0.10 + 0.5 * math.cos(a)])))
        o, d = np.array(o), np.array(d)
        L = rs.uniform(15, 34, n)[:, None, None]
        t = np.linspace(0, 1, 6)[None, :, None]
        P = o[:, None] + d[:, None] * L * t + np.array([0, 5, -9.0]) * t ** 2
        hair.cards(b["hair_gold"], P, w, unit(d + [0, -0.4, 0.2]), rs, taper=0.2)


CHARS = dict(guanyu=("wu", "black", None), baozheng=("man", "black", None), caocao=("san", "black", None), zhangfei=("zha", "black", "black"),
             douerdun=("zha", "red", "red"), sunwukong=(None, None, None), xiangyu=("man", "black", None), yangguifei=(None, None, None))


class M:
    """材质入口：云肩等绣片走 cloth。"""
    @staticmethod
    def get(k):
        return mats.cloth(k) if k == "yunjian" else mats.get(k)


def build(cid):
    root = empty(f"Head_{cid}")
    fo = face(cid, root)
    eyes(cid, root)
    sh = Shell(fo)
    seed = sum(map(ord, cid))
    b = Bin(seed)
    wangzi(sh, b)
    if cid == "sunwukong":
        monkey_fur(sh, b)
    if cid == "yangguifei":
        import headgear
        headgear.pianzi(b, sh)
    b.flush("Base", root, M)
    style, col, ears = CHARS[cid]
    if style:
        g = empty("Beard", root)
        b = Bin(seed + 1)
        hair.beard(b, style, col)
        if ears:
            hair.ear_tufts(b, ears)
        b.flush("Beard", g, M)
    g = empty("Headgear", root)
    b = Bin(seed + 2)
    HG[cid](b, sh)
    b.flush("Headgear", g, M)
    g = empty("Bust", root)
    b = Bin(seed + 3)
    bust(cid, b)
    b.flush("Bust", g, M)
    return root


def all_objects(root):
    return [root] + list(root.children_recursive)
