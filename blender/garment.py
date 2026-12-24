"""布料模拟：前后两片 T 形衣片缝合后套在人台上，人台从平举摆到身段，绸缎随之垂褶。

结果缓存到 build/mesh/cloth_<名>.npz（毫米）。
"""
import math
import os
import numpy as np
import bpy
import mathutils
from mathutils import Vector

import blib
from kit import spline, unit, loft, ball, tube
from pattern import body_half

SH_Z = 1512.0  # 肩线高度
SHO = np.array([172.0, 18.0, 1440.0])
UP, FO = 290.0, 262.0


def reach(sd, elbow, wrist):
    """按目标方向放置肘、腕，臂长固定。"""
    s = SHO * [sd, 1, 1]
    e = s + unit(np.asarray(elbow, float) - s) * UP
    w = e + unit(np.asarray(wrist, float) - e) * FO
    return s, e, w


# 身段。R 为角色右手（-X）
POSES = {
    "guanyu": dict(R=((-345, -120, 1235), (-150, -262, 1285)), L=((405, 20, 1215), (255, -190, 1090))),      # 右手捋髯，左手端带
    "caocao": dict(R=((-420, -80, 1300), (-600, -250, 1370)), L=((405, 20, 1215), (255, -190, 1090))),       # 右袖平抬抖袖，左手端带
    "yangguifei": dict(R=((-385, -90, 1265), (-375, -300, 1395)), L=((385, -40, 1270), (520, -215, 1180))),  # 右手执扇，左袖轻扬
    "xiangyu": dict(R=((-420, -10, 1275), (-455, -235, 1270)), L=((430, 60, 1250), (275, -120, 1110))),      # 右手持枪，左手叉腰
    "sunwukong": dict(R=((-400, -110, 1555), (-205, -215, 1765)), L=((430, 40, 1330), (520, -170, 1250))),    # 右手搭凉棚，左手执棒
}


def frame_from(a, b):
    z = unit(np.asarray(b, float) - np.asarray(a, float))
    return Vector(z).to_track_quat("Z", "Y")


def collider(name, v, f):
    fs = [tuple(int(i) for i in q) for a in f for q in a]
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(x) for x in np.asarray(v) / 1000], [], fs)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("c", "COLLISION")
    ob.collision.thickness_outer = 0.006
    ob.collision.thickness_inner = 0.1
    ob.collision.cloth_friction = 6
    ob.collision.damping = 0.6
    return ob


def capsule(L, r0, r1, n=18):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rows = []
    for t in np.linspace(-np.pi / 2, 0, 5)[:-1]:
        rows.append((r0 * math.cos(t) + 1e-3, r0 * math.sin(t)))
    for u in np.linspace(0, 1, 8):
        rows.append((r0 + (r1 - r0) * u, L * u))
    for t in np.linspace(0, np.pi / 2, 5)[1:]:
        rows.append((r1 * math.cos(t) + 1e-3, L + r1 * math.sin(t)))
    v, f, _ = loft(np.array([np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, z)], 1) for r, z in rows]), True)
    return v, f


TORSO = [(1530, 58, 60, 22), (1500, 74, 72, 22), (1478, 118, 92, 20), (1455, 172, 108, 16), (1420, 208, 122, 10), (1360, 214, 134, 2), (1260, 200, 138, 0), (1140, 182, 128, 2), (1040, 178, 124, 4), (940, 190, 136, 8), (860, 182, 134, 10), (800, 120, 100, 10)]


def torso_mesh(k=1.0, belly=0.0, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = spline(np.array(TORSO, float), 40)
    rows = []
    for z, w, d, y in P[::-1]:
        b = belly * math.exp(-((z - 1150) / 130) ** 2)
        q = 2 / 2.3
        yy = -np.cos(a)
        rows.append(np.stack([w * k * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** q, y + (d * k + b * (yy < 0)) * np.sign(yy) * np.abs(yy) ** q, np.full(n, z)], 1))
    v, f, _ = loft(np.array(rows), True, True, True)
    return v, f


def triangulate(P, h, water):
    """一片衣片的二维三角网。返回点、三角、以及哪些点在缝上。water=(右, 左) 水袖长。"""
    S, C, A, L = P["span"], P["cuff"], P["arm"], P["len"]

    def side(sx, wl):
        up = [(P["neck"], 0.0), (S + wl, 0.0)]
        cuff = [(S + wl, 0.0), (S + wl, -C)]
        r = 70
        bw = P["bw"]
        t = np.linspace(0, np.pi / 2, 8)
        arm = [(bw + r - r * math.sin(q), -(A + 22) - r + r * math.cos(q)) for q in t]
        arm = [(x, y + 0) for x, y in arm]
        under = [(S + wl, -C), (S, -C)] if wl else [(S, -C)]
        under += [(bw + 170, -(A + 26))] + arm
        ys = np.linspace(arm[-1][1], -L, 14)[1:]
        under += [(body_half(P, y), y) for y in ys]
        return up, cuff, under

    def dens(pts, h):
        p = np.array(pts, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = max(2, int(round(s[-1] / h)) + 1)
        u = np.linspace(0, s[-1], n)
        return np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)
    uR, cR, dR = side(1, water[1])
    uL, cL, dL = side(-1, water[0])
    seg = {}
    seg["shR"], seg["cuR"], seg["sdR"] = dens(uR, h), dens(cR, h), dens(dR, h)
    seg["shL"], seg["cuL"], seg["sdL"] = [dens(q, h) * [-1, 1] for q in (uL, cL, dL)]
    hem = dens([(P["hw"], -L), (0, -L - 14), (-P["hw"], -L)], h)

    def sheet(nd):
        t = np.linspace(0, np.pi, max(8, int(np.pi * (P["neck"] + nd) / 2 / h)))
        neck = np.stack([-np.cos(t) * P["neck"], -np.sin(t) * nd], 1)   # 左 → 右
        chain = [seg["shR"][:-1], seg["cuR"][:-1], seg["sdR"][:-1], hem[:-1], seg["sdL"][::-1][:-1], seg["cuL"][::-1][:-1], seg["shL"][::-1][:-1], neck[:-1]]
        tag = np.concatenate([[k] * len(c) for k, c in zip((1, 2, 1, 3, 1, 2, 1, 4), chain)])
        B = np.concatenate(chain)
        n = len(B)
        # 内部六角点阵
        x0, x1 = B[:, 0].min(), B[:, 0].max()
        ys = np.arange(-L - 20, 0, h * 0.866)
        pts = np.array([(x + (h / 2 if i % 2 else 0), y) for i, y in enumerate(ys) for x in np.arange(x0, x1, h)])
        inside = pip(pts, B)
        pts = pts[inside]
        d = np.full(len(pts), 1e9)
        Bd = B
        for i in range(0, n, 256):
            d = np.minimum(d, np.sqrt(((pts[:, None] - Bd[None, i:i + 256]) ** 2).sum(-1)).min(1))
        pts = pts[d > h * 0.62]
        V = np.vstack([B, pts])
        res = mathutils.geometry.delaunay_2d_cdt([Vector(p) for p in V], [(i, (i + 1) % n) for i in range(n)], [], 1, 1e-4)
        vo, _, fa, ov = res[0], res[1], res[2], res[3]
        V2 = np.array([tuple(v) for v in vo])
        T = np.array([f if len(f) == 3 else f[:3] for f in fa])
        tg = np.zeros(len(V2), int)
        oi = np.full(len(V2), -1)
        for i, o in enumerate(ov):
            for q in o:
                if q < n:
                    tg[i] = tag[q]
                    oi[i] = q
        return V2, T, tg, oi
    return sheet(P["neck_d"]), sheet(P["neck_b"])


def pip(p, poly):
    c = np.zeros(len(p), bool)
    a, b = poly, np.roll(poly, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        m = (y0 > p[:, 1]) != (y1 > p[:, 1])
        if m.any():
            c ^= m & (p[:, 0] < (x1 - x0) * (p[:, 1] - y0) / (y1 - y0 + 1e-12) + x0)
    return c


def simulate(name, P, pose, h=14.0, water=(0, 0), frames=84, move=40, bend=2.5, belly=0.0, k=1.0, mass=0.35, legs=True, tension=30, hold=(0, 0), extra=None):
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, frames
    sc.render.fps = 24
    # ---- 衣片
    (Vf, Tf, tf_, of), (Vb, Tb, tb, ob_) = triangulate(P, h, water)
    nf = len(Vf)
    mp = np.arange(len(Vb)) + nf
    key = {(round(x, 2), round(y, 2)): i for i, (x, y) in enumerate(Vf) if tf_[i] == 1 or (tf_[i] in (2, 3, 4))}
    for i, (x, y) in enumerate(Vb):
        kk = (round(x, 2), round(y, 2))
        if tb[i] and kk in key and (tb[i] == 1 or tf_[key[kk]] == 1):
            mp[i] = key[kk]
    keep = mp >= nf
    new = np.full(len(Vb), -1)
    new[keep] = nf + np.arange(keep.sum())
    new[~keep] = mp[~keep]
    V2 = np.vstack([Vf, Vb[keep]])
    tag = np.r_[tf_, tb[keep]]
    back = np.r_[np.zeros(nf, bool), np.ones(keep.sum(), bool)]
    T = np.vstack([Tf, new[Tb][:, ::-1]])
    seam = np.zeros(len(V2), bool)
    seam[new[~keep]] = True
    B = V2[seam]
    d = np.full(len(V2), 1e9)
    for i in range(0, len(B), 200):
        d = np.minimum(d, np.sqrt(((V2[:, None] - B[None, i:i + 200]) ** 2).sum(-1)).min(1))
    d[seam] = 0
    dep = 165 * (1 - np.exp(-d / 95)) + np.minimum(d, 10) * 0.6
    sg = np.where(back, 1, -1) * np.where(seam, 0, 1)
    X0 = np.stack([V2[:, 0], 12 + sg * dep, SH_Z + V2[:, 1] + 14], 1)
    nk = tag == 4
    nk |= seam & (np.abs(np.abs(V2[:, 0]) - P["neck"]) < 1) & (np.abs(V2[:, 1]) < 1)
    c = np.clip(V2[nk, 0] / P["neck"], -1, 1)
    X0[nk] = np.stack([c * (P["neck"] + 2), 20 + np.where(back[nk], 1, -1) * np.sqrt(np.maximum(0, 1 - c * c)) * (P["neck"] + 2), SH_Z - 4 - np.where(back[nk], -4, 1) * np.sqrt(np.maximum(0, 1 - c * c)) * 12], 1)
    cloth = blib.np_mesh("cloth", X0 / 1000, T)
    cloth.shape_key_add(name="Basis")
    rk = cloth.shape_key_add(name="rest")
    rest = np.stack([V2[:, 0], np.where(seam, 0, np.where(back, 1.0, -1.0)), V2[:, 1]], 1) / 1000
    rk.data.foreach_set("co", rest.astype(np.float32).ravel())
    rk.value = 0.0
    vg = cloth.vertex_groups.new(name="pin")
    vg.add([int(i) for i in np.where(nk)[0]], 1.0, "REPLACE")
    # ---- 人台
    v, f = torso_mesh(k, belly)
    collider("torso", v, f)
    if legs:
        for s in (1, -1):
            v, f = capsule(760, 95 * k, 70)
            o = collider(f"leg{s}", v * [1, 1, -1], [q[:, ::-1] for q in f])
            o.location = (s * 0.098, 0.01, 0.90)
    for s, side in ((1, "L"), (-1, "R")):
        s0, e1, w1 = reach(s, *POSES[pose][side])
        e0, w0 = s0 + [s * UP, 0, 0], s0 + [s * (UP + FO), 0, 0]
        parts = [collider(f"ua{s}", *capsule(UP, 60 * k, 47)), collider(f"fa{s}", *capsule(FO, 46, 33)), collider(f"ha{s}", *capsule(95, 34, 26))]
        for fr in range(1, move + 1):
            t = (fr - 1) / (move - 1)
            t = t * t * (3 - 2 * t)
            u = unit(unit(e0 - s0) * (1 - t) + unit(e1 - s0) * t)
            fo_ = unit(unit(w0 - e0) * (1 - t) + unit(w1 - e1) * t)
            e = s0 + u * UP
            w = e + fo_ * FO
            for o, a, b in zip(parts, (s0, e, w), (e, w, w + fo_ * 90)):
                o.rotation_mode = "QUATERNION"
                o.location = Vector(a / 1000)
                q = frame_from(a, b)
                if fr > 1:
                    q.make_compatible(o.rotation_quaternion)
                o.rotation_quaternion = q
                o.keyframe_insert("location", frame=fr)
                o.keyframe_insert("rotation_quaternion", frame=fr)
        # 袖口上沿牵在腕上，手臂不会从长水袖里滑脱
        if hold[0 if s < 0 else 1]:
            rx = UP + FO + 172 - 6
            sel = seam & (np.abs(V2[:, 0] * s - rx) < 30) & (V2[:, 1] > -2)
            g = cloth.vertex_groups.new(name=f"hook{s}")
            ids = [int(i) for i in np.where(sel)[0]]
            g.add(ids, 1.0, "REPLACE")
            vg.add(ids, 0.95, "REPLACE")
            hk = cloth.modifiers.new(f"hook{s}", "HOOK")
            hk.object = parts[2]
            hk.vertex_group = g.name
            sc.frame_set(1)
            bpy.context.view_layer.update()
            hk.matrix_inverse = parts[2].matrix_world.inverted() @ cloth.matrix_world
    if extra:
        extra()
    # ---- 解算
    m = cloth.modifiers.new("Cloth", "CLOTH")
    st = m.settings
    st.quality = 7
    st.mass = mass
    st.air_damping = 1.5
    st.tension_stiffness = st.compression_stiffness = tension
    st.shear_stiffness = tension * 0.35
    st.bending_model = "ANGULAR"
    st.bending_stiffness = bend
    st.tension_damping = st.compression_damping = 8
    st.shear_damping = 5
    st.bending_damping = 0.8
    st.rest_shape_key = rk
    st.vertex_group_mass = "pin"
    st.pin_stiffness = 1.0
    cs = m.collision_settings
    cs.collision_quality = 3
    cs.distance_min = 0.006
    cs.use_self_collision = True
    cs.self_distance_min = 0.005
    cs.self_friction = 3
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames
    for fr in range(1, frames + 1):
        sc.frame_set(fr)
    dg = bpy.context.evaluated_depsgraph_get()
    me = cloth.evaluated_get(dg).to_mesh()
    X = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", X)
    X = X.reshape(-1, 3) * 1000
    uv = np.stack([(V2[:, 0] + P["span"] + 20) / (2 * P["span"] + 40), (V2[:, 1] + P["len"] + 40) / (P["len"] + 80)], 1)
    water_f = (np.abs(V2[T][:, :, 0]).max(1) > P["span"] + 1) & (np.abs(V2[T][:, :, 0]).min(1) > P["span"] - 1)
    out = os.path.join(blib.ROOT, "build", "mesh", f"cloth_{name}.npz")
    np.savez_compressed(out, v=X, t=T, uv=uv, p=V2, tag=tag, back=back, seam=seam, water=water_f)
    print(f"[sim {name}] {len(X)} verts, z {X[:, 2].min():.0f}..{X[:, 2].max():.0f}, x {X[:, 0].min():.0f}..{X[:, 0].max():.0f}", flush=True)
    return X, T


def simulate_skirt(name, a, b, z, L, flare, legs, zig=0.0, n=130, m=26, frames=60):
    """腰间固定的围裙（虎皮裙）：绕腰一圈，落在抬起的腿上。"""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, frames
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.linspace(0, 1, m)[:, None]
    zz = zig * np.abs(((th * 9 / np.pi) % 2) - 1)[None]
    X = np.stack([np.sin(th) * (a + flare * t), -np.cos(th) * (b + flare * t) + 4, z - 40 * t - 0 * th], -1)
    X[..., 1] -= 0
    X[..., 2] -= (L - 40 - zz) * t * 0.35
    R = np.stack([np.sin(th) * (a + flare * t), -np.cos(th) * (b + flare * t) + 4, z - (L - zz) * t], -1)
    idx = np.arange(n * m).reshape(m, n)
    q = np.stack([idx[:-1], np.roll(idx, -1, 1)[:-1], np.roll(idx, -1, 1)[1:], idx[1:]], -1).reshape(-1, 4)[:, ::-1]
    ob = blib.np_mesh("skirt", R.reshape(-1, 3) / 1000, q)
    vg = ob.vertex_groups.new(name="pin")
    vg.add([int(i) for i in idx[0]], 1.0, "REPLACE")
    v, f = torso_mesh(0.9)
    collider("torso", v, f)
    for i, (p, k, an) in enumerate(legs):
        for j, (u, w, r0, r1) in enumerate(((p, k, 88, 62), (k, an, 62, 46))):
            u, w = np.asarray(u, float), np.asarray(w, float)
            o = collider(f"lg{i}{j}", *capsule(np.linalg.norm(w - u), r0, r1))
            o.rotation_mode = "QUATERNION"
            q_ = frame_from(u, w)
            # 从下垂摆到抬腿姿态
            o.location = Vector(u / 1000)
            if j == 0:
                o.rotation_quaternion = frame_from(u, u + [0, 0, -100])
                o.keyframe_insert("rotation_quaternion", frame=1)
                o.rotation_quaternion = q_
                o.keyframe_insert("rotation_quaternion", frame=25)
            else:
                o.rotation_quaternion = q_
                o.location = Vector((w + [0, 0, -3000]) / 1000)
                o.keyframe_insert("location", frame=24)
                o.location = Vector(u / 1000)
                o.keyframe_insert("location", frame=26)
    md = ob.modifiers.new("Cloth", "CLOTH")
    st = md.settings
    st.quality, st.mass, st.air_damping = 7, 0.3, 1.5
    st.tension_stiffness = st.compression_stiffness = 25
    st.bending_model = "ANGULAR"
    st.bending_stiffness = 3
    st.vertex_group_mass = "pin"
    md.collision_settings.distance_min = 0.006
    md.collision_settings.use_self_collision = True
    md.point_cache.frame_start, md.point_cache.frame_end = 1, frames
    for fr in range(1, frames + 1):
        sc.frame_set(fr)
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(m, n, 3) * 1000
    np.savez_compressed(os.path.join(blib.ROOT, "build", "mesh", f"cloth_{name}.npz"), grid=V)
    print(f"[sim {name}] z {V[..., 2].min():.0f}", flush=True)
    return V.reshape(-1, 3), q
