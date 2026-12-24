"""五套戏服：读取布料模拟结果，配玉带、云肩、靠、兵器、靴、手，摆出身段。毫米制，正面 -Y。"""
import math
import os
import numpy as np

WK_LEGS = [((-92, 4, 915), (-108, -30, 505), (-100, 14, 95)), ((92, 4, 915), (152, -372, 880), (120, -262, 465))]


def _lazy():
    global bpy, blib, mats, hair, K, O, GP, UPAT, BVHTree
    import bpy
    import blib
    import mats
    import hair
    import kit as K
    import ornament as O
    import garment as GP
    from mathutils.bvhtree import BVHTree


HEAD_Z = 1700.0
CLOTHS = {"mang_green", "mang_red", "nvmang", "houyi", "tiger", "kao", "kao_panel", "kao_belly", "kao_flag", "yunjian", "skirt", "fan"}


class M:
    @staticmethod
    def get(k):
        return mats.cloth(k) if k in CLOTHS else mats.get(k)


def load(name):
    return np.load(os.path.join(blib.ROOT, "build", "mesh", f"cloth_{name}.npz"))


def cloth_obj(name, mat, root, objname="Robe", water_mat="silk_white", uvf=None, sub=1, post=None):
    d = dict(load(name))
    if post:
        d["v"] = post(d)
    v, t, uv, wf = d["v"], d["t"], d["uv"], d["water"]
    if uvf:
        uv = uvf(d)
    out = []
    for nm, sel, m in ((objname, ~wf, mat), ("Shuixiu", wf, water_mat)):
        if not sel.any():
            continue
        tt = t[sel]
        used = np.unique(tt)
        mp = np.full(len(v), -1)
        mp[used] = np.arange(len(used))
        ob = blib.np_mesh(nm, v[used] / 1000, mp[tt], uv[used], parent=root)
        ob.data.materials.append(M.get(m))
        if sub:
            s = ob.modifiers.new("s", "SUBSURF")
            s.levels = s.render_levels = sub
            s.boundary_smooth = "PRESERVE_CORNERS"
            s.uv_smooth = "NONE"
        out.append(ob)
    return out, d


def cinch(d):
    """束腰：衣身自胸下逐渐收进鸾带。"""
    v = d["v"].astype(float).copy()
    body = np.abs(d["p"][:, 0]) < 330
    z = v[:, 2]
    k = np.clip((1150 - z) / 130, 0, 1)
    k = k * k * (3 - 2 * k) * body
    a = np.arctan2(v[:, 0], -(v[:, 1] - 5))
    r = np.hypot(v[:, 0], v[:, 1] - 5)
    lim = 1 / np.sqrt((np.sin(a) / 178) ** 2 + (np.cos(a) / 136) ** 2)
    f = lim + 0.10 * (r - r.mean() * 0 - lim)          # 收进去仍留一点褶
    rn = r * (1 - k) + np.minimum(r, f) * k
    s = rn / np.maximum(r, 1)
    v[:, 0] *= s
    v[:, 1] = 5 + (v[:, 1] - 5) * s
    return v


def loops(d, tag):
    """衣片开口（下摆、袖口）的有序边界点。"""
    t = d["t"]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    k = np.sort(e, 1)
    _, i, c = np.unique(k, axis=0, return_index=True, return_counts=True)
    b = e[i[c == 1]]
    nx = {}
    for x, y in b:
        nx.setdefault(int(x), []).append(int(y))
    tg = d["tag"]
    seen, out = set(), []
    for s in list(nx):
        if s in seen:
            continue
        L, c = [s], s
        seen.add(s)
        while True:
            n = [q for q in nx.get(c, []) if q not in seen]
            if not n:
                break
            c = n[0]
            seen.add(c)
            L.append(c)
        if len(L) > 12 and np.mean(tg[L] == tag) > 0.5:
            out.append(d["v"][L])
    return out


def piping(b, d, tags=((3, 3.4), (2, 3.0)), col="gold"):
    for tg, r in tags:
        for L in loops(d, tg):
            p = K.spline(L, max(60, len(L) * 2), True)
            for _ in range(3):
                p = (np.roll(p, 1, 0) + p * 2 + np.roll(p, -1, 0)) / 4
            b[col].add(*tube_closed(p, r))


def tube_closed(p, r, seg=6):
    T = K.unit(np.roll(p, -1, 0) - np.roll(p, 1, 0))
    N = np.zeros_like(p)
    n = K.unit(np.cross(T[0], (0.1, 0.2, 1)))
    for i in range(len(p)):
        n = K.unit(n - T[i] * (n @ T[i]))
        N[i] = n
    B = np.cross(T, N)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R = p[:, None] + r * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    return K.loft(np.concatenate([R, R[:1]]), True)


class Hug:
    """对成形衣料做射线取样：腰带、云肩都贴着衣服走。"""

    def __init__(self, d):
        self.t = BVHTree.FromPolygons([tuple(x) for x in d["v"].astype(float)], [tuple(int(i) for i in f) for f in d["t"]])

    def radial(self, z, ang, c=(0, 5), far=420, default=170, cap=None):
        o = np.array([c[0] + math.sin(ang) * far, c[1] - math.cos(ang) * far, z])
        dr = np.array([-math.sin(ang), math.cos(ang), 0])
        best = None
        p, n, i, dist = self.t.ray_cast(o.tolist(), dr.tolist(), far)
        while p is not None:
            r = far - np.linalg.norm(np.array(p) - o)
            if cap is None or r < cap:
                best = r
                break
            q = np.array(p) + dr * 2
            p, n, i, dist = self.t.ray_cast(q.tolist(), dr.tolist(), far)
        return default if best is None else best

    def down(self, x, y, z0=1700):
        p, n, i, dist = self.t.ray_cast((float(x), float(y), z0), (0, 0, -1), 900)
        return None if p is None else p[2]


def smooth_ring(r, k):
    for _ in range(k):
        r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    return r


def yudai(b, hug, z, gap=10, drop=36, h=40, cap=290, base="lacquer_red", stone="jade", n=128, plaques=11, sm=14):
    """玉带：硬挺的环形宽带，前低后高，金框嵌玉。"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zz = z - drop * np.cos(a)
    r = np.array([max(hug.radial(w + e, q, cap=cap) for e in (-18, 0, 18)) for q, w in zip(a, zz)])
    r = np.maximum(r, smooth_ring(r, sm)) + gap
    r = smooth_ring(r, sm)
    pos = lambda q, dr=0.0, dz=0.0: np.stack([np.sin(q) * (np.interp(q, a, r, period=2 * np.pi) + dr), 5 - np.cos(q) * (np.interp(q, a, r, period=2 * np.pi) + dr), np.interp(q, a, zz, period=2 * np.pi) + dz], -1)
    prof = [(-5, -h / 2), (5, -h / 2), (7, 0), (5, h / 2), (-5, h / 2)]
    R = np.stack([pos(a, dr, dz) for dr, dz in prof], 1)
    v, f, uv = K.loft(np.concatenate([R, R[:1]]), True)
    b[base].add(v, [q[:, ::-1] for q in f], uv)
    for dz in (-h / 2, h / 2):
        b["gold"].add(*tube_closed(pos(a, 4, dz), 2.6))
    for i, q in enumerate(np.linspace(-1.9, 1.9, plaques)):
        c = pos(np.array([q % (2 * np.pi)]), 7.5)[0]
        nn = np.array([math.sin(q), -math.cos(q), 0.0])
        MM = K.basis(nn, at=c)
        w = 17 if i % 2 == 0 else 11
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        pl = np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.5 * w, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.5 * 14], 1)
        P = lambda p: K.tf(p, MM)
        b["gold"].add(*K.pillow(pl * 1.16, 2.6, P, 0.9, 0.05))
        b[stone if i % 2 == 0 else "ruby"].add(*K.pillow(pl * 0.92, 5.5, P, 0.8, 0.2))
        b["gold"].add(*K.rim(pl, 0.9, P, 3.0))
    return pos


def collar(b, neck=56, lift=0.0, fem=False):
    """白护领（交领，右衽）。"""
    for j, (w0, dz) in enumerate(((neck + 5, 4), (neck + 10, -6))):
        rows = []
        for u in np.linspace(-1, 1, 7):
            a = np.linspace(-np.pi, np.pi, 90)
            z = HEAD_Z - 170 + dz + lift + 15 * u - 27 * np.exp(-(a / 0.62) ** 2) + 6 * (1 - np.cos(a))
            r = w0 + 2.4 * (1 - u * u) + (1 - u) * 3.6 + 2.0 * (a > 0) * np.exp(-(a / 0.5) ** 2)
            rows.append(np.stack([np.sin(a) * r, 20 - np.cos(a) * (r + 1), z], 1))
        b["satin_white"].add(*K.loft(np.array(rows), False, us=6, vs=1))


def hand(b, pose, sd, side, fmat, palm, s=1.0, twist=0.0, mat="skin", back=6.0):
    """把手接到腕上。palm: 掌心朝向的参考方向。返回 局部→世界 变换。"""
    _, e, w = GP.reach(sd, *GP.POSES[pose][side])
    z = K.unit(w - e)
    if fmat is not None:
        z = K.unit(z + np.asarray(fmat, float))
    y = -K.unit(np.asarray(palm, float) - z * (np.asarray(palm, float) @ z))
    x = np.cross(y, z)
    A = np.eye(4)
    A[:3, 0], A[:3, 1], A[:3, 2] = x * s, y * s, z * s
    A[:3, 3] = w - z * back
    return A


def add_hand(b, name, A, flip, mat="skin"):
    d = np.load(os.path.join(blib.ROOT, "build", "mesh", f"hand_{name}.npz"))
    v = d["v"] * 1000 * [(-1 if flip else 1), 1, 1]
    q = d["q"][:, ::-1] if flip else d["q"]
    # 手是右手系左右镜像：A 的 x 轴由掌心与指向推出，flip 控制拇指在哪一侧
    b[mat].add(K.tf(v, A), q)


def fold_cuff(b, w, ax, r=46, n=4, col="silk_white", drop=60):
    """折起的水袖：几层白绸叠在腕上，尾端自然垂下。"""
    ax = K.unit(ax)
    MM = K.basis(ax, at=w)
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rs = b.rs
    for k in range(n):
        rows = []
        ph = rs.uniform(0, 6.28, 3)
        for u in np.linspace(0, 1, 12):
            rr = r + 7 * k + 12 * math.sin(u * np.pi) + 3 * np.sin(a * 5 + ph[0]) + 2 * np.sin(a * 9 + ph[1] + u * 2)
            zz = -14 * k + 26 * u - 12
            p = np.stack([np.cos(a) * rr, np.sin(a) * rr, zz + 3 * np.sin(a * 3 + ph[2])], 1)
            q = K.tf(p, MM)
            sag = np.clip(-(q[:, 2] - w[2]) / rr, 0, 1) ** 2
            q[:, 2] -= sag * (drop * (0.5 + 0.35 * k) * (0.6 + 0.4 * math.sin(u * np.pi)))
            rows.append(q)
        v, f, uv = K.loft(np.array(rows), True, us=3, vs=1)
        b[col].add(v, f, uv)


def boots(b, feet, sole=62, thin=False):
    """厚底靴：白粉底、黑缎帮、云头纹。feet: [(x, y, 朝向角)]"""
    for x0, y0, yaw in feet:
        c, s = math.cos(yaw), math.sin(yaw)
        W = lambda p: np.asarray(p) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x0, y0, 0]
        t = np.linspace(0, 2 * np.pi, 56, endpoint=False)

        def rr(w, l0, l1, z, tip=0.0):
            cx, sy = np.cos(t), np.sin(t)
            y = np.where(sy < 0, sy * l0, sy * l1)
            wd = w * (1 - 0.12 * np.clip(-sy, 0, 1))
            return np.stack([np.sign(cx) * np.abs(cx) ** 0.8 * wd, y, z + tip * np.clip(-sy, 0, 1) ** 3], 1)
        if thin:
            S = [rr(37, 128, 78, 0), rr(41, 134, 82, 6), rr(41, 134, 82, 14)]
            sole_h = 14
        else:
            S = [rr(39, 120, 74, 0, 12), rr(43, 130, 80, 5, 9), rr(46, 138, 84, sole * 0.6, 5), rr(47, 140, 85, sole, 3)]
            sole_h = sole
        b["sole" if not thin else "satin_red"].add(*K.loft(W(np.array(S)), True, True, True))
        U = [rr(44, 136, 82, sole_h, 3), rr(45, 133, 82, sole_h + 22, 5), rr(43, 104, 80, sole_h + 48), rr(41, 66, 76, sole_h + 74), rr(43, 46, 68, sole_h + 110), rr(50, 50, 62, sole_h + 190), rr(58, 58, 60, sole_h + 300)]
        P = np.array(U)
        R = np.stack([K.spline(P[:, j], 30) for j in range(P.shape[1])], 1)
        b["satin_black"].add(*K.loft(W(R), True, us=8, vs=4))
        for q in (0, -1):
            b["gold"].add(*tube_closed(W(R[q]), 2.0))
        for sd in (1, -1):
            pl = lambda p, sd=sd: W(np.stack([sd * (43.5 + p[:, 2] - 0.0012 * p[:, 0] ** 2), p[:, 0] - 26, sole_h + 34 + p[:, 1]], 1))
            for ln in (K.coil((-26, 0), 0.7, 60, 7.5), K.coil((26, 0), 2.4, 60, -7.5), np.array([(-40, -8), (0, -12), (40, -8)], float)):
                b["gold"].add(*K.tube(pl(K.T3(K.spline(ln, 30), 1.5)), 1.4, 5))


def limb(b, mat, a, k, c, r, wr=3.0, seed=0, n=60, us=5, vs=8, bag=0.0):
    """彩裤：沿腿骨的布管，关节处起皱。"""
    rs = np.random.RandomState(seed)
    p = K.spline([a, (np.asarray(a) * 0.35 + np.asarray(k) * 0.65), k, (np.asarray(k) * 0.6 + np.asarray(c) * 0.4), c], n)
    t = np.linspace(0, 1, n)
    rad = np.interp(t, np.linspace(0, 1, len(r)), r)
    T, N, B = K.frames(p, (1, 0, 0))
    an = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    kn = np.exp(-((t - 0.5) / 0.09) ** 2)
    R = []
    for i in range(n):
        w = wr * (0.5 + 2.2 * kn[i]) * (np.sin(t[i] * 60 + 2.0 * np.sin(an + 1)) * 0.6 + np.sin(t[i] * 37 - 1.6 * np.sin(an * 2)) * 0.4) + 1.6 * np.sin(an * 7 + t[i] * 5)
        rr = rad[i] + w
        q = p[i] + np.cos(an)[:, None] * N[i] * rr[:, None] + np.sin(an)[:, None] * B[i] * rr[:, None]
        q[:, 2] -= bag * np.clip(-(np.sin(an) * B[i][2] + np.cos(an) * N[i][2]), 0, 1) * math.sin(np.pi * t[i])
        R.append(q)
    b[mat].add(*K.loft(np.array(R), True, us=us, vs=vs))
    return p, rad


def fringe(b, path, L, col, w=3.2, dens=1.8, out=None):
    p = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    m = int(s[-1] / dens)
    x = np.linspace(0, s[-1], m)
    o = np.stack([np.interp(x, s, p[:, j]) for j in range(3)], 1)
    t = np.linspace(0, 1, 5)[None, :, None]
    P = o[:, None] + np.array([0, 0, -1.0]) * L * b.rs.uniform(0.92, 1, (m, 1, 1)) * t + b.rs.randn(m, 1, 3) * 1.6 * t
    nr = K.unit((o - [0, 5, 0]) * [1, 1, 0]) if out is None else np.broadcast_to(np.asarray(out, float), o.shape)
    hair.cards(b[f"hair_{col}"], P, w, nr, b.rs, taper=0.85)


def panel(b, mat, S, nu=26, nv=40, th=2.5, edge="gold", fr=None, fr_L=36, flip=False):
    """S(u,v)->点，u 横 v 竖(0 上 1 下)。带厚度、金边、流苏。"""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    P = S(u, v)
    e = 1e-3
    n = K.unit(np.cross(S(np.clip(u + e, 0, 1), v) - S(np.clip(u - e, 0, 1), v), S(u, np.clip(v - e, 0, 1)) - S(u, np.clip(v + e, 0, 1))))
    if flip:
        n = -n
    uv = np.stack([u, 1 - v], -1).reshape(-1, 2)
    a = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
    q = np.stack([a, a + nu, a + nu + 1, a + 1], 1)
    F, G = P + n * th / 2, P - n * th / 2
    b[mat].add(F.reshape(-1, 3), q if not flip else q[:, ::-1], uv)
    b["satin_red"].add(G.reshape(-1, 3), q[:, ::-1] if not flip else q, uv)
    bd = np.concatenate([P[0], P[1:, -1], P[-1, ::-1][1:], P[::-1, 0][1:-1]])
    if edge:
        b[edge].add(*tube_closed(bd, th * 0.95))
    if fr:
        fringe(b, P[-1], fr_L, fr, out=n[-1].mean(0))
    return P, n


def socket(root, yaw=0.0, pitch=0.0, roll=0.0, at=(0, 0, 0)):
    e = bpy.data.objects.new("HeadSocket", None)
    bpy.context.scene.collection.objects.link(e)
    e.location = (at[0] / 1000, at[1] / 1000, (HEAD_Z + at[2]) / 1000)
    e.rotation_euler = (pitch, roll, yaw)
    e.parent = root
    return e


def anchor(root, key, p):
    """网页讲解标注点。"""
    e = bpy.data.objects.new(f"A_{key}", None)
    bpy.context.scene.collection.objects.link(e)
    e.location = tuple(np.asarray(p, float) / 1000)
    e.parent = root


def group(name, root):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = root
    return e


# ------------------------------------------------------------------ 兵器
def pole(b, a, c, r, mat="lacquer_red", rings=()):
    a, c = np.asarray(a, float), np.asarray(c, float)
    b[mat].add(*K.tube(np.linspace(a, c, 24), r, 16, vs=1))
    T = K.unit(c - a)
    for q, w, k in rings:
        p = a + (c - a) * q
        prof = np.array([(1.0, -w / 2), (1.25, -w / 2), (1.38, -w * 0.3), (1.16, 0), (1.38, w * 0.3), (1.25, w / 2), (1.0, w / 2)])
        MM = K.basis(T, (0, 1, 0.01), p)
        an = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        b[k].add(*K.loft(np.array([K.tf(np.stack([np.cos(an) * r * s, np.sin(an) * r * s, np.full(20, z)], 1), MM) for s, z in prof]), True))
    return T


def guandao(b, foot, lean=(0.03, 0.0, 1.0)):
    """青龙偃月刀：朱红长杆、金龙吞口、回钩大刀。"""
    d = K.unit(lean)
    foot = np.asarray(foot, float)
    P = lambda z: foot + d * z
    pole(b, P(20), P(1500), 15, "lacquer_red", ((0.02, 40, "gold"), (0.34, 26, "gold"), (0.66, 26, "gold"), (0.985, 46, "gold")))
    b["gold"].add(*K.tube(np.array([P(-20), P(24)]), [4, 13], 12))
    MM = K.basis((0, -1, 0), d, P(1500))
    out = K.spline([(-16, 20), (-30, 90), (-62, 190), (-104, 300), (-118, 420), (-92, 530), (-30, 640), (40, 700), (34, 620), (30, 540), (44, 500), (76, 470), (58, 440), (38, 430), (26, 330), (18, 200), (18, 90), (16, 20)], 120)
    c = np.array([-24, 330.0])
    for sg in (1, -1):  # 双面开刃
        inn = c + (out - c) * [0.62, 0.86]
        z0, z1 = 0.6, 6.0
        ring0, ring1 = K.T3(out, z0 * sg), K.T3(inn, z1 * sg)
        v, f, uv = K.loft(np.array([K.tf(ring0, MM), K.tf(ring1, MM)]), True)
        b["steel"].add(v, [q if sg < 0 else q[:, ::-1] for q in f], uv)
        v, f, uv = K.plate(inn, 0.4, lambda p, sg=sg: K.tf(p * [1, 1, 1] + [0, 0, z1 * sg - (0.4 if sg > 0 else 0)], MM))
        b["steel"].add(v, f, uv)
        for ln in K.vine(330, 16, 2.5, 15, 80):
            q = K.rot2(ln, math.pi / 2 + 0.13, 1, (-6, 130))
            b["gold"].add(*K.tube(K.tf(K.T3(q, (z1 + 1.0) * sg), MM), 1.8, 5))
    O.dragon(b, [P(1395) + [26, -14, 0], P(1420) + [-28, -10, 0], P(1450) + [24, -14, 0], P(1478) + [-10, -16, 0], P(1500) + [0, -8, 0]], 11, face=d, up=(0, -1, 0), legs=False, hs=1.5)
    for s in (1, -1):
        O.tassel(b, K.tf([[70, 462, 0]], MM)[0] + [0, 3 * s, -4], 170, "redtassel", 9, True, 90, w=2.6)
    return P


def spear(b, a, c):
    """霸王枪：点钢枪头、红缨、蟠龙杆。"""
    a, c = np.asarray(a, float), np.asarray(c, float)
    T = pole(b, a, c, 14, "lacquer_black", ((0.01, 40, "gold"), (0.3, 24, "gold"), (0.72, 24, "gold"), (0.99, 46, "gold")))
    MM = K.basis((0, -1, 0), T, c)
    pr = np.array([(9, 0), (13, 24), (8, 44), (22, 74), (30, 118), (22, 190), (10, 260), (0.4, 318)], float)
    p = K.spline(pr, 44)
    R = []
    for r, z in p:
        fl = np.interp(z, [40, 74], [1.0, 0.30])
        an = np.linspace(0, 2 * np.pi, 4, endpoint=False)
        e = np.stack([np.cos(an) * r, np.full(4, z), np.sin(an) * r * fl], 1)
        R.append(K.tf(e, MM))
    v, f, uv = K.loft(np.array(R), True)
    b["steel"].add(v[np.concatenate([q for q in f]).ravel()], np.arange(len(f[0]) * 4).reshape(-1, 4))
    n = 420
    rs = b.rs
    an = rs.uniform(0, 2 * np.pi, n)
    d = np.cos(an)[:, None] * MM[:3, 0] + np.sin(an)[:, None] * MM[:3, 2]
    t = np.linspace(0, 1, 12)[None, :, None]
    P = c + T * 14 + d[:, None] * (16 + rs.uniform(20, 52, n)[:, None, None] * np.sin(t * 2.0) ** 0.9) - np.array([0, 0, 1.0]) * rs.uniform(200, 290, n)[:, None, None] * t ** 1.3 + rs.randn(n, 1, 3) * 7 * t
    hair.cards(b["hair_redtassel"], P, 5.0, K.unit(d), rs)
    b["gold"].add(*K.ball(c + T * 14, 20, 16, 10, (1, 1, 0.7)))


def staff(b, a, c):
    """如意金箍棒：两端金箍錾云纹，中段乌铁盘龙。"""
    a, c = np.asarray(a, float), np.asarray(c, float)
    T = pole(b, a, c, 15.5, "lacquer_red", tuple((q, 18, "gold") for q in (0.17, 0.83)))
    L = np.linalg.norm(c - a)
    MM = K.basis(T, (0, 1, 0.01), a)
    for z0, z1 in ((-4, L * 0.15), (L * 0.85, L + 4)):
        b["gold"].add(*K.tube(np.array([a + T * z for z in np.linspace(z0, z1, 6)]), 18, 20))
        for k in range(3):
            t = np.linspace(0, 1, 90)
            q = np.stack([np.cos(t * 9.4 + k * 2.09) * 18.6, np.sin(t * 9.4 + k * 2.09) * 18.6, z0 + (z1 - z0) * t], 1)
            b["ruby" if k == 0 else "gold"].add(*K.tube(K.tf(q, MM), 1.7, 5))
        for z in (z0, z1):
            b["gold"].add(*K.ball(a + T * z, 21, 20, 12, (1, 1, 1)))
    t = np.linspace(0, 1, 90)
    q = np.stack([np.cos(t * 20) * 18, np.sin(t * 20) * 18, L * (0.24 + 0.52 * t)], 1)
    O.dragon(b, K.tf(q, MM), 5.0, up=T, legs=False, fins=False)


def fan(b, A):
    """泥金折扇：绘牡丹。A 为手部变换，扇轴在拇食指间。"""
    n = 21
    sp = 2.55
    R0, R1 = 92, 292
    W = lambda p: K.tf(np.asarray(p, float), A)
    a = np.linspace(-sp / 2, sp / 2, n * 2 - 1)
    zig = np.where(np.arange(len(a)) % 2 == 0, 3.2, -3.2)
    for sg in (1, -1):
        rows = [np.stack([np.sin(a) * r, np.cos(a) * r, zig * (r / R1) + sg * 0.5], 1) for r in np.linspace(R0, R1, 8)]
        v, f, uv = K.loft(np.array(rows), False)
        uv = np.stack([0.5 + np.sin(np.repeat(a[None], 8, 0).ravel()) * np.repeat(np.linspace(R0, R1, 8), len(a)) / 600, np.cos(np.repeat(a[None], 8, 0).ravel()) * np.repeat(np.linspace(R0, R1, 8), len(a)) / 300], 1)
        b["fan"].add(W(v), [q if sg > 0 else q[:, ::-1] for q in f], uv)
    rim = np.stack([np.sin(a) * R1, np.cos(a) * R1, zig], 1)
    b["gold"].add(*K.tube(W(rim), 1.4, 5))
    for i in range(n):
        q = a[i * 2]
        big = i in (0, n - 1)
        p = np.array([(math.sin(q) * r, math.cos(q) * r, (3.2 if not big else 4.0) * (r / R1) + (1.2 if big else 0)) for r in ((-26, 30, 100, 200, R1) if big else (-22, 30, 96))])
        b["wood" if big else "quill"].add(*K.tube(W(p), 4.2 if big else 2.4, 6, flat=0.45))
    b["gold"].add(*K.ball(W([[0, 0, 0]])[0], 5, 12, 8))
    O.tassel(b, W([[0, -26, 0]])[0] - [0, 0, 4], 120, "redtassel", 5, True, 60)


# ------------------------------------------------------------------ 蟒
def mang_set(cid, tex, neck):
    root = group(f"Costume_{cid}", None)
    b = O.Bin(5)
    _, d = cloth_obj(cid, tex, root)
    piping(b, d)
    hug = Hug(d)
    collar(b, neck)
    pos = yudai(b, hug, 1078, 12, 34, 44, 285)
    boots(b, [(-84, -2, 0.34), (86, -16, -0.12)])
    for s, y in ((-1, 0), (1, -6)):  # 开衩里露出的彩裤
        limb(b, "satin_red", (s * 92, 8, 940), (s * 88, 10, 520), (s * 84, 16 + y, 190), [96, 84, 70, 60, 52], 3.0, 5 + s)
    # 左手端带
    A = hand(b, cid, 1, "L", (-0.25, 0.3, 0.05), (-0.75, 0.55, 0.0))
    add_hand(b, "belt", A, True)
    _, e, w = GP.reach(1, *GP.POSES[cid]["L"])
    fold_cuff(b, w - K.unit(w - e) * 6, w - e, 40)
    if cid == "guanyu":
        A = hand(b, cid, -1, "R", (0.15, 0.25, 0.30), (0.25, 0.9, -0.1))
        add_hand(b, "stroke", A, False)
        _, e, w = GP.reach(-1, *GP.POSES[cid]["R"])
        fold_cuff(b, w - K.unit(w - e) * 6, w - e, 40)
        socket(root, yaw=math.radians(-7), pitch=math.radians(-1))
    else:
        socket(root, yaw=math.radians(-14), pitch=math.radians(2))
    b.flush("P", root, M)
    if cid == "guanyu":
        g = group("Weapon", root)
        b = O.Bin(9)
        guandao(b, (640, 120, 40), (0.02, 0.02, 1))
        prof = [(92, 0), (96, 8), (84, 20), (56, 28), (34, 40), (26, 70), (24, 74)]
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        b["wood"].add(*K.loft(np.array([np.stack([640 + np.cos(a) * r, 120 + np.sin(a) * r, np.full(48, z)], 1) for r, z in prof]), True, True, True))
        b["gold"].add(*tube_closed(np.stack([640 + np.cos(a) * 95, 120 + np.sin(a) * 95, np.full(48, 10.0)], 1), 2.5))
        b.flush("Weapon", g, M)
        anchor(root, "dao", (650, 100, 1850))
    c = lambda ang, z, dr=6: np.array([math.sin(ang) * (hug.radial(z, ang, cap=300) + dr), 5 - math.cos(ang) * (hug.radial(z, ang, cap=300) + dr), z])
    anchor(root, "tuanlong", c(0.35, 1190))
    anchor(root, "yudai", pos(np.array([5.9]), 12)[0])
    anchor(root, "haishui", c(-0.35, 260))
    anchor(root, "yun", c(0.55, 860))
    sh = loops(d, 2)
    wr = GP.reach(-1, *GP.POSES[cid]["R"])[2]
    anchor(root, "shuixiu", wr + np.array([-30, -30, -40]) if cid == "guanyu" else wr + np.array([20, -30, -230]))
    anchor(root, "xue", (-120, -170, 60))
    return root


# ------------------------------------------------------------------ 女蟒
def nvmang_set(cid):
    root = group(f"Costume_{cid}", None)
    b = O.Bin(6)
    _, d = cloth_obj(cid, "nvmang", root)
    piping(b, d, ((3, 3.0), (2, 2.6)))
    hug = Hug(d)
    collar(b, 41, -4)
    pos = yudai(b, hug, 1062, 10, 30, 34, 250, "lacquer_red", "jade", plaques=13)
    # 马面裙：细褶随步微摆
    n, m = 480, 60
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rows = []
    for t in np.linspace(0, 1, m):
        front = np.exp(-(np.minimum(a, 2 * np.pi - a) / 0.42) ** 4) + np.exp(-((a - np.pi) / 0.42) ** 4)
        pl = (1 - front) * (2.2 + 5.5 * t) * np.sin(a * 64)
        big = t ** 1.4 * (10 * np.sin(a * 6 + 0.6) + 6 * np.sin(a * 9 + 2.1))
        r1, r2 = 172 + 62 * t ** 1.1, 132 + 66 * t ** 1.1
        x, y = np.sin(a) * (r1 + pl + big), 6 - np.cos(a) * (r2 + pl + big)
        rows.append(np.stack([x + 16 * t ** 2, y - 10 * t ** 2, np.full(n, 1000 - 976 * t + 0 * a) - 6 * t * np.cos(a * 6)], 1))
    v, f, uv = K.loft(np.array(rows), True)
    uv = np.stack([(uv[:, 0] + 0.25) % 1.0001, 1 - uv[:, 1]], 1)
    uv = np.stack([K.loft(np.array(rows), True)[2][:, 0] + 0.25, uv[:, 1]], 1)
    b["skirt"].add(v, [q[:, ::-1] for q in f], uv)
    b["gold"].add(*tube_closed(np.array(rows)[-1], 2.6))
    for sd in (1, -1):  # 绣鞋尖
        b["satin_red"].add(*K.ball((sd * 58 + 16, -190, 22), 1, 24, 14, (32, 62, 22)))
        O.pom(b, (sd * 58 + 16, -250, 34), 15, "red", 500)
    yunjian(b, hug)
    # 右手执扇（兰花指）
    A = hand(b, cid, -1, "R", (0.55, -0.1, 0.35), (0.55, 0.35, 0.2), 0.86)
    add_hand(b, "orchid", A, False, "skin_fair")
    _, e, w = GP.reach(-1, *GP.POSES[cid]["R"])
    fold_cuff(b, w - K.unit(w - e) * 4, w - e, 36, 4, drop=90)
    tip = K.tf([[34, -52, 96]], A)[0]
    fz = K.unit([-0.16, -0.97, 0.14])
    F = K.basis(fz, (0, 0, 1), tip, spin=0.62)
    socket(root, yaw=math.radians(-12), pitch=math.radians(3), roll=math.radians(5), at=(0, 0, -4))
    b.flush("P", root, M)
    g = group("Weapon", root)
    b = O.Bin(7)
    fan(b, F)
    b.flush("Weapon", g, M)
    c = lambda ang, z, dr=6: np.array([math.sin(ang) * (hug.radial(z, ang, cap=300) + dr), 5 - math.cos(ang) * (hug.radial(z, ang, cap=300) + dr), z])
    anchor(root, "fan", F[:3, 3] + F[:3, 1] * 190)
    anchor(root, "yunjian", c(0.9, 1400, 14))
    anchor(root, "fengchuan", c(0.2, 1160))
    anchor(root, "yudai", pos(np.array([5.9]), 12)[0])
    anchor(root, "mamian", (30, -205, 330))
    wl = GP.reach(1, *GP.POSES[cid]["L"])[2]
    anchor(root, "shuixiu", wl + [10, -20, -330])
    return root


def yunjian(b, hug, r0=66, r1=248, col="yunjian"):
    """云肩：八瓣如意，落在肩上，缀珠与流苏。"""
    n, m = 192, 26
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    lob = (0.5 + 0.5 * np.cos(a * 8)) ** 0.7
    G = np.zeros((m, n, 3))
    for i, t in enumerate(np.linspace(0, 1, m)):
        r = r0 + (r1 - r0) * t + 34 * lob * t ** 3
        G[i, :, 0], G[i, :, 1] = np.sin(a) * r * 1.0, 18 - np.cos(a) * r * 0.74
    Z = np.full((m, n), np.nan)
    for i in range(m):
        for j in range(n):
            z = hug.down(G[i, j, 0], G[i, j, 1])
            if z is not None and z > 1290:
                Z[i, j] = z
    top = 1512.0
    for j in range(n):  # 悬空处按垂坠坡度外推，坡度限制保证布面平顺
        last = top
        for i in range(m):
            dr = np.linalg.norm(G[i, j, :2] - G[max(i - 1, 0), j, :2])
            lo = last - dr * 1.75
            z = Z[i, j]
            last = lo if np.isnan(z) else np.clip(z, lo, last - dr * 0.10)
            Z[i, j] = last
    for _ in range(10):
        Zs = (np.roll(Z, 1, 1) + np.roll(Z, -1, 1) + Z * 2) / 4
        Zs[1:-1] = (Zs[:-2] + Zs[2:] + 2 * Zs[1:-1]) / 4
        Z = np.maximum(Zs, Z - 0.5)
    G[..., 2] = Z + 9 + 3 * np.linspace(0, 1, m)[:, None]
    v, f, uv = K.loft(G, True, us=1, vs=1)
    uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)
    b[col].add(v, [q[:, ::-1] for q in f], uv)
    e = np.vstack([G[-1], G[-1][:1]])
    b["gold"].add(*tube_closed(G[-1], 2.0))
    O.pearls(b, e + [0, 0, 2.6], 2.1, 5.2)
    fringe(b, e, 62, "redtassel", 3.6, 1.7)
    b["gold"].add(*tube_closed(G[1], 2.2))


# ------------------------------------------------------------------ 大靠
def kao_set(cid):
    root = group(f"Costume_{cid}", None)
    b = O.Bin(8)
    tile = lambda d: d["p"] / 300.0
    _, d = cloth_obj(cid, "kao", root, "KaoBody", uvf=tile)
    piping(b, d, ((2, 4.0),))
    hug = Hug(d)
    collar(b, 57)
    R = lambda ang, z, cap=300: hug.radial(z, ang, cap=cap)
    # 彩裤、厚底靴
    for s, kx in ((-1, -125), (1, 138)):
        limb(b, "satin_red", (s * 88, 6, 930), (kx, -34 if s > 0 else -10, 520), (kx * 1.02, -20 if s > 0 else 20, 180), [104, 96, 84, 78, 64], 3.5, 3 + s)
    boots(b, [(-128, 16, 0.55), (142, -34, -0.22)])
    # 靠牌：前后各一、两侧靠腿，层层相压
    def drape_panel(c0, w0, w1, z0, z1, r0, r1, amp, tip=0.0, ph=0.0):
        def S(u, v):
            wd = w0 + (w1 - w0) * v
            r = r0 + (r1 - r0) * v ** 0.9
            an = c0 + (u - 0.5) * wd / r
            wv = amp * v * np.sin((u * 2.2 + v * 0.8) * np.pi + ph) + 5 * np.cos((u - 0.5) * np.pi)
            rr = r + wv
            z = z0 + (z1 - z0) * v - tip * v * (1 - np.abs(u * 2 - 1) ** 2)
            return np.stack([np.sin(an) * rr * 1.10, 6 - np.cos(an) * rr * 0.88, z], -1)
        return S
    for c0, w0, w1, z1, r0, r1, amp, ph in ((math.pi, 290, 380, 330, 192, 282, 12, 0.4), (1.36, 250, 350, 380, 200, 304, 10, 1.0), (-1.36, 250, 350, 380, 200, 304, 10, 2.2), (0.0, 250, 320, 330, 206, 292, 9, 0.0)):
        panel(b, "kao_panel", drape_panel(c0, w0, w1, 1010, z1, r0, r1, amp, 46, ph), fr="yellow", fr_L=58)
    # 靠肚：腹前硬挺凸出，绣虎头
    def belly(u, v):
        an = (u - 0.5) * 1.72
        r = 208 + 62 * np.sin(np.pi * np.clip(v * 0.94 + 0.05, 0, 1)) ** 0.8 * np.cos(an * 0.8)
        return np.stack([np.sin(an) * r * 1.12, 8 - np.cos(an) * r * 0.90, 1218 - 262 * v - 10 * np.cos((u - 0.5) * np.pi) * v], -1)
    panel(b, "kao_belly", belly, 40, 30, fr="redtassel", fr_L=46)
    for v0 in (0.0, 1.0):
        u = np.linspace(-0.02, 1.02, 60)
        O.pearls(b, belly(np.clip(u, 0, 1), np.full(60, v0)) + [0, -5, 0], 3.0, 7.5)
    # 护心镜与狮蛮带
    zc = 1322
    rc = R(0, zc) + 10
    MM = K.basis((0, -1, 0.12), at=(0, 5 - rc, zc))
    P = lambda p: K.tf(p, MM)
    b["gold"].add(*K.pillow(K.star_flower(76, 12, 0.10, 96), 8, P, 0.86, 0.1))
    O.cabochon(b, lambda p: P(np.asarray(p) + [0, 0, 9]), 48, stone="mirror", h=0.26, ringr=5, beads=0)
    for k in range(12):
        an = k * np.pi / 6
        b["ruby" if k % 2 else "jade"].add(*K.ball(P([[math.cos(an) * 62, math.sin(an) * 62, 9]])[0], 5.5, 12, 8))
    for s in (1, -1):
        O.dragon(b, [P([[s * 150, -40, 8]])[0], P([[s * 128, 16, 16]])[0], P([[s * 104, -14, 18]])[0], P([[s * 96, 34, 18]])[0]], 8.5, face=K.unit([-s, -0.5, 0.25]))
    a = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    r = smooth_ring(np.array([R(q, 1232, 270) for q in a]), 12) + 9
    for dz, rr, col in ((0, 9, "lacquer_red"), (12, 3, "gold"), (-12, 3, "gold")):
        b[col].add(*tube_closed(np.stack([np.sin(a) * r, 5 - np.cos(a) * r, np.full(128, 1232.0 + dz)], 1), rr))
    # 披膀：肩头两层，形如虎耳
    for s in (1, -1):
        s0, e, w = GP.reach(s, *GP.POSES[cid]["L" if s > 0 else "R"])
        ax = K.unit(e - s0)
        side = K.unit(np.cross(ax, [0, 0, 1.0])) * -s
        upv = K.unit(np.cross(side, ax)) * (1 if np.cross(side, ax)[2] > 0 else -1)
        for ly, (L, wd, r0) in enumerate(((205, 1.32, 100), (140, 1.18, 112))):
            def wing(u, v, L=L, wd=wd, r0=r0):
                an = (u - 0.5) * 2 * wd
                ln = v * (L + 42 * np.cos((u - 0.5) * np.pi) ** 0.8) - 48
                rr = r0 + 30 * v ** 1.6 + 5 * np.sin(u * 9) * v
                c = s0 + [0, 0, 8] + ax * 0
                return c + ln[..., None] * ax + np.cos(an)[..., None] * rr[..., None] * upv * 0.92 + np.sin(an)[..., None] * rr[..., None] * side
            q, nn = wing(np.array([[0.5]]), np.array([[0.5]])), None
            fl = np.dot(np.cross(wing(np.array(0.6), np.array(0.5)) - wing(np.array(0.4), np.array(0.5)), wing(np.array(0.5), np.array(0.4)) - wing(np.array(0.5), np.array(0.6))), upv) < 0
            panel(b, "kao_panel" if ly == 0 else "kao_belly", wing, 30, 20, 3, fr="yellow" if ly == 0 else "redtassel", fr_L=44, flip=fl)
        tip = s0 + upv * 112 + ax * 30
        # 肩头兽首金扣
        M2 = K.basis(K.unit(upv + [0, -0.7, 0]), at=tip + [0, -20, 10])
        O.cui_flower(b, lambda p: K.tf(p, M2), 24, "cui", 8, center="ruby")
    # 束袖
    for s in (1, -1):
        s0, e, w = GP.reach(s, *GP.POSES[cid]["L" if s > 0 else "R"])
        ax = K.unit(w - e)
        for q, rr in ((-6, 47), (-46, 52)):
            MM2 = K.basis(ax, at=w + ax * q)
            b["gold"].add(*tube_closed(K.tf(np.stack([np.cos(a) * rr, np.sin(a) * rr, 0 * a], 1), MM2), 4.2))
        MM2 = K.basis(ax, at=w - ax * 26)
        rows = [K.tf(np.stack([np.cos(a) * rr, np.sin(a) * rr, np.full(128, z)], 1), MM2) for z, rr in ((20, 47), (0, 51), (-20, 52))]
        b["brocade_red"].add(*K.loft(np.array(rows), True, us=5, vs=1))
    AL = hand(b, cid, 1, "L", (-0.35, 0.25, -0.1), (-0.3, 0.6, -0.7))
    add_hand(b, "fist", AL, True)
    AR = hand(b, cid, -1, "R", None, (0.95, 0.15, 0.0))
    add_hand(b, "grip", AR, False)
    socket(root, yaw=math.radians(-9), pitch=math.radians(-1))
    b.flush("P", root, M)
    g = group("Weapon", root)
    b = O.Bin(4)
    c = K.tf([[4, -31, 96]], AR)[0]
    dz = K.unit(AR[:3, 0] * np.sign(AR[2, 0]) * 0.25 + [0, 0, 1])
    spear(b, c - dz * (c[2] - 10) / dz[2], c + dz * 640)
    b.flush("Weapon", g, M)
    # 靠旗
    g = group("Kaoqi", root)
    b = O.Bin(3)
    kaoqi(b)
    b.flush("Kaoqi", g, M)
    anchor(root, "kaoqi", (-470, 250, 2130))
    anchor(root, "huxin", (30, 5 - rc - 30, zc))
    anchor(root, "kaodu", belly(np.array(0.62), np.array(0.5)) + [0, -12, 0])
    anchor(root, "hujian", GP.reach(1, *GP.POSES[cid]["L"])[0] + [70, -80, 60])
    anchor(root, "kaotui", (300, -130, 620))
    anchor(root, "spear", c + dz * 560)
    return root


def kaoqi(b):
    """四面靠旗：缎旗起波，旗杆缠金，绳结收束。"""
    hold = np.array([0, 186, 1330.0])
    b["lacquer_black"].add(*K.ball(hold, 1, 24, 16, (74, 34, 104)))
    b["gold"].add(*tube_closed(np.stack([np.cos(np.linspace(0, 6.283, 60, endpoint=False)) * 75, np.full(60, 188.0), 1330 + np.sin(np.linspace(0, 6.283, 60, endpoint=False)) * 105], 1), 3))
    for i, deg in enumerate((-41, -15, 15, 41)):
        g = math.radians(deg)
        d = K.unit([math.sin(g), 0.24, math.cos(g)])
        base = hold + [math.sin(g) * 40, 18, 54]
        L = 1010
        b["lacquer_red"].add(*K.tube(np.linspace(base, base + d * L, 10), 7.5, 10))
        for q in np.linspace(0.18, 0.96, 9):
            b["gold"].add(*K.ball(base + d * L * q, 9.0, 12, 8, (1, 1, 0.7)))
        tip = base + d * L
        MM = K.basis((0, -1, 0), d, tip)
        b["gold"].add(*K.pillow(K.leaf(74, 26), 6, lambda p: K.tf(p, MM)))
        O.pom(b, tip - d * 4, 25, "red", 800)
        s = 1 if deg > 0 else -1
        out = K.unit(np.array([math.cos(g), 0.0, -math.sin(g)]) * s)
        nb = K.unit(np.cross(out, d))
        nu, nv = 40, 56
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        H, Wd = 620.0, 420.0
        x = u * Wd * np.clip(v, 0.004, 1) ** 1.0
        y = v * H * 0.935 + 40 * (1 - v)
        wv = (16 * np.sin(x / 62 + v * 3 + i) + 8 * np.sin(x / 33 + v * 7 + i * 2)) * (x / Wd) ** 0.8 + 30 * (x / Wd) ** 2
        P = base + d * (L - H - 26 + y)[..., None] + out * (8 + x)[..., None] - np.array([0, 0, 1.0]) * (24 * (x / Wd) ** 2)[..., None] + np.array([0, 1.0, 0]) * wv[..., None]
        uv = np.stack([x / Wd, y / H], -1).reshape(-1, 2)
        a = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
        q = np.stack([a, a + 1, a + nu + 1, a + nu], 1)
        b["kao_flag"].add(P.reshape(-1, 3), q if s > 0 else q[:, ::-1], uv)
        b["gold"].add(*K.tube(K.spline(P[:, -1], 80), 2.6, 6))
        b["gold"].add(*K.tube(K.spline(P[-1], 60), 2.6, 6))
        # 旗尾飘带
        o = P[-1, -1]
        c = K.spline([o, o + out * 60 + [0, 24, -60], o + out * 70 + [0, 60, -190], o + out * 110 + [0, 50, -330], o + out * 96 + [0, 90, -460]], 60)
        t = np.linspace(0, 1, 60)
        W = np.stack([c + np.stack([e * 17 * np.cos(t * 5 + i), e * 17 * np.sin(t * 5 + i), 0 * t], 1) for e in np.linspace(-1, 1, 5)], 1)
        b["satin_red"].add(*K.loft(W, False))
        O.tassel(b, c[-1], 70, "yellow", 5, True, 46)


# ------------------------------------------------------------------ 猴衣
def houyi_set(cid):
    root = group(f"Costume_{cid}", None)
    b = O.Bin(12)
    _, d = cloth_obj(cid, "houyi", root, "Houyi", post=cinch)
    piping(b, d, ((2, 3.0),))
    hug = Hug(d)
    collar(b, 48)
    # 裤、绑腿、薄底靴
    for i, (h, k, an) in enumerate(WK_LEGS):
        h, k, an = map(lambda q: np.array(q, float), (h, k, an))
        limb(b, "brocade_yellow", h, k, an, [100, 92, 72, 62, 48], 3.2, i + 1, us=9, vs=12, bag=12)
        ax = K.unit(an - k)
        MM = K.basis(ax, (0, 1, 0.1), k + (an - k) * 0.40)
        L = np.linalg.norm(an - k) * 0.60
        t = np.linspace(0, 1, 90)
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        rows = [K.tf(np.stack([np.cos(a) * r, np.sin(a) * r, np.full(40, z)], 1), MM) for z, r in ((q * L, 74 - 22 * q + 2.6 * ((q * 9 + 0.0) % 1)) for q in t)]
        b["satin_black"].add(*K.loft(np.array(rows), True, us=4, vs=6))
        for q in (0.02, 0.98):
            b["gold"].add(*tube_closed(K.tf(np.stack([np.cos(a) * (75 - 22 * q), np.sin(a) * (75 - 22 * q), np.full(40, q * L)], 1), MM), 3.4))
        for z in (0.3, 0.6):
            O.pom(b, K.tf([[0, 0, z * L]], MM)[0] + K.unit(np.cross(np.cross(ax, [0, -1, 0]), ax)) * -(72 - 22 * z) * -1, 13, "red", 420)
        # 靴
        bb = O.Bin(2)
        boots(bb, [(0, 0, 0)], thin=True)
        if i == 0:
            c, s = math.cos(0.5), math.sin(0.5)
            A = np.array([[c, s, 0, an[0]], [-s, c, 0, an[1] - 6], [0, 0, 0.62, 0], [0, 0, 0, 1.0]])
            A[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1, 1, 0.62])
        else:  # 抬起的脚：绷足尖
            zz = -ax
            y = K.unit(np.array([0, 0.62, 0.78]) - zz * (np.array([0, 0.62, 0.78]) @ zz))
            x = np.cross(y, zz)
            tl = math.radians(28)
            A = np.eye(4)
            A[:3, 0], A[:3, 1], A[:3, 2] = x, y * math.cos(tl) + zz * math.sin(tl), (zz * math.cos(tl) - y * math.sin(tl)) * 0.62
            A[:3, 3] = an - A[:3, 2] * 95 - A[:3, 1] * 8
        for kk, mb in bb.b.items():
            b[kk].join(mb, A)
    # 虎皮裙（布料模拟，搭在抬起的腿上）
    G = load("tiger")["grid"].astype(float)
    m, n, _ = G.shape
    v, f, uv = K.loft(G, True)
    uv = np.stack([uv[:, 0] * 2, 1 - uv[:, 1]], 1)
    b["tiger"].add(v, [q[:, ::-1] for q in f], uv)
    O_ = K.unit((G[-1] - G.mean((0, 1))) * [1, 1, 0])
    e = np.vstack([G[-1], G[-1][:1]])
    rs = b.rs
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]
    k = 1500
    x = rs.uniform(0, s[-1], k)
    o = np.stack([np.interp(x, s, e[:, j]) for j in range(3)], 1)
    nr = K.unit((o - [0, 5, 0]) * [1, 1, 0])
    t = np.linspace(0, 1, 5)[None, :, None]
    P = o[:, None] + nr[:, None] * 6 * t + np.array([0, 0, -30.0]) * t * rs.uniform(0.6, 1.2, (k, 1, 1)) + rs.randn(k, 1, 3) * 5 * t
    hair.cards(b["hair_white"], P, 4.5, nr, rs, taper=0.2)
    # 鸾带：绣带束腰，前垂双穗
    a = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    g0 = np.array([np.hypot(*(G[2] - [0, 5, 0])[:, :2][np.argmin(np.abs(((np.arctan2(G[2][:, 0], -(G[2][:, 1] - 5)) - q + np.pi) % (2 * np.pi)) - np.pi))]) for q in a])
    r = smooth_ring(np.maximum(np.array([hug.radial(990, q, cap=260) for q in a]), g0), 10) + 8
    ringp = lambda dr, z: np.stack([np.sin(a) * (r + dr), 5 - np.cos(a) * (r + dr), np.full(128, float(z))], 1)
    b["brocade_red"].add(*(lambda q: (q[0], [f[:, ::-1] for f in q[1]], q[2]))(K.loft(np.array([ringp(0, 1022), ringp(5, 1010), ringp(5, 966), ringp(0, 954)]), True, us=20, vs=1)))
    for z in (1022, 954):
        b["gold"].add(*tube_closed(ringp(1, z), 3.2))
    kn = np.array([math.sin(-0.32) * (r[-7] + 16), 5 - math.cos(-0.32) * (r[-7] + 16), 986])
    for q, rr in (((0, 0, 0), 20), ((-26, -4, 8), 17), ((26, -4, 6), 17)):
        b["brocade_red"].add(*K.ball(kn + q, rr, 18, 12, (1.2, 0.6, 0.9)))
    for s_, L in ((-1, 430), (1, 370)):
        c = K.spline([kn, kn + [s_ * 16, -26, -70], kn + [s_ * 26 - 20, -30, -200], kn + [s_ * 34 - 30, -18, -L]], 50)
        W = np.stack([c + np.stack([e_ * 30 * np.ones(50), 5 * np.sin(np.linspace(0, 6, 50) + e_ * 2), 0 * c[:, 0]], 1) for e_ in np.linspace(-1, 1, 9)], 1)
        b["brocade_red"].add(*K.loft(W, False, us=1, vs=7))
        for q in (W[:, 0], W[:, -1]):
            b["gold"].add(*K.tube(q, 1.8, 5))
        for e_ in (-20, 0, 20):
            O.tassel(b, c[-1] + [e_, 0, -2], 92, "yellow", 5.5, True, 56)
    # 手
    AR = hand(b, cid, -1, "R", (0.55, -0.15, 0.0), (0.05, -0.15, -1.0), 0.95)
    add_hand(b, "visor", AR, False, "skin_monkey")
    AL = hand(b, cid, 1, "L", None, (-0.95, 0.1, 0.1), 0.95)
    add_hand(b, "grip", AL, True, "skin_monkey")
    socket(root, yaw=math.radians(-10), pitch=math.radians(2), roll=math.radians(4))
    b.flush("P", root, M)
    g = group("Weapon", root)
    b = O.Bin(13)
    c = K.tf([[-4, -31, 96]], AL)[0]
    ax = K.unit(AL[:3, 0] * np.sign(AL[2, 0]) * 0.6 + K.unit([0.42, 0.10, 0.9]) * 0.7)
    staff(b, c - ax * 760, c + ax * 800)
    b.flush("Weapon", g, M)
    anchor(root, "staff", c + ax * 620)
    anchor(root, "maowen", np.array([math.sin(0.3) * (hug.radial(1230, 0.3) + 6), 5 - math.cos(0.3) * (hug.radial(1230, 0.3) + 6), 1230]))
    anchor(root, "tiger", G[12, n // 12 * 11] + [0, -14, 0])
    anchor(root, "luandai", kn + [0, -30, -60])
    anchor(root, "bangtui", np.array(WK_LEGS[0][1]) * 0.4 + np.array(WK_LEGS[0][2]) * 0.6 + [0, -70, 0])
    anchor(root, "liangpeng", K.tf([[0, 0, 110]], AR)[0])
    return root


COSTUMES = dict(
    guanyu=lambda: mang_set("guanyu", "mang_green", 52),
    caocao=lambda: mang_set("caocao", "mang_red", 54),
    xiangyu=lambda: kao_set("xiangyu"),
    yangguifei=lambda: nvmang_set("yangguifei"),
    sunwukong=lambda: houyi_set("sunwukong"),
)


def build(cid):
    _lazy()
    return COSTUMES[cid]()
