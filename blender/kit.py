"""建模工具箱（毫米制）。所有函数返回 (verts, faces, uvs)，由 MB 累加成一个对象。"""
import math
import bpy
import numpy as np
import mathutils

DEG = math.pi / 180


class MB:
    """网格累加器：三角 / 四边分开存，numpy 一次性写入 Blender。单位毫米，落地时换算成米。"""

    def __init__(self):
        self.v, self.t, self.q, self.uv, self.nr = [], [], [], [], []
        self.n = 0

    def add(self, v, f, uv=None, nrm=None):
        v = np.asarray(v, float).reshape(-1, 3)
        self.v.append(v)
        self.uv.append(np.zeros((len(v), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2))
        self.nr.append(np.full((len(v), 3), np.nan) if nrm is None else np.asarray(nrm, float))
        fs = f if isinstance(f, (list, tuple)) and len(f) and isinstance(f[0], np.ndarray) else [np.asarray(f, np.int64)]
        for a in fs:
            if len(a):
                (self.t if a.shape[1] == 3 else self.q).append(a + self.n)
        self.n += len(v)
        return self

    def join(self, o, M=None):
        if o.n:
            v = np.concatenate(o.v)
            nr = np.concatenate(o.nr)
            if M is not None:
                v = v @ M[:3, :3].T + M[:3, 3]
            self.add(v, [np.concatenate(x) for x in (o.t, o.q) if x], np.concatenate(o.uv), nr if np.isfinite(nr).any() else None)
        return self

    def obj(self, name, mat, parent=None, smooth=True, scale=0.001, custom=False):
        if not self.n:
            return None
        v = np.concatenate(self.v) * scale
        uv = np.concatenate(self.uv)
        T = np.concatenate(self.t) if self.t else np.zeros((0, 3), int)
        Q = np.concatenate(self.q) if self.q else np.zeros((0, 4), int)
        li = np.concatenate([T.ravel(), Q.ravel()]).astype(np.int32)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.astype(np.float32).ravel())
        me.loops.add(len(li))
        me.loops.foreach_set("vertex_index", li)
        me.polygons.add(len(T) + len(Q))
        st = np.concatenate([np.arange(len(T)) * 3, len(T) * 3 + np.arange(len(Q)) * 4]).astype(np.int32)
        me.polygons.foreach_set("loop_start", st)
        me.update(calc_edges=True)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[li].astype(np.float32).ravel())
        if smooth:
            me.shade_smooth()
        me.materials.append(mat)
        if custom:
            nr = np.concatenate(self.nr)
            nr = np.where(np.isfinite(nr), nr, 0)
            me.normals_split_custom_set_from_vertices([tuple(x) for x in nr])
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = parent
        return ob


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def spline(pts, n=40, closed=False):
    """等弧长重采样的 Catmull-Rom。"""
    p = np.asarray(pts, float)
    if closed:
        P = np.vstack([p[-1], p, p[:2]])
        k = len(p)
    else:
        P = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        k = len(p) - 1
    t = np.linspace(0, 1, 16, endpoint=False)[:, None]
    o = [0.5 * (2 * P[i + 1] + (P[i + 2] - P[i]) * t + (2 * P[i] - 5 * P[i + 1] + 4 * P[i + 2] - P[i + 3]) * t ** 2 + (3 * P[i + 1] - P[i] - 3 * P[i + 2] + P[i + 3]) * t ** 3) for i in range(k)]
    o = np.vstack(o + [P[k + 1][None]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, o[:, j]) for j in range(o.shape[1])], 1)


def frames(path, up=(0, 0, 1)):
    p = np.asarray(path, float)
    T = unit(np.gradient(p, axis=0))
    N = np.cross(T[0], up)
    if np.linalg.norm(N) < 1e-4:
        N = np.cross(T[0], (1, 0.1, 0))
    N = unit(N)
    out = []
    for t in T:
        N = unit(N - t * (N @ t))
        out.append(N)
    N = np.array(out)
    return T, N, np.cross(T, N)


def loft(R, closed=True, cap0=False, cap1=False, us=1.0, vs=1.0):
    """R: (行, 列, 3)。"""
    R = np.asarray(R, float)
    r, c, _ = R.shape
    if closed:
        R = np.concatenate([R, R[:, :1]], 1)
        c += 1
    a = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None]).ravel()
    q = np.stack([a, a + 1, a + c + 1, a + c], 1)
    v = R.reshape(-1, 3)
    uv = np.stack([np.tile(np.linspace(0, us, c), r), np.repeat(np.linspace(0, vs, r), c)], 1)
    f = [q]
    for flag, row, sg in ((cap0, 0, 1), (cap1, r - 1, -1)):
        if flag:
            i = len(v)
            v = np.vstack([v, R[row, :-1].mean(0)])
            uv = np.vstack([uv, [0.5 * us, 0 if row == 0 else vs]])
            j = np.arange(c - 1) + row * c
            t = np.stack([np.full(c - 1, i), j + 1, j], 1)
            f.append(t if sg > 0 else t[:, ::-1])
    return v, f, uv


def tube(path, r, seg=8, caps=True, flat=1.0, up=(0, 0, 1), us=1.0, vs=None):
    p = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(r, float), (len(p),))
    _, N, B = frames(p, up)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R = p[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * N[:, None] + flat * np.sin(a)[None, :, None] * B[:, None])
    L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    return loft(R, True, caps, caps, us, L / 40 if vs is None else vs)


def ring(path, r, seg=6):
    """闭合管。"""
    p = np.asarray(path, float)
    T = unit(np.roll(p, -1, 0) - np.roll(p, 1, 0))
    c = p.mean(0)
    n = unit(np.linalg.svd(p - c)[2][2])
    N = unit(np.cross(T, n))
    B = np.cross(T, N)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    r = np.broadcast_to(np.asarray(r, float), (len(p),))[:, None, None]
    R = p[:, None] + r * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    return loft(np.concatenate([R, R[:1]]), True)


_sph = {}


def ball(c, r, nu=12, nv=8, scale=(1, 1, 1), M=None):
    if (nu, nv) not in _sph:
        th = np.linspace(0, np.pi, nv + 1)[:, None]
        ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)[None]
        _sph[nu, nv] = loft(np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) * np.ones_like(ph)], -1)[::-1], True)
    v, f, uv = _sph[nu, nv]
    v = v * r * np.asarray(scale, float)
    if M is not None:
        v = v @ np.asarray(M)[:3, :3].T
    return v + np.asarray(c, float), f, uv


def basis(n, up=(0, 0, 1), at=(0, 0, 0), spin=0.0, tilt=0.0):
    """局部 xy 平面朝向 n 的 4x4：x 为水平切向，y 向上，z 朝外。"""
    z = unit(n)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-5:
        x = np.array([1.0, 0, 0])
    x = unit(x)
    y = np.cross(z, x)
    if tilt:
        y, z = y * math.cos(tilt) - z * math.sin(tilt), z * math.cos(tilt) + y * math.sin(tilt)
    if spin:
        x, y = x * math.cos(spin) + y * math.sin(spin), y * math.cos(spin) - x * math.sin(spin)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, at
    return M


def tf(v, M):
    return np.asarray(v, float) @ M[:3, :3].T + M[:3, 3]


def T3(p2, z=0.0):
    p2 = np.asarray(p2, float)
    return np.c_[p2, np.full(len(p2), z)]


def rot2(p, a, s=1.0, at=(0, 0), flip=False):
    p = np.asarray(p, float) * [(-s if flip else s), s]
    c, n = math.cos(a), math.sin(a)
    return p @ np.array([[c, n], [-n, c]]) + np.asarray(at, float)


def plate(poly, d, place, puff=0.0):
    """任意轮廓挤出（place: (N,3 局部) → 世界）。"""
    p = np.asarray(poly, float)
    if ((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()) < 0:
        p = p[::-1]
    n = len(p)
    t = np.array(mathutils.geometry.tessellate_polygon([[mathutils.Vector((x, y, 0)) for x, y in p]]))
    if len(t):
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        t[s < 0] = t[s < 0][:, ::-1]
    v = np.vstack([T3(p, d), T3(p, 0), T3(p, d), T3(p, 0)])  # 侧壁单独一圈，保住棱角
    i = np.arange(n)
    j = (i + 1) % n
    q = np.stack([i + 3 * n, j + 3 * n, j + 2 * n, i + 2 * n], 1)
    return place(v), [t, t[:, ::-1] + n, q], np.tile(p / 40, (4, 1))


def pillow(poly, d, place, inset=0.72, crown=1.0):
    """花瓣、点翠片：中间鼓起、边缘收下的软垫形（要求轮廓对重心是星形）。"""
    p = np.asarray(poly, float)
    if ((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()) < 0:
        p = p[::-1]
    c = p.mean(0)
    R = [T3(p, 0)]
    for s, h in ((1.0, 0.45), (0.92, 0.8), (inset, 1.0), (0.35, 1.0 + 0.35 * crown)):
        R.append(T3(c + (p - c) * s, d * h))
    v, f, uv = loft(np.array(R), True)
    k = len(v)
    v = np.vstack([v, [c[0], c[1], d * (1 + 0.45 * crown)]])
    n = len(p)
    j = np.arange(n) + 4 * (n + 1)
    f = f + [np.stack([np.full(n, k), j, j + 1], 1)]
    return place(v), f, v[:, :2] / 40


def rim(poly, r, place, z=0.0, seg=5):
    return ring(place(T3(poly, z)), r, seg)


# ------------------------------------------------------------------ 纹样轮廓（毫米，底边中点或中心为原点）
def star_flower(r, petals=5, depth=0.28, n=60, rot=math.pi / 2):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 - depth + depth * np.abs(np.cos(petals * (a - rot) / 2)) ** 0.7)
    return np.stack([np.cos(a) * rr, np.sin(a) * rr], 1)


def leaf(L, w, n=26, tip=1.4):
    t = np.linspace(0, 1, n // 2)
    h = w / 2 * np.sin(np.pi * t ** 0.75) ** (1 / tip)
    return np.vstack([np.stack([h, t * L], 1), np.stack([-h, t * L], 1)[::-1][1:-1]])


def outline(right, n=60):
    """右半边控制点（自下而上，末点在中线）→ 对称轮廓。"""
    c = spline(right, n // 2)
    return np.vstack([c, (c * [-1, 1])[::-1][1:]])


def ruyi(w, h):
    return outline([(0.0, 0), (w * 0.16, h * 0.02), (w * 0.18, h * 0.22), (w * 0.44, h * 0.16), (w * 0.52, h * 0.42), (w * 0.36, h * 0.6), (w * 0.27, h * 0.56), (w * 0.24, h * 0.8), (0, h)], 56)


def flame(w, h):
    return outline([(w * 0.12, 0), (w * 0.44, h * 0.12), (w * 0.5, h * 0.32), (w * 0.3, h * 0.42), (w * 0.34, h * 0.6), (w * 0.14, h * 0.7), (0, h)], 56)


def lotus(w, h):
    return outline([(w * 0.2, 0), (w * 0.46, h * 0.18), (w * 0.5, h * 0.45), (w * 0.34, h * 0.6), (w * 0.24, h * 0.56), (w * 0.2, h * 0.78), (0, h)], 56)


def spiral(r, turns=1.4, n=26, cw=1, grow=0.12):
    t = np.linspace(0, 1, n)
    a = cw * t * turns * 2 * np.pi
    rr = r * (1 - t * (1 - grow))
    return np.stack([np.cos(a) * rr - r, np.sin(a) * rr], 1)


def coil(p0, th0, L, turn, n=26):
    """自 p0 沿 th0 方向长出、越卷越紧的卷须。"""
    t = np.linspace(0, 1, n)
    th = th0 + turn * t ** 1.9
    d = np.stack([np.cos(th), np.sin(th)], 1) * L / (n - 1)
    return np.asarray(p0) + np.vstack([[0, 0], np.cumsum(d[:-1], 0)])


def vine(L, amp, waves, curl, n=60):
    """卷草：主茎起伏，每个半波向内卷出一枝，返回若干折线。"""
    x = np.linspace(0, L, n)
    w = waves * 2 * np.pi / L
    out = [np.stack([x, amp * np.sin(x * w)], 1)]
    m = int(round(waves * 2))
    for k in range(m):
        s = 1 if k % 2 == 0 else -1
        x0 = (k + 0.08) / m * L
        th = math.atan(amp * w * math.cos(x0 * w))
        out.append(coil((x0, amp * math.sin(x0 * w)), th * 0.9, min(L / m * 1.9, curl * 7.5), -s * 2 * np.pi * 1.25, 30))
        x1 = (k + 0.62) / m * L
        out.append(coil((x1, amp * math.sin(x1 * w)), -s * 0.2, curl * 2.6, s * 2 * np.pi * 0.7, 16))
    return out


# ------------------------------------------------------------------ 曲面：头盔胎体
class Dome:
    """绕竖轴的帽胎。phi=0 正前（-Y），+X 为正；v∈[0,1] 自帽檐到顶。"""

    def __init__(self, c, r, brim, top=0.0, power=2.0):
        self.c, self.r, self.brim, self.power = np.asarray(c, float), np.asarray(r, float), brim, power

    def pt(self, phi, v, off=0.0):
        phi, v = np.broadcast_arrays(np.asarray(phi, float), np.asarray(v, float))
        e0 = np.interp(np.abs((phi + np.pi) % (2 * np.pi) - np.pi), self.brim[0], self.brim[1])
        el = e0 + (np.pi / 2 - e0) * v
        ce, se = np.cos(el), np.sin(el)
        q = 2.0 / self.power
        d = np.stack([np.sin(phi) * np.sign(ce) * np.abs(ce) ** q, -np.cos(phi) * np.sign(ce) * np.abs(ce) ** q, np.sign(se) * np.abs(se) ** q], -1)
        p = self.c + d * self.r
        if np.any(off):
            n = unit(np.stack([np.sin(phi) * ce, -np.cos(phi) * ce, se], -1) / self.r)
            p = p + n * np.asarray(off)[..., None] if np.ndim(off) else p + n * off
        return p

    def nrm(self, phi, v):
        return unit(self.pt(phi, v, 1.0) - self.pt(phi, v))

    def place(self, phi0, v0, off=0.0, spin=0.0):
        """局部毫米坐标贴到曲面上（x 沿纬向，y 沿经向，z 朝外）。"""
        p0 = self.pt(phi0, v0)
        e = 1e-3
        kx = np.linalg.norm(self.pt(phi0 + e, v0) - p0) / e
        ky = np.linalg.norm(self.pt(phi0, v0 + e) - p0) / e

        def f(p):
            p = np.asarray(p, float)
            if spin:
                p = np.c_[rot2(p[:, :2], spin), p[:, 2]]
            return self.pt(phi0 + p[:, 0] / kx, np.clip(v0 + p[:, 1] / ky, -0.4, 0.999), off + p[:, 2])
        return f

    def shell(self, nphi=128, nv=30, off=0.0, v0=0.0, v1=0.999, phi=(-np.pi, np.pi), us=8, vs=4):
        cl = phi[1] - phi[0] > 6.28
        ph = np.linspace(phi[0], phi[1], nphi, endpoint=not cl)
        vv = np.linspace(v0, v1, nv)
        return loft(self.pt(ph[None], vv[:, None], off), cl, us=us, vs=vs)

    def around(self, v, off=0.0, n=140, phi=None):
        if phi is None:
            return self.pt(np.linspace(-np.pi, np.pi, n, endpoint=False), v, off)
        return self.pt(np.linspace(phi[0], phi[1], n), v, off)


def brim_deg(tab):
    a = np.array(tab, float) * DEG
    return a[:, 0], a[:, 1]
