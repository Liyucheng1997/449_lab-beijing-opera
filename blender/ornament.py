"""盔头饰件：绒球、珠串、点翠花、卷草金丝、立体龙凤、穗子。按材质分桶累加。"""
import math
from collections import defaultdict
import numpy as np
from kit import (MB, DEG, unit, spline, tube, ring, ball, basis, tf, T3, rot2, plate, pillow, rim, loft, frames,
                 star_flower, leaf, ruyi, flame, lotus, spiral, vine)


class Bin:
    """按材质名分桶：b['gold'].add(...)。最后一次性生成对象。"""

    def __init__(self, seed=1):
        self.b = defaultdict(MB)
        self.rs = np.random.RandomState(seed)

    def __getitem__(self, k):
        return self.b[k]

    def flush(self, prefix, parent, mats):
        out = []
        for k, mb in self.b.items():
            o = mb.obj(f"{prefix}_{k}", mats.get(k), parent, custom=k.startswith(("hair", "fur")))
            if o:
                out.append(o)
        return out


def pom(b, c, r, col="red", n=None):
    """绒球：实心芯 + 数百根放射状绒丝，轮廓毛茸茸。"""
    rs = b.rs
    n = n or int(np.clip(26 * r, 110, 520))
    c = np.asarray(c, float)
    mb = b[f"pom_{col}"]
    mb.add(*ball(c, r * 0.80, 12, 8))
    d = unit(rs.randn(n, 3))
    t = unit(np.cross(d, rs.randn(n, 3)))
    L = r * rs.uniform(0.94, 1.08, (n, 1))
    w = r * 0.075 + 0.10
    v = np.stack([c + d * r * 0.62 - t * w, c + d * r * 0.62 + t * w, c + d * L + t * rs.uniform(-1, 1, (n, 1)) * r * 0.08], 1).reshape(-1, 3)
    f = np.arange(3 * n).reshape(-1, 3)
    mb.add(v, f, np.tile([[0, 0], [1, 0], [0.5, 1]], (n, 1)))


def pearls(b, path, r, step=None, col="pearl", lo=8):
    p = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.arange(0, s[-1] + 1e-6, step or r * 2.08)
    for q in np.stack([np.interp(u, s, p[:, j]) for j in range(3)], 1):
        b[col].add(*ball(q, r, lo, max(4, lo - 2)))


def cabochon(b, place, r, at=(0, 0), stone="ruby", h=0.55, ringr=None, beads=0):
    """宝石：金托 + 弧面石，可带一圈珠。"""
    c = place(np.array([[at[0], at[1], 0.0], [at[0] + 1, at[1], 0], [at[0], at[1] + 1, 0], [at[0], at[1], 1.0]]))
    M = np.stack([unit(c[1] - c[0]), unit(c[2] - c[0]), unit(c[3] - c[0])], 1)
    b[stone].add(*ball(c[0], r, 18, 12, (1, 1, h), M))
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    p = np.stack([np.cos(a), np.sin(a)], 1) * r * 1.06 + at
    b["gold"].add(*rim(p, ringr or max(0.5, r * 0.14), place, 0.4))
    if beads:
        a = np.linspace(0, 2 * np.pi, beads, endpoint=False)
        for q in place(T3(np.stack([np.cos(a), np.sin(a)], 1) * r * 1.42 + at, r * 0.12)):
            b["pearl"].add(*ball(q, r * 1.42 * np.pi / beads * 0.94, 7, 5))


def cui(b, place, poly, d=1.6, w=0.55, col="cui", rimcol="gold"):
    """点翠片：蓝羽面 + 金丝掐边。"""
    b[col].add(*pillow(poly, d, place))
    b[rimcol].add(*rim(poly, w, place, d * 0.45))


def cui_flower(b, place, r, col="cui", petals=5, at=(0, 0), center="pearl", layers=2):
    """点翠花：双层花瓣 + 花蕊。"""
    for ly in range(layers):
        rr = r * (1 - 0.36 * ly)
        for k in range(petals):
            a = 2 * np.pi * (k + 0.5 * ly) / petals
            pl = rot2(leaf(rr, rr * 0.92, 20, 1.2), a, 1, at)
            z = 1.0 * ly
            cui(b, lambda p, z=z: place(np.c_[p[:, :2], p[:, 2] + z]), pl, 1.2, 0.34 if r < 9 else 0.45, col)
    q = place(np.array([[at[0], at[1], 1.6 + layers * 0.6]]))[0]
    b[center].add(*ball(q, r * 0.22, 10, 7))


def wires(b, place, lines, r=0.55, z=0.5, col="gold", taper=False, seg=5):
    for ln in lines:
        p = place(T3(ln, z))
        rr = np.linspace(r, r * 0.5, len(p)) if taper else r
        b[col].add(*tube(p, rr, seg, True))


def scroll_field(b, place, w, h, rows=2, r=0.55, col="gold"):
    """满地卷草（掐丝），铺满 w×h 区域。"""
    for i in range(rows):
        y = (i + 0.5) / rows * h
        ls = vine(w, h / rows * 0.26, max(1, round(w / (h / rows) / 1.6)), h / rows * 0.23, 44)
        wires(b, place, [l * [1, 1 if i % 2 else -1] + [-w / 2, y] for l in ls], r, 0.5, col)


def spring(b, a, c, r=0.45, R=1.1, turns=6):
    """颤簧：绒球、珠花下面的小弹簧。"""
    a, c = np.asarray(a, float), np.asarray(c, float)
    M = basis(c - a, (0.1, 0.2, 1), a)
    t = np.linspace(0, 1, turns * 7)
    p = np.stack([np.cos(t * turns * 2 * np.pi) * R, np.sin(t * turns * 2 * np.pi) * R, t * np.linalg.norm(c - a)], 1)
    b["gold"].add(*tube(tf(p, M), r * 0.6, 4, False))


def spring_pom(b, base, n, r, L=None, col="red"):
    n = unit(n)
    c = np.asarray(base) + n * ((L if L is not None else r * 0.9) + r * 0.6)
    spring(b, base, c - n * r * 0.6)
    pom(b, c, r, col)
    return c


def dragon(b, path, r, face=None, col="gold", up=(0, 0, 1), fins=True, legs=True, hs=1.0):
    """立体龙：鳞身、背鳍、四爪、龙首（角、须、鬃、宝石眼）。path 自尾至首。"""
    p = spline(path, 90)
    n = len(p)
    t = np.linspace(0, 1, n)
    T, N, B = frames(p, up)
    U = np.broadcast_to(unit(np.asarray(up, float)), T.shape)
    U = unit(U - T * (U * T).sum(1, keepdims=True))
    S = np.cross(T, U)
    rad = r * np.clip(0.18 + 1.25 * t ** 0.6 - 0.35 * t ** 3, 0.15, 1.05)
    seg = 14
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    i = np.arange(n)[:, None]
    sc = 1 + 0.13 * np.abs(np.sin(np.pi * (i / 2.0 + (np.arange(seg) % 2)[None] * 0.5)))  # 错位鳞
    R = p[:, None] + rad[:, None, None] * sc[..., None] * (np.cos(a)[None, :, None] * S[:, None] + np.sin(a)[None, :, None] * U[:, None])
    b[col].add(*loft(R, True, True, True))
    if fins:
        for k in range(4, n - 6, 2):
            h = rad[k] * 0.95
            c = p[k] + U[k] * rad[k] * 0.9
            v = np.array([c - T[k] * h * 0.7 + S[k] * 0.2 * h, c + T[k] * h * 0.5 + S[k] * 0.2 * h, c + T[k] * h * 0.5 - S[k] * 0.2 * h, c - T[k] * h * 0.7 - S[k] * 0.2 * h, c + U[k] * h * 1.05 - T[k] * h * 0.9])
            b[col].add(v, np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]))
        tail = p[0]
        for da in (-0.7, -0.25, 0.25, 0.7):
            d = unit(-T[0] * math.cos(da) + U[0] * math.sin(da))
            q = spline([tail, tail + d * r * 1.6, tail + d * r * 2.6 + U[0] * r * 0.5], 7)
            b[col].add(*tube(q, np.linspace(r * 0.22, 0.05, 7), 5))
    if legs:
        for k, sd in ((int(n * 0.36), 1), (int(n * 0.36), -1), (int(n * 0.74), 1), (int(n * 0.74), -1)):
            o = p[k] - U[k] * rad[k] * 0.4 + S[k] * sd * rad[k] * 0.6
            q = spline([o, o + S[k] * sd * r * 1.2 - U[k] * r * 0.6 - T[k] * r * 0.6, o + S[k] * sd * r * 1.8 - U[k] * r * 1.0 + T[k] * r * 0.5, o + S[k] * sd * r * 2.2 - U[k] * r * 1.1 + T[k] * r * 1.2], 10)
            b[col].add(*tube(q, np.linspace(r * 0.48, r * 0.2, 10), 6))
            for g in (-0.8, 0, 0.8, 2.4):
                d = unit(T[k] * math.cos(g) + S[k] * sd * math.sin(g) * 0.9 - U[k] * 0.2)
                b[col].add(*tube(spline([q[-1], q[-1] + d * r * 0.55 + U[k] * r * 0.2, q[-1] + d * r * 0.95 - U[k] * r * 0.15], 5), np.linspace(r * 0.17, 0.03, 5), 4))
    # 龙首
    f = unit(face) if face is not None else T[-1]
    hu = unit(np.asarray(up, float) - f * (np.asarray(up, float) @ f))
    hs_ = r * 1.25 * hs
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(f, hu), hu, f, p[-1] + f * r * 0.4
    A = M.copy()
    A[:3, :3] *= hs_
    G = lambda v: tf(v, A)
    E = lambda c, s, nu=12, nv=8: b[col].add(*(lambda q: (G(q[0]), q[1], q[2]))(ball(c, 1, nu, nv, s)))
    E((0, 0.05, 0.1), (0.95, 0.85, 1.0))
    E((0, 0.0, 1.15), (0.62, 0.42, 0.85))      # 上吻
    E((0, 0.28, 1.75), (0.5, 0.34, 0.36))      # 鼻头
    E((0, -0.62, 0.95), (0.5, 0.2, 0.8))       # 下颌
    for s in (1, -1):
        E((0.24 * s, 0.42, 1.9), (0.2, 0.2, 0.2), 8, 6)
        E((0.55 * s, 0.62, 0.7), (0.34, 0.32, 0.36), 10, 7)
        b["ruby"].add(*(lambda q: (G(q[0]), q[1], q[2]))(ball((0.62 * s, 0.62, 0.98), 0.2, 8, 6)))
        for pts, r0 in ((((0.4 * s, 0.8, 0.1), (0.75 * s, 1.6, -0.7), (0.7 * s, 2.0, -1.7), (1.05 * s, 2.7, -2.2)), 0.2),
                        (((0.72 * s, 1.75, -0.9), (1.2 * s, 2.1, -1.2), (1.4 * s, 2.6, -1.3)), 0.12),
                        (((0.4 * s, 0.2, 1.75), (1.2 * s, 0.5, 2.3), (1.9 * s, 0.1, 1.7), (2.3 * s, 0.6, 0.9)), 0.09)):
            q = spline(pts, 12)
            b[col].add(*tube(G(q), np.linspace(r0, r0 * 0.25, 12) * hs_, 5))
        for k in range(6):  # 鬃
            an = -0.9 + k * 0.42
            q = spline([(0.8 * s, 0.1 + an * 0.4, -0.1), (1.5 * s, an * 0.9, -0.8), (1.7 * s, an * 1.3 + 0.2, -1.6)], 7)
            b[col].add(*tube(G(q), np.linspace(0.17, 0.02, 7) * hs_, 4))
        for k in range(3):
            q = np.array([(0.42 * s, -0.12, 1.75 - 0.4 * k), (0.42 * s, -0.42, 1.8 - 0.4 * k)])
            b["pearl"].add(*tube(G(q), np.array([0.09, 0.01]) * hs_, 4))
    for k in range(5):  # 颔须
        x = (k - 2) * 0.18
        q = spline([(x, -0.75, 1.3), (x * 1.3, -1.3, 1.35), (x * 1.8, -1.8, 1.0)], 6)
        b[col].add(*tube(G(q), np.linspace(0.09, 0.02, 6) * hs_, 4))


def flame_pearl(b, c, r, n=(0, -1, 0)):
    """火珠。"""
    M = basis(n, at=c)
    b["ruby"].add(*ball(c, r, 18, 12))
    b["gold"].add(*ring(tf(T3(star_flower(r * 1.15, 12, 0.08, 36)), M), r * 0.12))
    for a, s in ((90, 1.0), (52, 0.75), (128, 0.75), (20, 0.55), (160, 0.55)):
        pl = rot2(flame(r * 0.9, r * 1.7 * s), (a - 90) * DEG, 1, (math.cos(a * DEG) * r, math.sin(a * DEG) * r))
        b["gold"].add(*pillow(pl, r * 0.22, lambda p: tf(p, M)))


def phoenix(b, M, s=1.0, col="cui", spread=1.0):
    """立体凤：局部坐标 x 右 y 上 z 前。身、颈、喙衔珠串，双翅与尾羽为点翠。"""
    A = M.copy()
    A[:3, :3] = A[:3, :3] * s
    G = lambda v: tf(v, A)
    # 身颈
    nk = spline([(0, -6, -10), (0, -4, 0), (0, 3, 7), (0, 13, 8), (0, 21, 11), (0, 25, 16)], 26)
    rr = np.interp(np.linspace(0, 1, 26), [0, 0.22, 0.45, 0.7, 0.9, 1], [2.2, 6.0, 5.0, 2.7, 2.6, 2.2]) * s
    b["gold"].add(*tube(G(nk), rr, 12, up=(1, 0, 0)))
    b["gold"].add(*(lambda q: (G(q[0]), q[1], q[2]))(ball((0, 26, 17), 3.4, 12, 8, (0.85, 0.95, 1.1))))
    b["gold"].add(*tube(G(spline([(0, 26, 19), (0, 25.4, 23), (0, 22.8, 25.5)], 7)), np.linspace(1.7, 0.15, 7) * s, 7))
    for sd in (1, -1):
        b["ruby"].add(*ball(G([(2.5 * sd, 27, 18.4)])[0], 0.75 * s, 7, 5))
    for k, (x, y) in enumerate(((0, 9), (2.6, 7.6), (-2.6, 7.6), (4.6, 5.0), (-4.6, 5.0))):  # 冠羽
        q = G(spline([(0, 28.5, 16), (x * 0.5, 28.5 + y * 0.6, 14), (x, 28 + y, 11)], 7))
        b["gold"].add(*tube(q, 0.38 * s, 4))
        b["ruby" if k % 2 == 0 else "pearl"].add(*ball(q[-1], 1.15 * s, 7, 5))
    # 颈羽
    for k in range(7):
        a = (k - 3) * 0.42
        pl = leaf(6.5, 3.2, 12)
        P = lambda p, a=a: G(np.stack([p[:, 0] * math.cos(a) + math.sin(a) * (4.4 + p[:, 2]), 8.5 - p[:, 1], 5.2 * math.cos(a) + p[:, 2] + p[:, 1] * 0.22 - abs(math.sin(a)) * 3], 1))
        cui(b, P, pl, 0.8, 0.3 * s, col)
    # 双翅：三层羽
    for sd in (1, -1):
        for ly, (cnt, L0, L1, w, r0) in enumerate(((8, 38, 20, 6.4, 7), (7, 25, 14, 5.6, 5), (5, 14, 9, 4.6, 3))):
            for k in range(cnt):
                u = k / (cnt - 1)
                an = (62 - 88 * u) * DEG * spread
                L = L0 + (L1 - L0) * u
                pl = rot2(leaf(L, w, 18, 1.5), an - math.pi / 2, 1, (4.5 + r0 * math.cos(an) * 0.6, 3 + r0 * math.sin(an) * 0.6))
                P = lambda p, sd=sd, ly=ly: G(np.stack([p[:, 0] * sd, p[:, 1], p[:, 2] - 3 + ly * 1.5 + np.hypot(p[:, 0], p[:, 1]) * 0.14], 1))
                cui(b, P, pl if sd > 0 else pl, 0.9, 0.32 * s, col if (k + ly) % 3 else "cui_light")
    # 尾羽：五根长翎带“眼”
    for k in range(5):
        a = (k - 2) * 0.36
        q = spline([(0, -4, -8), (math.sin(a) * 12, 10, -13), (math.sin(a) * 26, 30, -12), (math.sin(a) * 38, 46 - abs(k - 2) * 5, -4)], 18)
        b["gold"].add(*tube(G(q), np.linspace(0.8, 0.45, 18) * s, 5))
        for j in range(4, 17, 2):
            for sd in (1, -1):
                pl = rot2(leaf(6.0, 2.2, 10), -a - sd * 0.75, 1, q[j, :2])
                b["cui_light" if j % 4 else col].add(*pillow(pl, 0.5, lambda p, z=q[j, 2]: G(np.c_[p[:, :2], p[:, 2] + z])))
        E = q[-1]
        place = lambda p, E=E: G(p + E)
        cui(b, place, star_flower(5.2, 8, 0.12, 24), 1.0, 0.35 * s, col)
        b["ruby"].add(*ball(G([E + [0, 0, 1.6]])[0], 1.7 * s, 9, 6))
    return G([(0, 22, 26)])[0]


def strand_bundle(b, top, L, r, col, n=70, spread=1.5, sway=(0, 0), fwd=0.0, w=1.6, wave=2.0, normal=None, pts=9):
    """丝绦 / 流苏：一束细丝。"""
    from hair import cards
    rs = b.rs
    top = np.asarray(top, float)
    a = rs.uniform(0, 2 * np.pi, n)
    q = np.sqrt(rs.uniform(0, 1, n)) * r
    o = np.stack([np.cos(a) * q, np.sin(a) * q, np.zeros(n)], 1)
    t = np.linspace(0, 1, pts)[None, :, None]
    LL = L * rs.uniform(0.94, 1.02, n)[:, None, None]
    g = 1 + (spread - 1) * t ** 0.6
    P = top + o[:, None] * g + np.concatenate([sway[0] * t ** 1.5 + 0 * LL, sway[1] * t ** 1.5 + fwd * t + 0 * LL, -LL * t], -1)
    ph = rs.uniform(0, 6.28, (n, 1, 2))
    P[..., :2] += np.sin(t * 5 + ph) * wave * t
    nr = unit(o + [0, -0.3 * r, 0.2 * r])
    cards(b[f"hair_{col}"], P, w, nr, rs)


def tassel(b, top, L, col="yellow", r=5.0, knot=True, n=70, sway=(0, 0), w=1.7):
    """穗子：如意结 + 金帽 + 丝线。"""
    top = np.asarray(top, float)
    if knot:
        b["gold"].add(*ball(top, r * 0.62, 12, 8))
        b["ruby"].add(*ball(top - [0, 0, r * 1.05], r * 0.5, 10, 7))
        top = top - [0, 0, r * 1.5]
    b["gold"].add(*loft(np.array([[top + [math.cos(a) * rr, math.sin(a) * rr, -z] for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)] for rr, z in ((r * 0.3, 0), (r * 0.75, r * 0.4), (r * 0.8, r * 1.2), (r * 0.9, r * 1.35), (r * 0.72, r * 1.5))]), True, True))
    strand_bundle(b, top - [0, 0, r * 1.3], L, r * 0.72, col, n, 1.9, sway, w=w)
