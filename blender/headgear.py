"""六种盔头。毫米制，坐标与头部一致（脸朝 -Y）。"""
import math
import numpy as np
from kit import *  # noqa: F401,F403
from kit import MB, Dome, brim_deg, DEG
from ornament import *  # noqa: F401,F403
import hair

BRIM = brim_deg([(0, 23), (35, 20), (70, 7), (95, -3), (130, -14), (180, -18)])


def dome(rx=84, ry=105, rz=98, c=(0, 13, 26), brim=BRIM, power=2.0):
    return Dome(c, (rx, ry, rz), brim, power=power)


class Fan:
    """额子：贴着帽檐竖起的弧形立板。pt(phi, y) y 为离帽檐高度，lean 为外倾。"""

    def __init__(self, D, off=5.0, lean=0.12, curl=0.0012):
        self.D, self.off, self.lean, self.curl = D, off, lean, curl

    def pt(self, phi, y, off=0.0):
        phi, y, off = np.broadcast_arrays(np.asarray(phi, float), np.asarray(y, float), np.asarray(off, float))
        p = self.D.pt(phi, 0.0, self.off)
        r = np.stack([np.sin(phi), -np.cos(phi), 0 * phi], -1)
        out = self.lean * y - self.curl * y ** 2 + off
        return p + r * out[..., None] + np.stack([0 * y, 0 * y, y], -1)

    def place(self, phi0, y0, off=0.0, spin=0.0):
        e = 1e-3
        k = np.linalg.norm(self.pt(phi0 + e, y0) - self.pt(phi0, y0)) / e

        def f(p):
            p = np.asarray(p, float)
            if spin:
                p = np.c_[rot2(p[:, :2], spin), p[:, 2]]
            return self.pt(phi0 + p[:, 0] / k, y0 + p[:, 1], off + p[:, 2])
        return f

    def nrm(self, phi, y):
        return unit(self.pt(phi, y, 1.0) - self.pt(phi, y, 0.0))


def ezi(b, F, H, A, mat, poms=("red", "yellow"), pr=7.5, npom=13, rows=2, seed_scroll=True, edge_pearl=True):
    """通用额子：立板 + 掐丝卷草 + 金边 + 珠边 + 顶沿颤簧绒球 + 底沿绒球。"""
    ph = np.linspace(-A, A, 120)
    h = np.array([H(p) for p in ph])
    u = np.linspace(0, 1, 10)[:, None]
    front = F.pt(ph[None], u * h[None], 1.2)
    back = F.pt(ph[None], u * h[None], -1.2)
    b[mat].add(*loft(front, False, us=6, vs=2))
    v, f, uv = loft(back, False, us=6, vs=2)
    b[mat].add(v, [q[:, ::-1] for q in f], uv)
    top = F.pt(ph, h, 0.0)
    b["gold"].add(*tube(top, 1.9, 8))
    b["gold"].add(*tube(F.pt(ph, h - 5.5, 1.3), 0.7, 5))
    b["gold"].add(*tube(F.pt(ph, 0 * h, 0.0), 2.2, 8))
    b["gold"].add(*tube(F.pt(ph, 0 * h + 15.0, 1.3), 1.0, 6))
    if edge_pearl:
        pearls(b, F.pt(ph, h - 2.9, 2.0), 1.35)
    # 掐丝满地
    k = 9
    for i in range(k):
        p0 = -A * 0.92 + (i + 0.5) / k * 1.84 * A
        hh = H(p0) - 24
        if hh > 12:
            w = 2 * A * 0.92 / k * 95
            pl = F.place(p0, 17, 1.2)
            scroll_field(b, pl, w, hh, max(1, int(hh // 19)), 0.5)
    # 底沿：小绒球与珠相间
    n = int(npom * 1.5)
    for i, p0 in enumerate(np.linspace(-A * 0.97, A * 0.97, n)):
        c = F.pt(p0, 7.5, 3.0)
        pom(b, c, 4.6, poms[i % len(poms)])
    for i, p0 in enumerate(np.linspace(-A * 0.97, A * 0.97, n)[:-1] + A * 0.97 / (n - 1)):
        b["pearl"].add(*ball(F.pt(p0, 7.5, 2.2), 1.7, 8, 6))
    # 顶沿：颤簧绒球
    for i, p0 in enumerate(np.linspace(-A * 0.95, A * 0.95, npom)):
        base = F.pt(p0, H(p0), 0)
        n_ = unit(np.array([math.sin(p0) * 0.45, -math.cos(p0) * 0.35, 1.0]))
        spring_pom(b, base, n_, pr * (1.25 if i == npom // 2 else 1.0), pr * 0.8, poms[i % len(poms)])


def twin_dragons(b, F, y, span=0.72, r=4.4, pearl_y=None, pr=6.0, off=9.0):
    """二龙戏珠，贴在额子正面。"""
    for s in (1, -1):
        P = [F.pt(s * span * u, y + dy, off + 2.5 * math.sin(u * 9)) for u, dy in ((1.0, 2), (0.86, 13), (0.70, -3), (0.52, 11), (0.36, 0), (0.27, 9))]
        dragon(b, P, r, face=unit(F.pt(0, y + 9, off + 9) - P[-1]), hs=1.08)
    c = F.pt(0.0, y + 8 if pearl_y is None else pearl_y, off + 3)
    flame_pearl(b, c, pr)


def drape(b, D, mat, L=250, w0=1.15, folds=7, edge="gold", fringe=None, amp=7.0, z_out=0.18):
    """后兜 / 飘巾：从盔后垂下的缎片，竖向自然褶。"""
    ph = np.linspace(math.pi - w0, math.pi + w0, 70)
    top = D.pt(ph, 0.10, 2.0)
    u = np.linspace(0, 1, 34)
    rows = []
    for t in u:
        r = np.stack([np.sin(ph), -np.cos(ph), 0 * ph], -1)
        wave = amp * (t ** 0.8) * np.cos(np.linspace(0, folds * 2 * np.pi, len(ph)))
        p = top + r * (L * z_out * t ** 1.4 - 26 * np.sin(np.pi * min(1, t * 2.2)) * 0.5 + wave)[:, None]
        p[:, 2] = top[:, 2] * (1 - t) + (top[:, 2].min() - L) * t
        rows.append(p)
    R = np.array(rows)
    b[mat].add(*loft(R, False, us=4, vs=5))
    if edge:
        for q in (R[-1], R[:, 0], R[:, -1]):
            b[edge].add(*tube(q, 1.5, 6))
        for k in (0.90, 0.86):
            i = int(k * 33)
            b[edge].add(*tube(R[i] + unit(np.stack([np.sin(ph), -np.cos(ph), 0 * ph], -1)) * 0.8, 0.8, 5))
    if fringe:
        from hair import cards
        q = R[-1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        m = int(s[-1] / 1.7)
        x = np.linspace(0, s[-1], m)
        o = np.stack([np.interp(x, s, q[:, j]) for j in range(3)], 1)
        t = np.linspace(0, 1, 5)[None, :, None]
        P = o[:, None] + np.array([0, 0, -38.0]) * t + b.rs.randn(m, 1, 3) * 1.2 * t
        cards(b[f"hair_{fringe}"], P, 3.0, unit(o * [1, 1, 0]), b.rs, taper=0.8)
    return R


def side_wings(b, D, col="gold", L=250, tcol="yellow", s=1.0, phi=88, stone="ruby", pomcol="red"):
    """耳子：两侧透雕金翅，下垂珠串与长穗。"""
    for sd in (1, -1):
        p0 = sd * phi * DEG
        base = D.pt(p0, 0.06, 8)
        n = unit([sd, -0.25, 0.05])
        M = basis(n, at=base)
        P = lambda p: tf(p, M)
        for k, (a, l, w) in enumerate(((0.15, 66, 17), (0.55, 58, 15), (0.95, 46, 13), (-0.25, 52, 14))):
            pl = rot2(flame(w * s, l * s), a, 1, (0, 4))
            b[col].add(*pillow(pl, 2.4, lambda p, k=k: tf(p + [0, 0, 1.2 * (3 - k)], M)))
            wires(b, lambda p, k=k: tf(p + [0, 0, 1.2 * (3 - k) + 1.6], M), [rot2(np.stack([0 * np.linspace(0, 1, 8), np.linspace(6, l * s * 0.8, 8)], 1), a, 1, (0, 4))], 0.6)
        cui_flower(b, lambda p: tf(p + [0, 0, 6], M), 12 * s, "cui", 6)
        cabochon(b, lambda p: tf(p + [0, 0, 9], M), 4.6 * s, stone=stone, beads=12)
        pom(b, tf([[0, 30, 10]], M)[0], 7.0, pomcol)
        t0 = base + n * 7 + [0, -2, -8]
        pearls(b, spline([t0, t0 - [0, 0, 26]], 20), 2.1)
        cabochon(b, lambda p: tf(p, basis(n, at=t0 - [0, 0, 32])), 5.0, stone="jade", beads=10)
        tassel(b, t0 - [0, 0, 40], L, tcol, 6.5, True, 110, sway=(sd * 6, -10), w=2.0)


# ------------------------------------------------------------------ 关羽 · 夫子盔
def fuzi(b):
    D = dome(86, 107, 100)
    b["brocade_green"].add(*D.shell(us=10, vs=4))
    for k in range(12):  # 盔梁
        ph = (k + 0.5) * math.pi / 6
        b["gold"].add(*tube(D.pt(ph, np.linspace(0, 0.93, 30), 1.0), 1.1, 6))
    for v in (0.30, 0.62):
        b["gold"].add(*ring(D.around(v, 1.4), 1.4))
        pearls(b, np.vstack([D.around(v + 0.035, 1.6), D.around(v + 0.035, 1.6)[:1]]), 1.4, 5.0)
    for k in range(6):
        ph = math.pi * 0.5 + (k - 0) * math.pi / 5
        cui_flower(b, D.place(ph, 0.46, 1.5), 12, "cui", 5)
    F = Fan(D, 5, 0.10)
    A = 104 * DEG
    H = lambda p: 66 + 50 * math.cos(p * 0.86) ** 2 + 6.0 * math.cos(p * 9.0)
    ezi(b, F, H, A, "brocade_green", ("red", "yellow", "white"), 10.0, 15)
    twin_dragons(b, F, 30, 1.0, 6.4, pr=7.5)
    cabochon(b, F.place(0, 80, 2.0), 12, stone="mirror", beads=20)
    for s in (1, -1):
        cui_flower(b, F.place(s * 0.36, 76, 2.0), 13, "cui", 5)
        cui_flower(b, F.place(s * 0.70, 66, 2.0), 10, "cui_light", 6)
        cui_flower(b, F.place(s * 1.1, 52, 2.0), 13, "cui", 5)
        cui_flower(b, F.place(s * 1.5, 46, 2.0), 11, "cui_light", 5)
    # 顶：火焰托大红绒球
    top = D.pt(0, 0.999, 0)
    for k in range(8):
        a = k * math.pi / 4
        M = basis([math.cos(a), math.sin(a), 0.5], at=top + [math.cos(a) * 9, math.sin(a) * 9, 0])
        cui(b, lambda p: tf(p, M), lotus(13, 20), 2.0, 0.6, "cui")
    b["gold"].add(*tube([top, top + [0, 0, 26]], [5, 3], 10))
    pom(b, top + [0, -1, 48], 28, "red", 1300)
    pom(b, F.pt(0, 124, 6) + [0, -2, 16], 17, "red", 700)
    drape(b, D, "brocade_green", 215, 1.25, 7, "gold", "yellow")
    side_wings(b, D, L=330, tcol="yellow", s=1.0)


# ------------------------------------------------------------------ 包拯、曹操 · 相貂
def xiangdiao(b, square=True):
    D = dome(86, 107, 92, brim=brim_deg([(0, 16), (35, 14), (70, 3), (95, -5), (130, -16), (180, -22)]), power=2.35)
    b["gauze_black"].add(*D.shell(us=14, vs=5))
    b["gold"].add(*ring(D.around(0.0, 1.0), 2.4, 8))
    b["gold"].add(*ring(D.around(0.075, 1.2), 1.0))
    pearls(b, D.around(0.038, 1.4, 260, (-math.pi, math.pi)), 1.5, 4.6)
    # 后山：高起的方圆后冠
    w, d = 74, 40
    rows = []
    for z, s, dy in ((40, 0.98, 0), (90, 1.0, 0), (140, 1.0, -2), (166, 0.97, -4), (178, 0.90, -5), (183, 0.74, -6), (185, 0.4, -6)):
        a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        q = 2 / 3.4
        rows.append(np.stack([w * s * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** q, 58 + dy + d * s * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** q, np.full(96, z)], 1))
    R = np.array([spline(np.array(rows)[:, j], 34) for j in range(96)]).transpose(1, 0, 2)
    b["gauze_black"].add(*loft(R, True, False, True, us=10, vs=5))
    top = R[np.argmin(np.abs(R[:, 0, 2] - 172))]
    b["gold"].add(*ring(top, 1.6))
    for sd in (1, -1):  # 前后金线勾边
        e = np.array([(sd * 66, 19, 60), (sd * 67, 17.4, 110), (sd * 66, 15.6, 150), (sd * 58, 14, 168)])
        b["gold"].add(*tube(spline(e, 24), 1.3, 6))
    M = basis((0, -1, 0.04), at=(0, 16.6, 118))
    P = lambda p: tf(p, M)
    scr = vine(96, 8, 2, 8, 60)
    for dy, fl in ((26, 1), (2, -1)):
        wires(b, P, [l * [1, fl] + [-48, dy] for l in scr], 0.8, 0.8)
    # 帽正：如意金花托白玉，两侧小行龙
    F = Fan(D, 2, 0.02)
    pl = F.place(0, 30, 2.0)
    b["gold"].add(*pillow(star_flower(21, 8, 0.14, 64), 2.4, pl, 0.8, 0.3))
    cui_flower(b, F.place(0, 30, 4.0), 15, "cui", 8, layers=1)
    cabochon(b, F.place(0, 30, 6.5), 8.0, stone="jade", beads=16)
    for s in (1, -1):
        dragon(b, [F.pt(s * u, 24 + dy, 7) for u, dy in ((0.98, 0), (0.82, 11), (0.64, -1), (0.5, 9), (0.36, 3))], 3.6, face=unit([-s, -0.35, 0.25]))
        cui_flower(b, F.place(s * 1.22, 24, 2.5), 9, "cui_light", 5)
    pom(b, F.pt(0, 58, 10), 9.5, "red")
    for s in (1, -1):
        pom(b, F.pt(s * 0.24, 53, 9), 6.0, "yellow")
    # 帽翅
    for sd in (1, -1):
        root = np.array([sd * 70, 66, 84.0])
        rod = spline([root, root + [sd * 30, 5, 2], root + [sd * 62, 7, 6]], 16)
        b["gold"].add(*tube(rod, np.linspace(2.6, 1.8, 16), 8))
        b["ruby"].add(*ball(root, 5.0, 12, 8))
        LW = 250
        x = np.linspace(0, LW, 60)
        if square:
            hw = 21 * np.clip(x / 16, 0, 1) ** 0.5 * np.clip((LW - x) / 8, 0, 1) ** 0.35 * (0.86 + 0.14 * x / LW)
        else:
            hw = 27 * np.sin(np.pi * np.clip(x / LW, 0, 1) ** 0.72) ** 0.62
        spine = np.stack([rod[-1][0] + sd * x, rod[-1][1] + 0.00018 * x ** 2, rod[-1][2] + 0.00042 * x ** 2], 1)
        for off, fl in ((1.0, 1), (-1.0, -1)):
            G = np.stack([spine + np.array([0, -off - 2.0 * (1 - u * u), 0]) + np.stack([0 * x, 0 * x, u * hw], 1) for u in np.linspace(-1, 1, 9)], 0)
            v, f, uv = loft(G, False, us=8, vs=1.5)
            b["gauze_black"].add(v, f if fl * sd > 0 else [q[:, ::-1] for q in f], uv)
        edge = np.vstack([spine + np.stack([0 * x, 0 * x, hw], 1), (spine - np.stack([0 * x, 0 * x, hw], 1))[::-1]])
        b["gold"].add(*ring(edge, 1.5, 6))
        for sg in (1, -1):
            def Q(p, sg=sg):
                i = np.clip(p[:, 0] / LW * 59, 0, 59)
                c = np.stack([np.interp(i, np.arange(60), spine[:, j]) for j in range(3)], 1)
                return c + np.stack([0 * i, -sg * (3.0 + p[:, 2]), p[:, 1]], 1)
            wires(b, Q, [l + [22, 0] for l in vine(200, 7, 3, 7, 80)], 0.8, 0.3)
            for xx in (70, 135, 200):
                q = Q(np.array([[xx, 0, 1.0]]))[0]
                b["jade" if xx == 135 else "ruby"].add(*ball(q, 3.4, 10, 7, (1, 0.5, 1)))


# ------------------------------------------------------------------ 张飞、窦尔敦 · 扎巾盔
def zhajin(b, cloth="brocade_black", poms=("black", "white", "red"), accent="red", ribbon="brocade_black"):
    D = dome(86, 107, 96)
    # 扎巾：向后上方兜起的软巾，斜褶收成巾结
    n1, n2 = 120, 40
    ph = np.linspace(-np.pi, np.pi, n1, endpoint=False)
    v = np.linspace(0, 0.999, n2)
    P = D.pt(ph[None], v[:, None], 0)
    N = D.nrm(ph[None] + 0 * v[:, None], np.minimum(v[:, None], 0.97) + 0 * ph[None])
    bulge = 26 * np.exp(-((v[:, None] - 0.55) / 0.34) ** 2) * (0.35 + 0.65 * (0.5 - 0.5 * np.cos(ph[None]))) + 3.4 * np.sin(ph[None] * 9 + v[:, None] * 8) * np.sin(np.pi * v[:, None])
    P = P + N * (bulge + 1)[..., None]
    P[..., 2] += 30 * v[:, None] ** 2 * 1.0
    P[..., 1] += 16 * v[:, None] ** 2
    b[cloth].add(*loft(P, True, us=10, vs=5))
    top = P[-1].mean(0)
    # 巾顶：一朵层叠的软翅与大绒球
    for k in range(7):
        a = math.pi / 2 + (k - 3) * 0.5
        M = basis([0, -0.9, 0.35], at=top + [0, 4, -4], spin=a - math.pi / 2)
        pl = lotus(42, 80)
        b[cloth].add(*pillow(pl, 6, lambda p: tf(p, M)))
        b["gold"].add(*rim(pl, 1.1, lambda p: tf(p, M), 2.5))
    pom(b, top + [0, -18, 26], 27, accent, 1200)
    F = Fan(D, 5, 0.12)
    A = 98 * DEG
    H = lambda p: 58 + 46 * math.cos(p * 0.9) ** 2 + 8.0 * abs(math.cos(p * 5.5))
    ezi(b, F, H, A, cloth, poms, 10.5, 13)
    # 正中虎头纹金牌 + 双层点翠
    b["gold"].add(*pillow(ruyi(62, 62), 3.6, F.place(0, 20, 2.0), 0.8, 0.3))
    cui_flower(b, F.place(0, 52, 5.0), 19, "cui", 6)
    cabochon(b, F.place(0, 52, 9.0), 9.5, stone="ruby", beads=16)
    for s in (1, -1):
        dragon(b, [F.pt(s * u, 28 + dy, 8) for u, dy in ((1.22, -2), (1.03, 15), (0.82, -2), (0.64, 14), (0.46, 5))], 5.8, face=unit([-s, -0.4, 0.3]))
        cui_flower(b, F.place(s * 1.36, 28, 2.5), 10, "cui_light", 5)
        # 茨菇叶：两侧斜插的金叶
        M = basis([s * 0.5, -0.86, 0.1], at=F.pt(s * 0.9, H(0.9) - 4, -3), spin=-s * 0.35)
        for k, a in enumerate((-0.45, 0, 0.45)):
            pl = rot2(leaf(66 - abs(a) * 28, 20), a)
            cui(b, lambda p, k=k: tf(p + [0, 0, k * 0.8], M), pl, 2.0, 0.7, "cui" if k == 1 else "cui_light")
    side_wings(b, D, L=250, tcol="red" if accent == "red" else "yellow", s=0.9, pomcol=accent)
    # 脑后双飘带
    for s in (1, -1):
        c = spline([D.pt(math.pi - s * 0.14, 0.06, 4), D.pt(math.pi - s * 0.2, 0.0, 26) + [0, 0, -40], np.array([s * 52, 172, -170]), np.array([s * 60, 186, -330]), np.array([s * 74, 196, -470])], 60)
        w = np.linspace(20, 34, 60)
        t = np.linspace(0, 1, 60)
        cr = np.linspace(-1, 1, 9)
        R = np.stack([c + np.stack([u * w * np.cos(0.5 * t * s), u * w * np.sin(0.5 * t * s) * 0.6 + 5 * t * np.cos(u * 4 + t * 9), 0 * t - (abs(u) * -14 + 14) * (t > 0.99)], 1) for u in cr], 1)
        b[ribbon].add(*loft(R, False, us=1, vs=6))
        for q in (R[:, 0], R[:, -1], R[-1]):
            b["gold"].add(*tube(q, 1.0, 5))


# ------------------------------------------------------------------ 项羽 · 霸王盔
def bawang(b):
    D = dome(87, 108, 104)
    b["brocade_black"].add(*D.shell(us=10, vs=4))
    for k in range(16):
        ph = k * math.pi / 8
        b["gold"].add(*tube(D.pt(ph, np.linspace(0, 0.92, 30), 1.2), 1.4, 6))
    for v in (0.34, 0.66):
        b["gold"].add(*ring(D.around(v, 1.8), 2.0))
    for k in range(16):  # 盔瓣之间的火焰片
        ph = (k + 0.5) * math.pi / 8
        b["gold"].add(*pillow(flame(17, 34), 2.0, D.place(ph, 0.37, 1.0)))
        b["ruby"].add(*ball(D.pt(ph, 0.30, 2), 2.6, 9, 6))
    F = Fan(D, 6, 0.10)
    A = 102 * DEG
    H = lambda p: 70 + 52 * max(0, math.cos(p * 0.95)) ** 2 + 9.0 * abs(math.cos(p * 5.0))
    ezi(b, F, H, A, "brocade_black", ("yellow", "red", "black"), 10.5, 13)
    twin_dragons(b, F, 34, 1.05, 7.0, off=11, pr=8)
    b["gold"].add(*pillow(lotus(66, 52), 3.4, F.place(0, 66, 2.0), 0.8, 0.3))
    cabochon(b, F.place(0, 90, 5.0), 12.0, stone="mirror", beads=18)
    for s in (1, -1):
        cui_flower(b, F.place(s * 0.46, 82, 2.5), 13, "cui", 6)
        cui_flower(b, F.place(s * 1.25, 54, 2.5), 13, "cui", 6)
    # 盔顶：莲座、三尖戟、红缨
    top = D.pt(0, 0.999, 0)
    for k in range(10):
        a = k * math.pi / 5
        M = basis([math.cos(a), math.sin(a), 0.45], at=top + [math.cos(a) * 12, math.sin(a) * 12, -1])
        b["gold"].add(*pillow(lotus(12, 22), 2.2, lambda p: tf(p, M)))
    prof = [(12, 0), (6, 8), (10, 14), (5, 20), (8, 27), (3.6, 34), (3.2, 52)]
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    pr = spline(np.array(prof, float), 40)
    b["gold"].add(*loft(np.stack([np.stack([np.cos(a) * r, np.sin(a) * r, np.full(20, z)], 1) + top for r, z in pr]), True))
    M = basis((0, -1, 0), at=top + [0, 0, 52])
    b["gold"].add(*pillow(leaf(56, 15), 4.0, lambda p: tf(p - [0, 0, 1], M)))
    for s in (1, -1):
        q = spline([(0, 4), (s * 15, 8), (s * 20, 22), (s * 16, 38)], 18)
        b["gold"].add(*tube(tf(T3(q), M), np.linspace(3.2, 0.5, 18), 7))
    pom(b, top + [0, 0, 46], 17, "red", 700)
    n = 260
    rs = b.rs
    an = rs.uniform(0, 2 * np.pi, n)
    d = np.stack([np.cos(an), np.sin(an), 0 * an], 1)
    t = np.linspace(0, 1, 11)[None, :, None]
    P = top + [0, 0, 44] + d[:, None] * (rs.uniform(26, 48, n)[:, None, None] * np.sin(t * 1.9) ** 0.8 * 1.0) + np.array([0, 0, 1.0]) * (10 * np.sin(t * 3.1) - rs.uniform(70, 110, n)[:, None, None] * t ** 1.8)
    hair.cards(b["hair_redtassel"], P, 4.0, unit(d + [0, 0, 0.4]), rs)
    drape(b, D, "brocade_black", 205, 1.25, 7, "gold", "yellow")
    side_wings(b, D, L=290, tcol="yellow", s=1.1, pomcol="yellow")


# ------------------------------------------------------------------ 孙悟空 · 紫金冠（翎子、狐尾）
def zijin(b):
    D = dome(83, 104, 92)
    v = D.shell(us=8, vs=3)
    b["brocade_purple"].add(*v)
    # 发髻座与束发金冠
    top = D.pt(0, 0.999, 0) + [0, 6, 0]
    pr = spline(np.array([(40, -8), (38, 6), (33, 16), (36, 26), (30, 40), (22, 50), (10, 56), (0.5, 58)], float), 40)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    b["gold"].add(*loft(np.stack([np.stack([np.cos(a) * r * (1 + 0.05 * np.cos(8 * a)), np.sin(a) * r * (1 + 0.05 * np.cos(8 * a)), np.full(48, z)], 1) + top for r, z in pr]), True))
    for k in range(8):
        an = k * math.pi / 4 + math.pi / 8
        M = basis([math.cos(an), math.sin(an), 0.15], at=top + [math.cos(an) * 36, math.sin(an) * 36, 6])
        cui(b, lambda p: tf(p, M), lotus(22, 36), 2.4, 0.8, "cui")
        b["ruby"].add(*ball(tf([[0, 14, 3]], M)[0], 3.0, 10, 7))
    pom(b, top + [0, -2, 72], 17, "red", 700)
    b["gold"].add(*tube([top + [0, 0, 55], top + [0, 0, 66]], 2.5, 8))
    F = Fan(D, 5, 0.12)
    A = 100 * DEG
    H = lambda p: 52 + 46 * max(0, math.cos(p * 0.95)) ** 3 + 11 * abs(math.cos(p * 4.5))
    ezi(b, F, H, A, "brocade_gold", ("red", "yellow", "red"), 10.0, 13)
    twin_dragons(b, F, 30, 1.05, 6.2, pr=7.5)
    cabochon(b, F.place(0, 76, 2.5), 9.5, stone="jade", beads=14)
    for s in (1, -1):
        cui_flower(b, F.place(s * 0.44, 66, 2.5), 12, "cui", 5)
        cui_flower(b, F.place(s * 1.2, 44, 2.5), 12, "cui", 5)
    # 翎子：插在冠后两侧的翎管里，先上扬、后甩弯
    for s in (1, -1):
        base = D.pt(s * 0.62, 0.62, 3) + [0, 16, 0]
        d = unit([s * 0.30, 0.12, 1])
        b["gold"].add(*tube([base - d * 6, base + d * 36], [5.0, 3.6], 12))
        for q in (0, 18, 34):
            b["gold"].add(*ball(base + d * q, 5.8, 12, 8, (1, 1, 0.6)))
        pom(b, base + d * 42, 9, "white")
        hair.lingzi(b, base + d * 30, [(0, 0, 0), (s * 40, 10, 190), (s * 105, 70, 430), (s * 205, 220, 640), (s * 330, 450, 740), (s * 440, 690, 690), (s * 505, 880, 540)], 30)
    # 狐尾：从两鬓搭到胸前
    for s in (1, -1):
        c = D.pt(s * 92 * DEG, 0.02, 8)
        cui_flower(b, lambda p: tf(p, basis([s, -0.3, 0], at=c + [s * 3, 0, 0])), 13, "cui", 6)
        pom(b, c + [s * 9, -3, 2], 6.5, "red")
        hair.fur_tube(b, [c + [s * 2, 0, -8], c + [s * 16, -10, -70], c + [s * 20, -46, -170], c + [s * 4, -84, -290], c + [-s * 6, -96, -420]], [5, 17, 20, 21, 17, 4], "white", 13, 20, 5.0)
    # 冠后短帔
    drape(b, D, "brocade_gold", 120, 1.05, 5, "gold", "red", 5)


# ------------------------------------------------------------------ 杨贵妃 · 凤冠（点翠头面、片子、流苏）
def pianzi(b, sh):
    """贴片子：额前七个小弯，两鬓大绺，乌黑油亮。"""
    for k in range(7):
        phi = (k - 3) * 0.235
        th = (62 + 2.6 * abs(k - 3) ** 1.35) * DEG
        c, n = sh.surf(th, phi, 1.0)
        M = basis(n, at=c)
        t = np.linspace(0, 1, 40)
        a = np.pi / 2 + t * 2.15 * np.pi * (1 if k <= 3 else -1)
        r = 9.0 * (1 - 0.80 * t)
        sp = np.stack([np.cos(a) * r, np.sin(a) * r, 1.2 * np.sin(np.pi * t)], 1)
        q = np.vstack([[[0, 20, 0], [0, 14, 0.6]], sp + [0, 0, 0]])
        w = np.r_[[5.2, 5.2], 5.0 * (1 - 0.55 * t)]
        b["lacquer_hair"].add(*tube(tf(spline(q, 54), M), np.interp(np.linspace(0, 1, 54), np.linspace(0, 1, len(w)), w), 10, flat=0.45, up=n))
    for s in (1, -1):  # 大绺：自鬓角贴面而下，收尖于颌侧
        pts, ws = [], []
        for th, ph, w in ((52, 0.80, 15), (66, 0.85, 18), (80, 0.87, 18), (94, 0.86, 16), (107, 0.84, 12), (117, 0.84, 7), (124, 0.88, 1.2)):
            p, n = sh.surf(th * DEG, s * ph, 1.2)
            pts.append(np.r_[p, n])
            ws.append(w)
        P = spline(np.array(pts), 50)
        w = np.interp(np.linspace(0, 1, 50), np.linspace(0, 1, 7), ws)
        T = unit(np.gradient(P[:, :3], axis=0))
        N = unit(P[:, 3:])
        S = np.cross(T, N)
        a = np.linspace(0, np.pi, 13)
        # 片子表面带细密的梳痕
        R = P[:, None, :3] + S[:, None] * (np.cos(a)[None, :, None] * w[:, None, None]) + N[:, None] * ((np.sin(a)[None, :, None] ** 0.7) * np.minimum(5.0, w[:, None, None] * 0.5) + 0.25 * np.cos(np.arange(13) * np.pi)[None, :, None])
        b["lacquer_hair"].add(*loft(R, False))
        b["lacquer_hair"].add(*(lambda q: (q[0], [f[:, ::-1] for f in q[1]], q[2]))(loft(R, False)))


def fengguan(b, sh):
    D = dome(84, 105, 96, brim=brim_deg([(0, 22), (35, 19), (70, 8), (95, -2), (130, -12), (180, -16)]))
    b["lacquer_hair"].add(*D.shell())
    F = Fan(D, 5, 0.16, 0.0014)
    A = 108 * DEG
    # 冠圈：金底点翠如意头，上下珠边
    ph = np.linspace(-A, A, 150)
    b["gold"].add(*loft(F.pt(ph[None], np.linspace(0, 15, 4)[:, None], 0), False))
    b["gold"].add(*tube(F.pt(ph, 0, 0), 1.6, 7))
    b["gold"].add(*tube(F.pt(ph, 15, 0), 1.4, 7))
    pearls(b, F.pt(ph, -2.6, 1.0), 2.0)
    pearls(b, F.pt(ph, 17.4, 0.6), 1.7)
    for i, p in enumerate(np.linspace(-A * 0.94, A * 0.94, 17)):
        cui(b, F.place(p, 1.2, 0.8), ruyi(12.5, 12.5), 1.6, 0.45, "cui" if i % 2 == 0 else "cui_light")
        b["ruby" if i % 2 else "pearl"].add(*ball(F.pt(p, 6.8, 3), 1.7, 8, 6))
    # 三层点翠花丛，各带颤簧
    for tier, (y, off, n, r, amp) in enumerate(((27, 5, 13, 11.5, 0.98), (46, 9, 11, 12.5, 0.92), (66, 11, 9, 12.0, 0.80))):
        for i, p in enumerate(np.linspace(-A * amp, A * amp, n)):
            base = D.pt(p, 0.10 + tier * 0.13, 2)
            c = F.pt(p, y, off)
            spring(b, base, c)
            nn = unit(F.nrm(p, y) + [0, 0, 0.18 + 0.16 * tier])
            M = basis(nn, at=c)
            kind = (i + tier) % 3
            if kind == 0:
                cui_flower(b, lambda q: tf(q, M), r, "cui", 5, center="ruby")
            elif kind == 1:
                cui_flower(b, lambda q: tf(q, M), r, "cui_light", 6)
            else:
                for a in (-0.7, 0, 0.7):
                    cui(b, lambda q: tf(q, M), rot2(leaf(r * 1.35, r * 0.62, 16), a, 1, (0, -r * 0.4)), 1.4, 0.4, "cui")
                b["pearl"].add(*ball(tf([[0, -r * 0.3, 2]], M)[0], 2.6, 10, 7))
    # 九凤：正中大凤，左右各二小凤
    beak = phoenix(b, basis((0, -1, 0.22), at=F.pt(0, 74, 16)), 1.22)
    for s in (1, -1):
        for p, y, sc, sp in ((0.62, 70, 0.72, -0.18), (1.18, 58, 0.66, -0.34)):
            q = phoenix(b, basis(unit(F.nrm(s * p, y) + [0, 0, 0.15]), at=F.pt(s * p, y, 16), spin=s * sp), sc, "cui" if p < 1 else "cui_light")
            strung(b, q, 34, 1.5)
    strung(b, beak, 46, 1.9)
    # 红绒球点缀
    for p, y, r in ((0.30, 92, 7.5), (0.88, 86, 7.0), (1.48, 62, 6.5), (0, 122, 9.5)):
        for s in ((1, -1) if p else (1,)):
            c = F.pt(s * p, y, 6)
            spring(b, D.pt(s * p, 0.5, 0), c)
            pom(b, c, r, "red")
    # 顶部后排：大朵点翠牡丹
    for p in (-0.5, 0.5, -1.2, 1.2, -2.1, 2.1, math.pi):
        M = basis(unit(D.nrm(p, 0.72)), at=D.pt(p, 0.70, 14))
        cui_flower(b, lambda q: tf(q, M), 17, "cui", 7, layers=3, center="ruby")
    # 额前珠帘
    for i, p in enumerate(np.linspace(-0.92, 0.92, 21)):
        o = F.pt(p, -3, 2.5)
        L = 17 + 6 * math.cos(p * 1.6) + (3 if i % 2 else 0)
        pearls(b, [o, o - [0, 0, L]], 1.35)
        b["ruby" if i % 2 else "jade"].add(*ball(o - [0, 0, L + 2.6], 2.2, 9, 7, (0.8, 0.8, 1.2)))
    # 两侧挑子：凤首衔长珠串，末缀红穗
    for s in (1, -1):
        o = F.pt(s * 78 * DEG, 40, 26)
        spring(b, D.pt(s * 80 * DEG, 0.2, 2), o)
        cui_flower(b, lambda q: tf(q, basis([s * 0.8, -0.6, 0.1], at=o)), 13, "cui", 6, center="ruby")
        for j in range(3):
            q0 = o + [s * (j - 1) * 4, -(1 - abs(j - 1)) * 5, -8]
            q = spline([q0, q0 + [s * 3, -5, -90], q0 + [s * 2, -12, -200 - 16 * (1 - abs(j - 1))]], 60)
            pearls(b, q, 1.9)
            for k in (18, 38):
                b["ruby" if k == 18 else "jade"].add(*ball(q[k], 3.3, 10, 7))
        tassel(b, q0 + [-s * 4, -8, -222], 95, "redtassel", 5.5, True, 80, w=1.6)
        # 耳坠
        e = np.array([s * 79, 6, -42.0])
        cui_flower(b, lambda q: tf(q, basis([s, -0.5, 0], at=e)), 6.5, "cui", 5)
        pearls(b, [e - [0, 0, 5], e - [0, 0, 22]], 1.6)
        b["jade"].add(*ball(e - [0, 0, 29], 5.0, 14, 10, (0.75, 0.75, 1.35)))
    # 脑后：扁圆发髻，点翠压发一圈，乌黑线尾子贴颈垂背
    b["lacquer_hair"].add(*ball((0, 100, 18), 1, 32, 20, (56, 28, 50)))
    for k in range(9):
        a = 2 * math.pi * k / 9 + math.pi / 2
        c = np.array([math.cos(a) * 47, 106 + 8 * abs(math.sin(a)) ** 2, 18 + math.sin(a) * 41])
        M = basis([math.cos(a) * 0.45, 1, math.sin(a) * 0.4], at=c)
        cui_flower(b, lambda q: tf(q, M), 13, "cui" if k % 2 else "cui_light", 6)
    for k in range(5):
        M = basis([0, 1, 0.05], at=(0, 127, 18), spin=k * 1.2566)
        cui(b, lambda q: tf(q, M), rot2(leaf(25, 15, 18), 0), 1.8, 0.5, "cui")
    cabochon(b, lambda q: tf(q, basis([0, 1, 0.05], at=(0, 130, 18))), 7, stone="ruby", beads=14)
    n = 460
    rs = b.rs
    x = rs.uniform(-1, 1, n)
    t = np.linspace(0, 1, 24)[None]
    z = 4 - 700 * t * rs.uniform(0.9, 1, (n, 1))
    yc = np.interp(z, [-700, -300, -250, -200, -150, -90, -30, 10], [172, 166, 160, 140, 112, 98, 98, 104])
    w = np.interp(z, [-700, -260, -160, -60, 10], [26, 36, 38, 34, 30])
    ly = rs.uniform(0, 1, (n, 1))
    P = np.stack([x[:, None] * w, yc + (4 + 9 * ly) * np.sqrt(np.clip(1 - x[:, None] ** 2, 0, 1)), z], -1)
    hair.cards(b["hair_black"], P, 6.0, unit(np.stack([x * 0.9, np.ones(n), 0.2 + 0 * x], 1)), rs, twist=0.3)


def strung(b, o, L, r):
    """凤喙所衔珠滴。"""
    pearls(b, [o, o - [0, 0, L]], r)
    b["ruby"].add(*ball(o - [0, 0, L + r * 2.4], r * 1.9, 10, 8, (0.75, 0.75, 1.3)))


HG = dict(
    guanyu=lambda b, sh: fuzi(b),
    baozheng=lambda b, sh: xiangdiao(b, True),
    caocao=lambda b, sh: xiangdiao(b, False),
    zhangfei=lambda b, sh: zhajin(b),
    douerdun=lambda b, sh: zhajin(b, "brocade_blue", ("yellow", "white", "red"), "red", "brocade_blue"),
    sunwukong=lambda b, sh: zijin(b),
    xiangyu=lambda b, sh: bawang(b),
    yangguifei=fengguan,
)
