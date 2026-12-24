"""衣片刺绣。贴图坐标 = 平面剪裁的衣片坐标（毫米，肩线 y=0，下摆朝 -y）。"""
import math
import os
import sys
import numpy as np
from atelier import Art, brush, curve, xf, mirror, rgb, sheet, ROOT
from motif import *  # noqa: F401,F403
from motif import GO, GO_L, GO_D, BLUES, GREENS, REDS, PINKS, YELS, VIOS, GEMS, gold, silk, put_polys, circ

sys.path.insert(0, os.path.join(ROOT, "blender"))
from pattern import MANG, NVMANG, HOUYI, body_half  # noqa: E402


def ground(a, c1, amp=0.10, unit=34.0):
    """缎地：斜纹 + 暗云纹提花。"""
    X, Y = a.grid()
    tw = 0.5 + 0.5 * np.sin((X + Y) * 2 * np.pi / 1.7)
    a.Hh += tw * 0.12
    u, v = X / unit, Y / unit
    r = np.hypot((u + 0.5 * (np.floor(v) % 2)) % 1 - 0.5, v % 1 - 0.5)
    m = np.clip((0.06 - np.abs(r - 0.36)) / 0.02, 0, 1) + np.clip((0.05 - np.abs(r - 0.18)) / 0.02, 0, 1)
    m = np.clip(m, 0, 1) * 0.42
    a.C = a.C * (1 - m[..., None]) + rgb(c1) * m[..., None]
    a.R += m * 0.16
    a.C *= (1 + 0.05 * (tw - 0.5) + 0.02 * a.noise(60, 2))[..., None]


def scatter_clouds(a, region, n, avoid, rs, s=(0.8, 1.15), tones=GEMS, mind=92, sym_=True):
    pts = []
    for _ in range(9000):
        if len(pts) >= n:
            break
        p = region(rs)
        if p is None:
            continue
        if any(math.hypot(p[0] - q[0], p[1] - q[1]) < q[2] + 34 for q in avoid):
            continue
        if any(math.hypot(p[0] - q[0], p[1] - q[1]) < mind for q in pts):
            continue
        pts.append(p)
    for i, p in enumerate(pts):
        k = rs.uniform(*s)
        fl = rs.rand() < 0.5
        r = rs.uniform(-0.25, 0.25)
        cloud(a, p, k, r, fl, tones[i % len(tones)])
        if sym_ and p[0] > 45:
            cloud(a, (-p[0], p[1]), k, -r, not fl, tones[i % len(tones)])


def collar_band(a, P, col="#1c1712"):
    """圆领与大襟镶边：黑地金回纹。"""
    r = P["neck"]
    t = np.linspace(np.pi, 2 * np.pi, 60)
    arc = np.stack([np.cos(t) * (r + 20), np.sin(t) * (P["neck_d"] + 20)], 1)
    for w, c, kw in ((46, GO, gold), (40, col, silk)):
        a.stroke(arc, w, c, smooth=False, h=0.9, **kw)
    for k in range(3, 57, 4):
        a.dot(arc[k], 5.5, GO_L, h=1.4, **gold)
        a.dot(arc[k], 2.6, REDS[1] if k % 8 else GREENS[1], h=1.6, **silk)


def cuff_sea(a, P, sx, w=150, tones=None):
    x1 = P["span"]
    y0, y1 = -P["cuff"] - 30, 30
    f = lambda p: np.stack([sx * (x1 - np.asarray(p)[:, 1]), (y0 + y1) / 2 + np.asarray(p)[:, 0]], 1)
    H = (y1 - y0) / 2
    sea(a, f, -H, H, w, [(-H * 0.52, w * 0.62), (0, w * 0.78), (H * 0.52, w * 0.62)], tones)


def mang(name, base, dark, roundel, seed):
    P = MANG
    a = Art(4096, 4096, 2 * P["span"] + 40, P["len"] + 80, -P["span"] - 20, -P["len"] - 40, base, 0.42)
    ground(a, dark)
    rs = np.random.RandomState(seed)
    D = [(0, -365, 168), (215, -835, 132), (-215, -835, 132), (300, -118, 112), (-300, -118, 112), (550, -200, 112), (-550, -200, 112), (0, -905, 84)]

    def reg(r):
        x, y = r.uniform(0, P["span"] - 170), r.uniform(-P["len"] + 330, -25)
        hw = body_half(P, y)
        ok = x < hw - 25 or (y > -P["cuff"] + 25 and x > 0)
        if math.hypot(x, y) < P["neck"] + 75:
            ok = False
        return (x if x > 45 else 0.0, y) if ok else None
    scatter_clouds(a, reg, 46, D, rs)
    for i, (x, y, r) in enumerate(D[:-1]):
        round_dragon(a, (x, y), r, i, flip=x < 0, ground=roundel)
    x, y, r = D[-1]
    for k in range(8):
        flame_(a, (x, y), 1.25, k * np.pi / 4, YELS if k % 2 else REDS)
    a.dot((x, y), 30, GO, h=1.4, **gold)
    a.dot((x, y), 25, REDS[1], h=1.6, **silk)
    a.dot((x - 6, y + 7), 8, "#ffd9c8", h=1.8, **silk)
    hw = body_half(P, -P["len"]) + 25
    f = lambda p: np.asarray(p, float) + [0, -P["len"]]
    sea(a, f, -hw, hw, 300, [(-400, 200), (-215, 170), (0, 262), (215, 170), (400, 200)])
    for s in (1, -1):
        cuff_sea(a, P, s, 150)
    collar_band(a, P)
    a.save(name, nstr=2.6, nblur=0.7)


def nvmang():
    P = NVMANG
    a = Art(4096, 4096, 2 * P["span"] + 40, P["len"] + 80, -P["span"] - 20, -P["len"] - 40, "#e0a11c", 0.42)
    ground(a, "#b87c0c")
    rs = np.random.RandomState(8)
    D = [(0, -330, 150), (190, -640, 95), (-190, -640, 95), (275, -110, 92), (-275, -110, 92), (540, -170, 100), (-540, -170, 100)]
    a.fill(circ((0, -330), 160, 90), "#c5202e", smooth=False, h=0.2, stitch=(0.7, 1.2, 0.5), rough=0.5, metal=0)
    a.stroke(circ((0, -330), 160, 90), 3.0, GO_L, smooth=False, closed=True, h=1.0, **gold)
    for k in range(6):
        an = 0.5 + k * np.pi / 3
        peony(a, (math.cos(an) * 122, -330 + math.sin(an) * 122), 30, k, (PINKS, YELS, VIOS)[k % 3])
    phoenix2d(a, (0, -322), 1.18)
    peony(a, (0, -640), 62, 0.2, REDS)
    for i, (x, y, r) in enumerate(D[1:3]):
        phoenix2d(a, (x, y + 8), 0.98, flip=x > 0)
    for i, (x, y, r) in enumerate(D[3:]):
        peony(a, (x, y), r * 0.66, i, (PINKS, REDS)[i // 2 % 2])

    def reg(r):
        x, y = r.uniform(0, P["span"] - 150), r.uniform(-P["len"] + 270, -25)
        ok = x < body_half(P, y) - 25 or y > -P["cuff"] + 25
        return (x if x > 45 else 0.0, y) if ok and math.hypot(x, y) > P["neck"] + 70 else None
    scatter_clouds(a, reg, 30, D + [(0, -640, 90)], rs, (0.6, 0.85), (BLUES, GREENS, VIOS, PINKS), 84)
    hw = body_half(P, -P["len"]) + 25
    f = lambda p: np.asarray(p, float) + [0, -P["len"]]
    sea(a, f, -hw, hw, 240, [(-340, 150), (-175, 135), (0, 210), (175, 135), (340, 150)], [(BLUES, PINKS, GREENS, YELS)])
    for s in (1, -1):
        cuff_sea(a, P, s, 125, [(BLUES, PINKS, GREENS, YELS)])
    collar_band(a, P, "#7c1022")
    a.save("nvmang", nstr=2.6, nblur=0.7)


def houyi():
    """猴衣：杏黄缎地绣旋毛纹，领袖黑缎镶边。"""
    P = HOUYI
    a = Art(3072, 3072, 2 * P["span"] + 40, P["len"] + 80, -P["span"] - 20, -P["len"] - 40, "#e6a01d", 0.45)
    ground(a, "#c27a10", unit=26)
    rs = np.random.RandomState(4)
    for iy, y in enumerate(np.arange(-P["len"] + 40, -8, 44)):
        for x in np.arange(0, P["span"] - 40, 48) + (iy % 2) * 24:
            for s in ((1, -1) if x > 4 else (1,)):
                c = np.array([s * x, y])
                t = np.linspace(0, 1, 26)
                an = s * (t * 1.35 * 2 * np.pi) + 0.8
                sp = c + np.stack([np.cos(an) * 14 * (1 - .82 * t), np.sin(an) * 14 * (1 - .82 * t)], 1)
                a.stroke(sp, brush(5.4, 0.05, 0.6), "#6a2f0c", smooth=False, h=0.8, stitch=(1, 1.3, 0.8), **silk)
                a.stroke(sp, brush(2.2, 0.05, 0.6), GO_L, smooth=False, h=1.2, **gold)
                for k in range(5):
                    g = an[0] + s * (0.3 + k * 0.9)
                    o = c + np.array([math.cos(g), math.sin(g)]) * 15
                    a.stroke([o, o + [math.cos(g + s * .5) * 6, math.sin(g + s * .5) * 6], o + [math.cos(g + s * 1.0) * 12, math.sin(g + s * 1.0) * 12]], brush(2.6, 0, 0.8), "#8a4410", h=0.7, **silk)
    t = np.linspace(np.pi, 2 * np.pi, 50)
    for w, c, kw in ((40, GO, gold), (33, "#141014", silk)):
        a.stroke(np.stack([np.cos(t) * (P["neck"] + 16), np.sin(t) * (P["neck_d"] + 16)], 1), w, c, smooth=False, h=0.9, **kw)
        a.stroke([(0, -P["neck_d"]), (0, -P["len"] - 40)], w, c, smooth=False, h=0.9, **kw)
        for s in (1, -1):
            a.stroke([(s * (P["span"] - 14), 40), (s * (P["span"] - 14), -P["cuff"] - 60)], w * 1.4, c, smooth=False, h=0.9, **kw)
        a.stroke([(-600, -P["len"] + 14), (600, -P["len"] + 14)], w * 1.4, c, smooth=False, h=0.9, **kw)
    for y in np.arange(-P["len"] + 60, -P["neck_d"] - 20, 34):
        a.dot((0, y), 7, GO_L, h=1.6, **gold)
        a.dot((0, y), 3.4, REDS[1], h=1.8, **silk)
    a.save("houyi", nstr=2.6, nblur=0.7)


def tiger():
    a = Art(2048, 1024, 1200, 420, 0, 0, "#e88a1e", 0.6)
    X, Y = a.grid()
    a.glow((600, 0), 700, 150, "#fff0cf", 0.0)
    n = a.noise(3, 1) * 0.04 + a.noise(26, 2) * 0.05
    a.C *= (1 + n)[..., None]
    a.Hh += a.noise(1.2, 5) * 0.4
    rs = np.random.RandomState(2)
    for r in range(8):
        for k in range(9):
            x, y = k * 140 + (r % 2) * 70 + rs.uniform(-12, 12), 30 + r * 52 + rs.uniform(-6, 6)
            for s in (1, -1):
                L = rs.uniform(48, 66)
                a.stroke([(x + s * 4, y), (x + s * L * 0.5, y + rs.uniform(6, 14)), (x + s * L, y + rs.uniform(-10, 2))], brush(rs.uniform(12, 19), 0.3, 0.6), "#1c100a", h=0.5, rough=0.6, metal=0)
                a.stroke([(x + s * L * 0.55, y + 10), (x + s * L * 0.75, y + 22), (x + s * L * 0.98, y + 19)], brush(8, 0.2, 0.7), "#1c100a", h=0.5, rough=0.6, metal=0)
    w = np.clip((46 - Y) / 30, 0, 1)[..., None] * 0.8
    a.C = a.C * (1 - w) + rgb("#fbeed0") * w
    a.save("tiger", nstr=2.0, nblur=0.8)


def border(a, x0, x1, y0, y1, bands):
    """矩形镶边：bands 为 (宽, 颜色, 金?) 由外向内。"""
    d = 0
    for w, c, g in bands:
        for q in ([(x0 + d, y0 + d), (x1 - d, y0 + d), (x1 - d, y0 + d + w), (x0 + d, y0 + d + w)], [(x0 + d, y1 - d - w), (x1 - d, y1 - d - w), (x1 - d, y1 - d), (x0 + d, y1 - d)],
                  [(x0 + d, y0 + d), (x0 + d + w, y0 + d), (x0 + d + w, y1 - d), (x0 + d, y1 - d)], [(x1 - d - w, y0 + d), (x1 - d, y0 + d), (x1 - d, y1 - d), (x1 - d - w, y1 - d)]):
            a.fill(np.array(q, float), c, smooth=False, h=0.9, stitch=None if g else (0.8, 1.3, 0.6), **(gold if g else silk))
        d += w
    return d


def kao():
    """靠身：黑缎满绣鱼鳞甲（四方连续片）。"""
    a = Art(2048, 2048, 360, 360, 0, 0, "#141114", 0.45)
    scales(a, 0, 360, -20, 380, 30, ("#17131a", "#3a2f45", GO))
    a.save("kao", nstr=2.8, nblur=0.8)
    # 靠腿 / 靠牌
    a = Art(2048, 3072, 360, 560, 0, 0, "#141114", 0.45)
    scales(a, 50, 310, 150, 540, 26, ("#17131a", "#3a2f45", GO))
    f = lambda p: np.asarray(p, float) + [180, 40]
    a.fill(np.array([(0, 0), (360, 0), (360, 160), (0, 160)], float), "#141114", smooth=False, **silk)
    sea(a, f, -150, 150, 122, [(-95, 62), (0, 96), (95, 62)])
    round_dragon(a, (180, 318), 98, 3, ground="#5c0d14")
    border(a, 0, 360, 0, 560, [(5, GO, 1), (16, "#b3161f", 0), (3, GO_L, 1), (12, BLUES[1], 0), (3, GO, 1), (3, "#f5efe0", 0)])
    for x in np.arange(18, 350, 27):
        for y in (13, 547):
            a.dot((x, y), 4.6, GO_L, h=1.6, **gold)
    for y in np.arange(40, 540, 27):
        for x in (13, 347):
            a.dot((x, y), 4.6, GO_L, h=1.6, **gold)
    a.save("kao_panel", nstr=2.8, nblur=0.8)
    # 靠肚：海水 + 大虎头
    a = Art(2048, 1536, 480, 360, -240, 0, "#8d0f18", 0.45)
    ground(a, "#6a0810")
    f = lambda p: np.asarray(p, float)
    sea(a, f, -225, 225, 96, [(-150, 66), (0, 50), (150, 66)])
    tiger_face(a, (0, 188), 1.75)
    for s in (1, -1):
        cloud(a, (s * 165, 290), 1.1, 0, s > 0, BLUES)
        cloud(a, (s * 175, 190), 0.95, 0.1 * s, s < 0, GREENS)
    border(a, -240, 240, 0, 360, [(5, GO, 1), (14, "#17131a", 0), (3, GO_L, 1), (9, BLUES[1], 0), (3, GO, 1)])
    a.save("kao_belly", nstr=2.8, nblur=0.8)
    # 靠旗：三角，旗杆边在左（x=0），尖朝下外侧
    a = Art(2048, 2048, 420, 620, 0, 0, "#141114", 0.45)
    ground(a, "#2a2030", unit=30)
    tri = lambda d: np.array([(d, 620 - d * 1.0), (420 - d * 2.2, 620 - d), (d, 40 + d * 1.9)], float)
    for d, c, kw in ((0, GO, gold), (6, "#b3161f", silk), (24, GO_L, gold), (27, BLUES[1], silk), (39, GO, gold), (42, "#141114", silk)):
        a.fill(tri(d), c, smooth=False, h=0.9, stitch=(0.8, 1.3, 0.5) if kw is silk else None, **kw)
    run_dragon(a, [(66, 200), (102, 262), (72, 330), (118, 392), (186, 360), (232, 420), (190, 476), (118, 470), (112, 520)], 34, 0.86, (140, 522), out=1)
    for x, y, s, t in ((262, 566, 0.85, BLUES), (92, 250, 0.45, REDS), (262, 486, 0.6, GREENS), (68, 418, 0.42, VIOS)):
        cloud(a, (x, y), s, 0.1, False, t)
    a.save("kao_flag", nstr=2.8, nblur=0.8)


def tiger_face(a, c, s):
    """靠肚虎头：王字、环眼、獠牙。"""
    T = lambda p: xf(p, s, 0, c)
    F = lambda h, col, z=1.2, **k: a.fill(T(sym(h)), col, smooth=False, h=z, **k)
    for k in range(13):
        an = -0.55 + k * (np.pi + 1.1) / 12
        o = np.array([math.cos(an) * 46, math.sin(an) * 40])
        flame_(a, T([o])[0], 0.95 * s, an - np.pi / 2, (GREENS, BLUES)[k % 2])
    F([(0, 46), (18, 44), (40, 34), (50, 12), (48, -14), (36, -36), (18, -46), (0, -48)], GO, 1.0, **gold)
    F([(0, 43), (17, 41), (38, 31), (47, 11), (45, -13), (34, -33), (17, -43), (0, -45)], "#e8891f", 1.4, stitch=(1.4, 1.8, 0.9), **silk)
    for sx in (1, -1):
        for k in range(3):
            a.stroke(T(np.array([(34 - k * 3, 26 - k * 17), (42, 22 - k * 16), (47 - k, 24 - k * 18)]) * [sx, 1]), brush(6 * s, 0.1, 0.4), INK, h=1.7, **silk)
        a.fill(T(np.array([(8, 17), (18, 27), (34, 26), (41, 16), (30, 18), (18, 16)]) * [sx, 1]), GREENS[1], h=2.0, **silk)
        for r, col, z in ((12.5, INK, 1.8), (10.6, "#fdf8ec", 2.2), (7.2, GO_L, 2.3), (4.6, INK, 2.4)):
            a.dot(T([(sx * 21, 5)])[0], r * s, col, h=z, **silk)
        a.dot(T([(sx * 21 - 1.6, 7)])[0], 1.5 * s, "#ffffff", h=2.5, **silk)
    for y, w in ((38, 10), (32, 7), (25.5, 11)):
        a.stroke(T([(-w, y), (0, y + 1), (w, y)]), 3.0 * s, INK, h=2.0, **silk)
    a.stroke(T([(0, 39), (0, 25)]), 3.0 * s, INK, smooth=False, h=2.0, **silk)
    F([(0, 6), (5, 2), (6, -6), (14, -9), (13, -17), (0, -19)], "#c5202e", 2.3, **silk)
    F([(0, -20), (16, -20), (32, -15), (34, -26), (22, -37), (0, -40)], INK, 1.6, **silk)
    F([(0, -28), (12, -28), (14, -34), (0, -38)], "#d5303a", 1.9, **silk)
    for sx in (1, -1):
        for x, h in ((26, 13), (16, 7), (8, 6)):
            a.fill(T(np.array([(x - 3.2, -18.5), (x + 3.2, -18), (x + 0.5, -18 - h)]) * [sx, 1]), "#fdf8ec", smooth=False, h=2.2, **silk)


def yunjian():
    """云肩：一圈八瓣如意，自领口向外退晕。u 绕身一周，v=1 领口。"""
    a = Art(4096, 768, 800, 150, 0, 0, "#b81c3c", 0.45)
    X, Y = a.grid()
    a.Hh += 0.1 * np.sin((X + Y) * 3.6)
    for k in range(8):
        x = 50 + k * 100
        for (r, c) in ((47, GO), (44, BLUES[0]), (38, BLUES[1]), (32, BLUES[2]), (27, GO), (25, "#f7efe0")):
            t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
            q = np.stack([x + np.cos(t) * r * 1.02, 46 + np.sin(t) * r * (1.0 + 0.10 * np.cos(3 * t + np.pi / 2))], 1)
            a.fill(q, c, smooth=False, h=0.8, stitch=(0.6, 1.2, 0.6) if c != GO else None, **(gold if c == GO else silk))
        peony(a, (x, 46), 20, k, (PINKS, REDS, VIOS, YELS)[k % 4], leaves=False)
        cloud(a, (x + 47, 78), 0.55, 0, k % 2 == 0, GREENS)
        phoenix = xf(curve([(0, 0), (6, 9), (0, 20), (-6, 9)], True, 6), 1.2, 0, (x, 100))
        a.fill(phoenix, GO, smooth=False, h=1.2, **gold)
    for y, h, c in ((126, 24, "#141014"), (147, 4, GO), (124, 3, GO), (3, 6, GO)):
        a.fill(np.array([(0, y - h / 2), (800, y - h / 2), (800, y + h / 2), (0, y + h / 2)], float), c, smooth=False, h=0.9, **(gold if c == GO else silk))
    for k in range(40):
        a.dot((10 + k * 20, 136), 4.4, GO_L, h=1.5, **gold)
        a.dot((10 + k * 20, 136), 2.0, (REDS, GREENS)[k % 2][1], h=1.7, **silk)
    a.save("yunjian", nstr=2.6, nblur=0.7)


def skirt():
    """马面裙：两侧细褶，正中裙门绣海水牡丹。u 绕身，v=1 腰。"""
    a = Art(4096, 2048, 2400, 960, 0, 0, "#f3ece0", 0.45)
    ground(a, "#dccfbd", unit=28)
    f0 = lambda xc: (lambda p: np.asarray(p, float) + [xc, 58])
    for xc in (600, 1800):  # 前后裙门
        a.fill(np.array([(xc - 170, 0), (xc + 170, 0), (xc + 170, 960), (xc - 170, 960)], float), "#c4203a", smooth=False, h=0.4, stitch=(0.8, 1.4, 0.5), **silk)
        sea(a, f0(xc), -140, 140, 150, [(-84, 74), (0, 112), (84, 74)], [(BLUES, PINKS, GREENS, YELS)])
        phoenix2d(a, (xc, 430), 1.05, flip=xc > 1000)
        for x, y, r, t in ((-88, 285, 40, PINKS), (92, 300, 34, YELS), (-96, 560, 32, VIOS), (90, 585, 40, PINKS)):
            peony(a, (xc + x, y), r, x, t)
        cloud(a, (xc, 660), 1.0, 0, False, BLUES)
        for s in (1, -1):
            for d, w, c, kw in ((163, 14, GO, gold), (150, 9, BLUES[1], silk)):
                a.fill(np.array([(xc + s * d - w / 2, 0), (xc + s * d + w / 2, 0), (xc + s * d + w / 2, 960), (xc + s * d - w / 2, 960)], float), c, smooth=False, h=0.9, **kw)
    for y, h, c, kw in ((29, 58, "#c4203a", silk), (60, 6, GO, gold), (4, 8, GO, gold), (74, 14, BLUES[1], silk), (84, 5, GO, gold)):
        a.fill(np.array([(0, y - h / 2), (2400, y - h / 2), (2400, y + h / 2), (0, y + h / 2)], float), c, smooth=False, h=0.8, **kw)
    for k in range(48):
        peony(a, (25 + k * 50, 31), 13, k, (PINKS, YELS)[k % 2], leaves=False)
    for xc in (0, 1200, 2400):
        for i in range(-3, 4):
            for j in range(3):
                peony(a, (xc + i * 110 + (j % 2) * 55, 190 + j * 190), 24, i + j, (PINKS, YELS, VIOS)[(i + j) % 3])
    a.save("skirt", nstr=2.4, nblur=0.7)


def curtain():
    """守旧（戏台大幕）：绛红缎地，正中大团龙，凤穿牡丹，下绣海水江崖。"""
    a = Art(4096, 2048, 3200, 1600, -1600, 0, "#7a0c14", 0.5)
    ground(a, "#5a060d", unit=70)
    rs = np.random.RandomState(6)
    round_dragon(a, (0, 900), 400, 1, ground="#5a0710")
    for s in (1, -1):
        phoenix2d(a, (s * 830, 960), 3.0, flip=s > 0)
        peony(a, (s * 1290, 560), 130, 0.3 * s, PINKS)
        peony(a, (s * 560, 440), 95, 0.8 * s, YELS)
        peony(a, (s * 1330, 1240), 95, 0.1 * s, REDS)
    scatter_clouds(a, lambda r: (r.uniform(60, 1540), r.uniform(430, 1420)), 16, [(0, 900, 430), (830, 960, 330), (1290, 560, 190), (560, 440, 150), (1330, 1240, 150)], rs, (1.8, 2.5), GEMS, 200)
    sea(a, lambda p: np.asarray(p, float), -1600, 1600, 330, [(-1300, 250), (-850, 210), (-430, 180), (0, 300), (430, 180), (850, 210), (1300, 250)])
    for y, h, c, kw in ((1560, 80, "#0f3f7c", silk), (1518, 8, GO, gold), (1594, 12, GO, gold)):
        a.fill(np.array([(-1600, y - h / 2), (1600, y - h / 2), (1600, y + h / 2), (-1600, y + h / 2)], float), c, smooth=False, h=0.9, **kw)
    for k in range(32):
        cloud(a, (-1550 + k * 100, 1556), 0.95, 0, k % 2 == 0, (YELS, REDS)[k % 2], tail=False)
    a.save("curtain", nstr=2.4, nblur=0.7)


def fan():
    """泥金折扇面：折枝牡丹。坐标以扇轴为原点，±300 × 0..300。"""
    a = Art(2048, 1024, 600, 300, -300, 0, "#e6bf62", 0.36, 0.55)
    a.C *= (1 + a.noise(5, 3) * 0.03 + a.noise(1.2, 4) * 0.02)[..., None]
    for p, w in (([(-190, 120), (-90, 170), (20, 190), (130, 150), (210, 110)], 6), ([(-60, 182), (-30, 235), (30, 262)], 4), ([(110, 160), (150, 200), (170, 215)], 4)):
        a.stroke(p, brush(w), "#5b3416", h=0.5, rough=0.5, metal=0)
    for x, y, r, t in ((-20, 200, 46, PINKS), (-128, 168, 36, REDS), (104, 178, 40, PINKS), (-215, 128, 24, VIOS), (196, 124, 26, REDS), (38, 258, 22, YELS)):
        peony(a, (x, y), r, x, t)
    a.save("fan", nstr=1.6, nblur=0.8)


def carpet():
    """圆台红毯：团龙居中，牡丹缠枝一圈，外缘海水。极坐标绘制。"""
    a = Art(2048, 2048, 1000, 1000, -500, -500, "#8c0f17", 0.8)
    ground(a, "#6d0910", unit=40)
    for r, w, c, kw in ((492, 14, GO, gold), (474, 22, "#0f3f7c", silk), (460, 5, GO, gold), (352, 5, GO, gold), (345, 4, "#0f3f7c", silk), (222, 5, GO, gold)):
        a.stroke(circ((0, 0), r, 160), w, c, smooth=False, closed=True, h=0.8, **kw)
    for k in range(12):
        an = k * np.pi / 6
        peony(a, (math.cos(an) * 405, math.sin(an) * 405), 38, an, (PINKS, YELS)[k % 2])
        an += np.pi / 12
        cloud(a, (math.cos(an) * 405, math.sin(an) * 405), 0.8, an - np.pi / 2, k % 2 == 0, (BLUES, GREENS)[k % 2], tail=False)
    for k in range(8):
        an = k * np.pi / 4 + 0.39
        cloud(a, (math.cos(an) * 285, math.sin(an) * 285), 1.35, an - np.pi / 2, k % 2 == 0, GEMS[k % 5])
    round_dragon(a, (0, 0), 205, 2, ground="#5a0710")
    a.save("carpet", nstr=1.6, nblur=0.8)


JOBS = dict(carpet=carpet, fan=fan, mang_green=lambda: mang("mang_green", "#0f6238", "#0a4527", "#0a3f25", 3), mang_red=lambda: mang("mang_red", "#a5141b", "#7c0c13", "#6c0a12", 11),
            nvmang=nvmang, houyi=houyi, tiger=tiger, kao=kao, yunjian=yunjian, skirt=skirt, curtain=curtain)


def run(k):
    JOBS[k]()
    return k


if __name__ == "__main__":
    from multiprocessing import Pool
    ks = sys.argv[1:] or list(JOBS)
    with Pool(5) as p:
        for k in p.imap_unordered(run, ks):
            print(k, flush=True)
