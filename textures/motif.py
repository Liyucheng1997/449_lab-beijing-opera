"""刺绣纹样库：龙、凤、牡丹、如意云、海水江崖、鳞甲。每片都带绣线走向、垫绣厚度与盘金金属度。"""
import math
import numpy as np
from atelier import curve, ribbon, brush, xf, mirror, rgb, mixc, sym

GO, GO_D, GO_L = "#dca73a", "#8a5a16", "#f6d98a"
INK = "#17110f"
BLUES = ("#123a86", "#2f6fc4", "#8cc0ea", "#f3f6f4")
GREENS = ("#0f5a3c", "#2f9a66", "#a4dcae", "#f6f6e6")
REDS = ("#8c1220", "#cf2f38", "#f39a8e", "#fdeee2")
PINKS = ("#a81f4a", "#e25d84", "#f8b3c2", "#fff2f0")
YELS = ("#a0640e", "#e0a024", "#f8da80", "#fff7dc")
VIOS = ("#46206e", "#7e4ab0", "#c6a4e0", "#f6eefc")
GEMS = (BLUES, GREENS, REDS, YELS, VIOS)
gold = dict(rough=0.30, metal=0.92)
silk = dict(rough=0.46, metal=0.0)


def circ(c, r, n=26, ry=None):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + np.cos(t) * r, c[1] + np.sin(t) * (ry or r)], 1)


def put_polys(a, polys, color, blur=0.0, **k):
    a.put(*a.raster(polys, blur), color, **k)


def graded(a, shapes, tones, w=0.9, edge=GO, step=None, ang=0.6, **k):
    """退晕：shapes(d) 返回内缩 d 毫米后的多边形组，由外到内逐层变浅，外缘盘金线。"""
    if edge:
        put_polys(a, shapes(-w), edge, h=0.9, **gold)
    n = len(tones)
    for i, t in enumerate(tones):
        ps = [p for p in shapes(i * step) if p is not None]
        if ps:
            put_polys(a, ps, t, h=0.4 + 0.12 * i, stitch=(ang + 0.25 * i, 1.5, 0.9), **silk)


def inset(poly, d, smooth=False):
    """星形轮廓朝重心内缩约 d 毫米。"""
    p = np.asarray(poly, float)
    c = p.mean(0)
    v = p - c
    r = np.linalg.norm(v, axis=1, keepdims=True)
    q = np.maximum(r - d, 0.0) / (r + 1e-9)
    return None if np.median(r) < d * 1.05 else c + v * q


# ------------------------------------------------------------------ 云
def cloud(a, c, s=1.0, rot=0.0, flip=False, tones=BLUES, tail=True):
    L = [(-17, 1, 9.5), (-5, 8, 11.5), (10, 5, 10.5), (20, -1, 7.5), (2, -4, 9.0)]
    T = lambda p: xf(p, s, rot, c, flip)
    if tail:
        t = curve([(16, -6), (30, -9), (44, -4), (58, -8), (74, -5)])
        w = 9 * (1 - np.linspace(0, 1, len(t))) ** 0.8 + 0.8
        put_polys(a, [T(ribbon(t, w + 2.0))], GO, h=0.8, **gold)
        put_polys(a, [T(ribbon(t, w))], tones[1], h=0.5, stitch=(rot, 1.4, 0.9), **silk)
        put_polys(a, [T(ribbon(t, w * 0.45))], tones[3], h=0.6, stitch=(rot, 1.4, 0.8), **silk)
    for d, col, kw in ((-1.1, GO, gold), (0, tones[0], silk), (1.9, tones[1], silk), (3.9, tones[2], silk), (5.9, tones[3], silk)):
        ps = [T(circ(q[:2], q[2] - d)) for q in L if q[2] - d > 0.6]
        put_polys(a, ps, col, h=0.6 + max(d, 0) * 0.08, stitch=(rot + 0.9, 1.4, 0.8) if kw is silk else None, **kw)
    for x, y, r, cw in ((-17, 1, 6.0, 1), (-5, 8, 7.2, 1), (10, 5, 6.6, -1)):  # 云头卷线
        t = np.linspace(0, 1, 22)
        an = -0.6 + cw * t * 1.5 * 2 * np.pi
        rr = r * (1 - 0.85 * t)
        a.stroke(T(np.stack([x + np.cos(an) * rr, y + np.sin(an) * rr], 1)), 1.0 * s, GO, smooth=False, h=1.0, **gold)


def flame_(a, c, s, rot, tones=REDS, flip=False):
    p = curve([(0, 0), (6, 3), (8, 11), (4, 17), (9, 24), (3, 34), (1, 25), (-3, 20), (-6, 11), (-5, 3)], True, 6)
    T = lambda q: None if q is None else xf(q, s, rot, c, flip)
    graded(a, lambda d: [T(inset(p, d / s))] if T(inset(p, d / s)) is not None else [], tones[:3], 0.8, GO, 1.8 * s, rot + 1.5)


# ------------------------------------------------------------------ 龙
def dragon_body(a, path, w, tones=("#6e3f0c", "#d99a2c", "#f2cc74"), fin=REDS, n=260, belly=REDS, out=1, wf=None):
    """盘金龙身：path 自尾至颈。鳞片逐枚压线，外脊生鳍，内侧腹甲。"""
    c = curve(path, n=40)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    c = np.stack([np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1])], 1)
    t = np.linspace(0, 1, n)
    W = w * (wf(t) if wf else np.clip(0.16 + 1.15 * t ** 0.62 - 0.22 * t ** 4, 0.1, 1.05))
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nr = np.stack([-d[:, 1], d[:, 0]], 1) * out
    # 背鳍
    fs, fs2 = [], []
    k = 6
    pitch = w * 0.42
    m = int(s[-1] / pitch)
    for q in np.linspace(k / n, 0.97, m):
        i = int(q * (n - 1))
        b = c[i] + nr[i] * W[i] * 0.42
        h = W[i] * 0.52 + 1.5
        e = b + nr[i] * h - d[i] * h * 0.55
        fs.append(np.array([b - d[i] * pitch * 0.55, b + d[i] * pitch * 0.55, e + d[i] * h * 0.2, e]))
        fs2.append(np.array([b - d[i] * pitch * 0.32, b + d[i] * pitch * 0.34, b + (e - b) * 0.72]))
    put_polys(a, fs, GO, h=0.7, **gold)
    put_polys(a, fs2, fin[1], h=0.8, stitch=(0.8, 1.2, 0.6), **silk)
    r = lambda x: ribbon(c, W + x)
    seg = lambda x: [np.vstack([r(x)[i:i + 9], r(x)[2 * n - 9 - i:2 * n - i]]) for i in range(0, n - 8, 8)]
    put_polys(a, seg(2.6), INK, h=0.5, **silk)
    put_polys(a, seg(1.0), GO_L, h=1.2, **gold)
    put_polys(a, seg(-0.6), tones[0], h=0.9, rough=0.4, metal=0.7)
    # 鳞：自尾向首逐排压叠，每枚 深金底、赤金面、亮金月牙
    i = 4.0
    row = 0
    while i < n - 2:
        j = int(i)
        ww = W[j]
        nn = max(2, int(round(ww / (w * 0.20))))
        R = ww * 0.86 / nn * 0.62
        A3 = [[], [], []]
        an = np.linspace(-1.9, 1.9, 13)
        for q in range(nn + 1 if row % 2 else nn):
            v = (q + (0.0 if row % 2 else 0.5)) / nn - 0.5
            ctr = c[j] + nr[j] * (v * ww * 0.80 + ww * 0.085)
            arc = lambda f, o: ctr + d[j] * R * o + (np.cos(an)[:, None] * d[j] * -1.35 + np.sin(an)[:, None] * nr[j]) * R * f
            for L, (f, o) in zip(A3, ((1.0, 0), (0.78, 0.10), (0.40, 0.30))):
                L.append(arc(f, o))
        for L, col, h in zip(A3, (tones[0], tones[1], tones[2]), (1.0, 1.5, 1.9)):
            put_polys(a, L, col, h=h, **gold)
        i += R * 1.25 / (s[-1] / n)
        row += 1
    # 腹甲
    bl = []
    for q in np.linspace(0.05, 0.98, int(s[-1] / (w * 0.26))):
        i = int(q * (n - 1))
        e0 = c[i] - nr[i] * W[i] * 0.50
        e1 = c[i] - nr[i] * W[i] * 0.30
        bl.append(np.array([e0 - d[i] * w * 0.09, e0 + d[i] * w * 0.09, e1 + d[i] * w * 0.09, e1 - d[i] * w * 0.09]))
    put_polys(a, bl, belly[2], h=1.4, **silk)
    return c, d, nr, W


def claw(a, base, d, s, flip=1, tones=(GO_D, GO, GO_L)):
    """龙爪：腿、肘毛、五爪。"""
    ang = math.atan2(d[1], d[0])
    T = lambda p: xf(np.asarray(p, float) * [1, flip], s, ang, base)
    for k in range(4):  # 肘毛
        a.stroke(T([(8, 4), (2 - k * 2, 13 + k * 2), (-9 - k * 3, 17 + k * 2 - k * 5)]), brush(3.2 * s), REDS[1] if k % 2 else GO, h=0.7, **(silk if k % 2 else gold))
    leg = curve([(0, 0), (10, 6), (22, 3), (31, -6), (39, -8)])
    ww = np.interp(np.linspace(0, 1, len(leg)), [0, 0.35, 0.7, 1], [13, 11, 8, 8])
    put_polys(a, [T(ribbon(leg, ww + 2.6))], INK, h=0.5, **silk)
    put_polys(a, [T(ribbon(leg, ww))], tones[1], h=1.4, stitch=(ang + 1.0, 2.2, 1.0), **gold)
    for g in (-1.15, -0.55, 0.0, 0.55, 2.2):
        q = [(39, -8), (39 + 9 * math.cos(g), -8 + 9 * math.sin(g)), (39 + 15 * math.cos(g + 0.18), -8 + 15 * math.sin(g + 0.18)), (39 + 19 * math.cos(g + 0.6), -8 + 19 * math.sin(g + 0.6))]
        a.stroke(T(q), brush(5.6 * s, 0, 0.7), INK, h=0.5, **silk)
        a.stroke(T(q), brush(4.0 * s, 0, 0.75), GO_L, h=1.6, **gold)


def dragon_head(a, c, s, rot=0.0, mane=(BLUES, GREENS)):
    """正面龙首（正龙）：角、鬃、眉、环眼、如意鼻、獠牙、须。局部坐标约 ±40。"""
    T = lambda p: xf(p, s, rot, c)
    B = lambda pts, col, h=1.2, both=True, **k: [a.fill(T(q), col, smooth=False, h=h, **k) for q in ((curve(pts, True, 8), mirror(curve(pts, True, 8))) if both else (curve(pts, True, 8),))]
    def S(pts, w, col, h=1.2, **k):
        for q in (pts, mirror(pts)):
            a.stroke(T(curve(q)), brush(w * s, 0.05, 0.6), col, smooth=False, h=h, **k)
    for k in range(9):  # 鬃毛：放射状火焰
        an = -0.95 + k * 0.27
        L = 47 - 4 * abs(k - 4) + (k % 2) * 6
        p = [(16 * math.cos(an), 16 * math.sin(an)), (L * 0.7 * math.cos(an - 0.10), L * 0.7 * math.sin(an - 0.10)), (L * math.cos(an + 0.14), L * math.sin(an + 0.14))]
        S(p, 11, GO, 0.7, **gold)
        S(p, 8, mane[k % 2][0], 0.8, **silk)
        S(p, 4.5, mane[k % 2][2], 0.9, **silk)
    S([(9, 18), (15, 33), (25, 41), (23, 55)], 7.5, INK, 0.8, **silk)   # 角
    S([(9, 18), (15, 33), (25, 41), (23, 55)], 5.5, GO_L, 1.6, **gold)
    S([(18, 36), (29, 37), (35, 43)], 4.0, GO_L, 1.6, **gold)
    B([(20, 6), (33, 13), (38, 5), (30, -1)], INK, 0.8, **silk)
    B([(21, 6), (32, 11), (35, 5), (29, 0.5)], GREENS[1], 1.2, **silk)
    a.fill(T(sym([(0, 25), (11, 23), (21, 13), (23, 1), (19, -13), (20, -24), (12, -31), (0, -32)])), INK, smooth=False, h=0.8, **silk)
    a.fill(T(sym([(0, 23), (10, 21), (19, 12), (21, 1), (17, -13), (18, -23), (11, -29), (0, -30)])), GO, smooth=False, h=1.6, stitch=(rot + 1.2, 1.7, 0.9), **gold)
    B([(2, 9), (8, 15), (17, 15), (22, 9), (15, 10.5), (8, 9)], GREENS[1], 2.0, **silk)     # 眉
    for k in range(4):
        S([(5 + 4 * k, 13), (6 + 5 * k, 19 - k), (9 + 6 * k, 22 - 2 * k)], 1.6, GO_L, 2.0, **gold)
    for x in (10, -10):
        a.dot(T([(x, 3)])[0], 7.2 * s, INK, h=1.8, **silk)
        a.dot(T([(x, 3)])[0], 6.0 * s, "#fbf6ea", h=2.2, **silk)
        a.dot(T([(x, 2.4)])[0], 3.6 * s, REDS[1], h=2.3, **silk)
        a.dot(T([(x, 2.2)])[0], 2.2 * s, INK, h=2.4, rough=0.2, metal=0)
        a.dot(T([(x - 1, 3.6)])[0], 0.8 * s, "#ffffff", h=2.4, **silk)
    a.fill(T(sym([(0, 2), (3, 0), (4, -7), (11, -8), (13, -14), (7, -18), (0, -16)])), GO_L, smooth=False, h=2.4, **gold)  # 鼻
    B([(3, -13), (6, -11), (9, -13), (6, -15.5)], INK, 1.2, **silk)
    a.fill(T(sym([(0, -18), (9, -20), (17, -16), (15, -24), (8, -29), (0, -30)])), REDS[0], smooth=False, h=1.0, **silk)     # 口
    a.fill(T(sym([(0, -23), (5, -24), (5, -31), (0, -36)])), REDS[1], smooth=False, h=1.6, **silk)
    for x in (12.5, 5.5):
        B([(x - 1.7, -19.5), (x + 1.7, -19.5), (x + 0.3, -26 if x > 8 else -22.5)], "#fdf8ea", 2.0, **silk)
    for k in range(5):  # 颔须
        S([(2.5 + 3.4 * k, -30 + k), (4 + 5 * k, -38), (3 + 7.5 * k, -46 + k * 2)], 2.8, GREENS[1] if k % 2 else GO_L, 1.2, **(silk if k % 2 else gold))
    S([(12, -12), (27, -9), (36, -18), (48, -14), (53, -22)], 2.4, GO_L, 2.0, **gold)  # 长须


def round_dragon(a, c, r, seed=0, flip=False, ground=None):
    """团龙：龙身盘成团，正首居中，火珠在颔下，四周填云。"""
    s = r / 100
    if ground:
        a.fill(circ(c, r * 1.02, 80), ground, smooth=False, h=0.2, stitch=(0.7, 1.2, 0.5), rough=0.5, metal=0)
        a.stroke(circ(c, r * 1.02, 80), 2.6, GO, smooth=False, closed=True, h=1.0, **gold)
        a.stroke(circ(c, r * 0.985, 80), 0.9, GO_L, smooth=False, closed=True, h=0.8, **gold)
    rs = np.random.RandomState(seed)
    F = lambda p: xf(p, s, 0, c, flip)
    for k in range(9):
        an = k / 9 * 2 * np.pi + 0.3
        q = F([(math.cos(an) * 83, math.sin(an) * 83)])[0]
        cloud(a, q, 0.50 * s, an + 1.6 + rs.uniform(-0.3, 0.3), k % 2 == 0, GEMS[k % 5], tail=False)
    P = [(-8, -88), (30, -84), (66, -58), (80, -14), (66, 34), (30, 66), (-14, 72), (-54, 50), (-68, 12), (-56, -26), (-26, -40), (2, -26), (6, -4)]
    c_, d, nr, W = dragon_body(a, F(P), 25 * s, out=-1 if not flip else 1)
    n = len(c_)
    tl = c_[0]
    for k in range(5):
        an = math.atan2(-d[0][1], -d[0][0]) + (k - 2) * 0.42
        flame_(a, tl, 0.62 * s, an - np.pi / 2, REDS if k % 2 else YELS)
    sg = -1 if not flip else 1
    for i, fl in ((int(n * 0.24), 1), (int(n * 0.47), -1), (int(n * 0.66), 1), (int(n * 0.80), 1)):
        o = c_[i]
        dr = -nr[i] * 0.75 + d[i] * 0.55 if fl == 1 else nr[i] * 0.4 + d[i] * 0.8
        claw(a, o, dr, 0.62 * s, fl * (1 if not flip else -1))
    dragon_head(a, F([(4, 8)])[0], 0.74 * s, 0)
    q = F([(12, -58)])[0]
    for k in range(6):
        flame_(a, q, 0.42 * s, k * np.pi / 3, YELS if k % 2 else REDS)
    a.dot(q, 10 * s, GO, h=1.4, **gold)
    a.dot(q, 8 * s, REDS[1], h=1.8, **silk)
    a.dot(q + np.array([-2, 2]) * s, 3 * s, "#ffe3d2", h=1.9, **silk)


def run_dragon(a, pts, w, head_s, head_at=None, out=1):
    """行龙：长身蜿蜒。"""
    c, d, nr, W = dragon_body(a, pts, w, out=out)
    n = len(c)
    for k in range(5):
        flame_(a, c[0], w / 40, math.atan2(-d[0][1], -d[0][0]) + (k - 2) * 0.42 - np.pi / 2, REDS if k % 2 else YELS)
    for i, sd in ((int(n * 0.28), 1), (int(n * 0.40), -1), (int(n * 0.68), 1), (int(n * 0.80), -1)):
        claw(a, c[i], nr[i] * sd * 0.8 + d[i] * 0.6, w / 40, sd)
    dragon_head(a, c[-1] if head_at is None else head_at, head_s)


# ------------------------------------------------------------------ 花
def peony(a, c, r, rot=0.0, tones=PINKS, leaves=True):
    if leaves:
        for k in range(5):
            an = rot + k * 2 * np.pi / 5 + 0.3
            L = r * 0.72
            for da, l in ((-0.38, 0.8), (0.38, 0.8), (0, 1.0)):
                p = np.array([(0, 0), (L * 0.20, L * 0.4), (0, L * l), (-L * 0.20, L * 0.4)])
                o = np.asarray(c) + r * 0.72 * np.array([math.cos(an), math.sin(an)])
                q = curve(xf(p, 1, an + da - np.pi / 2, o), True, 6)
                graded(a, lambda d, q=q: [x for x in [inset(q, d)] if x is not None], GREENS[:3], 0.7, GO, r * 0.05, an)
    for ly, (m, R, w) in enumerate(((8, 1.0, 0.74), (7, 0.78, 0.60), (6, 0.56, 0.46), (5, 0.36, 0.32))):
        for k in range(m):
            an = rot + (k + 0.5 * (ly % 2)) * 2 * np.pi / m + ly * 0.2
            L, h = R * r, w * r * 0.5
            p = np.array([(0, L * 0.18), (h * 0.8, L * 0.55), (h * 0.92, L * 0.86), (h * 0.45, L * 0.98), (h * 0.1, L * 0.90), (-h * 0.35, L * 1.0), (-h * 0.92, L * 0.84), (-h * 0.8, L * 0.5)])
            q = curve(xf(p, 1, an - np.pi / 2, c), True, 6)
            o = np.asarray(c, float)
            tn = tones if ly < 3 else tones[1:]
            put_polys(a, [o + (q - o) * (1 + 1.0 / (L + 1))], GO, h=0.8 + ly * 0.3, **gold)
            for i, t in enumerate(tn[::-1] if ly % 1 else tn):
                put_polys(a, [o + (q - o) * (1 - 0.0) - (q - q.mean(0)) * (0.20 * i) - np.array([math.cos(an), math.sin(an)]) * -L * 0.045 * i], t, h=0.8 + ly * 0.3 + 0.05 * i, stitch=(an, 1.3, 0.9), **silk)
    for k in range(9):
        an = k * 0.7
        a.dot(np.asarray(c) + np.array([math.cos(an), math.sin(an)]) * r * 0.11, r * 0.045, GO_L, h=2.4, **gold)
    a.dot(c, r * 0.07, GREENS[1], h=2.4, **silk)


def phoenix2d(a, c, s, flip=False, rot=0.0):
    """飞凤：侧首回望，双翅展开，五彩尾翎。局部约 ±100。"""
    T = lambda p: xf(p, s, rot, c, flip)
    pal = [REDS, BLUES, GREENS, YELS, VIOS]
    for k, pts in enumerate([[(-4, -10), (-34, -34), (-30, -70), (-62, -96)], [(-2, -12), (-18, -42), (2, -74), (-22, -108)], [(2, -12), (6, -46), (34, -68), (24, -108)], [(6, -10), (30, -34), (62, -48), (70, -86)], [(-6, -6), (-50, -16), (-66, -46), (-98, -56)]]):
        q = curve(pts, n=16)
        w = np.interp(np.linspace(0, 1, len(q)), [0, 0.5, 0.86, 1], [4, 9, 13, 3])
        tn = pal[k]
        fr, fr2 = [], []
        d = np.gradient(q, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        for i in range(3, len(q) - 1, 2):
            for sd in (1, -1):
                nn = np.array([-d[i][1], d[i][0]]) * sd
                e = q[i] + nn * w[i] + d[i] * w[i] * 0.9
                fr.append(np.array([q[i] - d[i] * 1.8, q[i] + d[i] * 3.0, e + d[i] * 1.2, e]))
        put_polys(a, [T(f) for f in fr], tn[1], h=0.8, stitch=(k, 1.2, 0.5), **silk)
        a.stroke(T(q), 2.0 * s, GO_L, smooth=False, h=1.3, **gold)
        e = q[-1]
        for rr, col, kw in ((10.5, GO, gold), (9, tn[0], silk), (6.6, tn[2], silk), (4.2, pal[(k + 1) % 5][1], silk), (2, GO_L, gold)):
            a.dot(T([e])[0], rr * s, col, h=1.6, **kw)
    for sd, (ox, oy) in ((1, (8, 4)), (-1, (-6, 6))):  # 翅
        for ly, (m, L, w) in enumerate(((9, 74, 13), (8, 50, 11), (6, 29, 9))):
            for k in range(m):
                an = (0.08 + 1.18 * k / (m - 1)) if sd > 0 else (np.pi - 0.05 - 1.15 * k / (m - 1))
                l = L * (0.72 + 0.28 * math.sin(k / (m - 1) * np.pi * 0.9 + 0.3))
                p = curve([(0, 2), (l * 0.5, w * 0.5), (l, w * 0.18), (l * 0.98, -w * 0.18), (l * 0.5, -w * 0.42)], True, 5)
                q = xf(p, 1, an, (ox, oy))
                tn = pal[(ly * 2 + 1) % 5] if k % 2 else pal[(ly * 2) % 5]
                graded(a, lambda dd, q=q: [T(x) for x in [inset(q, dd / s)] if x is not None] if dd <= 0 else [T(q.mean(0) + (q - q.mean(0)) * [1 - dd / s * 0.02, 1 - dd / s * 0.02] * (1 - dd / s * 0.045))], tn[:3], 0.7, GO, 2.2 * s, an + rot)
    body = curve([(0, -16), (9, -8), (12, 6), (8, 20), (7, 32), (12, 43), (11, 51), (3, 53), (-2, 46), (-3, 32), (-8, 18), (-10, 2), (-7, -10)], True, 8)
    put_polys(a, [T(inset(body, -1.4))], INK, h=0.8, **silk)
    put_polys(a, [T(body)], GO, h=1.6, stitch=(1.2 + rot, 2.0, 0.9), **gold)
    sc = []
    for yy in np.arange(-10, 40, 5.0):
        for xx in np.arange(-6, 9, 5.0):
            x0 = xx + (2.5 if int(yy / 5) % 2 else 0) + (yy * 0.02)
            t = np.linspace(np.pi, 2 * np.pi, 9)
            if abs(x0 - 1) < 8 - max(0, yy - 16) * 0.16:
                sc.append(T(np.stack([x0 + np.cos(t) * 2.5, yy + np.sin(t) * 3.6], 1)))
    put_polys(a, sc, REDS[1], h=1.9, **silk)
    a.fill(T([(11, 50), (20, 48), (27, 43), (20, 44.5), (11, 45)]), GO_L, h=1.8, **gold)
    a.fill(T([(9, 43), (14, 38), (12, 33), (8, 38)]), REDS[1], h=1.8, **silk)
    for k in range(4):
        a.stroke(T([(4, 52), (-3 - k * 5, 60 + k * 1.5), (-9 - k * 8, 58 - k * 5), (-14 - k * 8, 63 - k * 6)]), brush(4.2 * s), (REDS, YELS, GREENS, BLUES)[k][1], h=1.5, **silk)
    a.dot(T([(7.5, 48.5)])[0], 2.3 * s, "#fff8ea", h=2.1, **silk)
    a.dot(T([(7.9, 48.5)])[0], 1.2 * s, INK, h=2.2, rough=0.2, metal=0)


# ------------------------------------------------------------------ 海水江崖
def sea(a, f, x0, x1, H, peaks, sets=None, box=None, flat_h=0.30):
    """立水 + 平水 + 江崖。f 把局部 (x, y) 映射到画布；y 自底边 0 向上到 H。peaks: [(x, 尺寸)]。"""
    sets = sets or [(BLUES, REDS, GREENS, YELS)]
    pal = np.array([rgb(t) for S in sets[0] for t in (S[0], S[1], S[2], S[3], S[2], S[1])])
    xs = np.array([p[0] for p in peaks], float)
    hs = H * (1 - flat_h)
    # 立水：以每座山为中心左右斜出的弓形彩条
    N = 9.0
    polys = [[] for _ in pal]
    mids = np.r_[x0, (xs[1:] + xs[:-1]) / 2, x1]
    yy = np.linspace(0, hs, 16)
    for i, xc in enumerate(xs):
        for sd, lim in ((1, mids[i + 1] - xc), (-1, xc - mids[i])):
            m = int((lim + hs * 0.9) / N) + 2
            for k in range(m):
                L = []
                for e in (0, 1):
                    xx = (k + e) * N + 8 * np.sin(yy / hs * 2 * np.pi) - (yy / hs) ** 1.2 * hs * 0.62
                    L.append(np.clip(xx, 0, lim))
                if (L[1] - L[0]).max() < 0.3:
                    continue
                q = np.vstack([np.stack([xc + sd * L[0], yy], 1), np.stack([xc + sd * L[1], yy], 1)[::-1]])
                polys[(k + i * 6) % len(pal)].append(f(q))
    for c, ps in zip(pal, polys):
        if ps:
            put_polys(a, ps, c, h=0.7, stitch=(1.0, 1.4, 0.7), **silk)
    # 平水：层层叠叠的鳞浪
    rows = 5
    dy = H * flat_h / rows
    R = dy * 1.75
    for r in range(rows, -1, -1):
        y = hs + r * dy - dy * 0.7
        cs = np.arange(x0 - R, x1 + R, R * 1.55) + (r % 2) * R * 0.775
        T = np.linspace(0, np.pi, 15)
        for kk, (fr, col, kw) in enumerate(((1.08, GO, gold), (1.0, BLUES[0], silk), (0.80, BLUES[1], silk), (0.60, BLUES[2], silk), (0.40, "#f5f7f3", silk), (0.20, BLUES[1], silk))):
            ps = []
            for cx in cs:
                xx = np.clip(cx + np.cos(T) * R * fr, x0, x1)
                if np.ptp(xx) > 0.5:
                    ps.append(f(np.stack([xx, y + np.sin(T) * R * fr], 1)))
            if ps:
                put_polys(a, ps, col, h=0.7 + kk * 0.08, stitch=(kk, 1.3, 0.6) if kw is silk else None, **kw)
    # 江崖：三叠山石，退晕
    for i, (xc, sz) in enumerate(peaks):
        S_ = (GREENS, BLUES, VIOS)[i % 3]
        for (dx, w, h) in ((-0.42, 0.42, 0.62), (0.42, 0.42, 0.62), (0, 0.50, 1.0)):
            p = curve([(-w / 2, 0), (-w * 0.46, h * 0.38), (-w * 0.30, h * 0.52), (-w * 0.27, h * 0.72), (-w * 0.10, h * 0.86), (0, h), (w * 0.12, h * 0.84), (w * 0.25, h * 0.70), (w * 0.31, h * 0.50), (w * 0.47, h * 0.36), (w / 2, 0)], False, 6) * sz + [xc + dx * sz * 0.72, 0]
            base = np.array([xc + dx * sz * 0.72, 0])
            put_polys(a, [f(base + (p - base) * 1.05)], GO, h=1.2, **gold)
            tn = (S_[0], S_[1], S_[2], S_[3], S_[2], S_[1])
            for j, t in enumerate(tn):
                put_polys(a, [f(base + (p - base) * (1 - 0.155 * j))], t, h=1.2 + 0.1 * j, stitch=(1.3, 1.5, 0.9), **silk)
                if j:
                    pp = f(base + (p - base) * (1 - 0.155 * j))
                    a.stroke(pp, 0.7, GO, smooth=False, h=1.5, **gold)
        for sd in (1, -1):  # 拍岸浪花
            for k in range(3):
                o = np.array([xc + sd * sz * (0.36 + 0.20 * k), sz * (0.34 - 0.07 * k)])
                r0 = sz * (0.15 - 0.022 * k)
                t = np.linspace(0, 1, 26)
                an = np.pi / 2 + sd * (0.9 - t * 1.6 * 2 * np.pi)
                sp = o + np.stack([np.cos(an) * r0 * (1 - 0.8 * t), np.sin(an) * r0 * (1 - 0.8 * t)], 1)
                a.stroke(f(sp), brush(r0 * 0.62, 0.02, 0.5), GO, smooth=False, h=1.3, **gold)
                a.stroke(f(sp), brush(r0 * 0.44, 0.02, 0.5), "#f7faf8", smooth=False, h=1.6, **silk)
                for q in range(3):
                    g = 0.6 + q * 0.5
                    a.dot(f(np.array([o + [sd * math.cos(g) * r0 * 1.5, math.sin(g) * r0 * 1.5]]))[0], r0 * 0.13, "#f7faf8", h=1.5, **silk)


def scales(a, x0, x1, y0, y1, w, tones=(INK, "#3c3432", GO), row=0.72, f=None):
    """鱼鳞甲：盘金勾边。"""
    f = f or (lambda p: p)
    T = np.linspace(np.pi, 2 * np.pi, 13)
    nr = int((y1 - y0) / (w * row)) + 2
    for r in range(nr):
        y = y0 + r * w * row
        xs = np.arange(x0 - w, x1 + w, w) + (r % 2) * w / 2
        for fr, col, kw, h in ((1.0, tones[2], gold, 1.6), (0.84, tones[0], silk, 1.0), (0.60, tones[1], silk, 1.2), (0.30, tones[2], gold, 1.7)):
            ps = [f(np.stack([np.clip(x + np.cos(T) * w * 0.5 * fr, x0, x1), np.clip(y + np.sin(T) * w * 0.62 * fr + (0 if fr > 0.5 else 0) + w * 0.45, y0, y1)], 1)) for x in xs if x0 - w / 2 < x < x1 + w / 2]
            top = [f(np.array([(max(x0, x - w * .5 * fr), y + w * .44), (min(x1, x + w * .5 * fr), y + w * .44), (min(x1, x + w * .5 * fr), min(y1, y + w * .8)), (max(x0, x - w * .5 * fr), min(y1, y + w * .8))])) for x in xs if fr > 0.5 and x0 - w / 2 < x < x1 + w / 2] if y + w * .44 < y1 else []
            if ps:
                put_polys(a, ps + top, col, h=h, **kw)
