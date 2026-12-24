"""发丝与羽毛：髯口、耳毛、狐尾、翎子、猴毛。全部用带透明发丝贴图的窄片，法线按体积外翻，光照柔顺。"""
import math
import numpy as np
from kit import unit, spline, tube, frames, DEG


def cards(mb, P, w, nrm, rs, taper=0.55, twist=0.5, tiles=4, face=None):
    """P (N,n,3) 批量发片；nrm (N,3) 或 (N,n,3) 为体积法线；宽度方向取与法线、切线都垂直。"""
    P = np.asarray(P, float)
    N, n, _ = P.shape
    T = unit(np.gradient(P, axis=1))
    nr = np.asarray(nrm, float)
    if nr.ndim == 2:
        nr = np.broadcast_to(nr[:, None], P.shape)
    f = nr if face is None else np.broadcast_to(np.asarray(face, float), P.shape)
    S = unit(np.cross(T, f))
    a = rs.uniform(-twist, twist, (N, 1, 1))
    S = S * np.cos(a) + unit(np.cross(T, S)) * np.sin(a)
    w = np.broadcast_to(np.asarray(w, float).reshape(-1, 1) if np.ndim(w) else w, (N, 1)) * rs.uniform(0.75, 1.25, (N, 1))
    t = np.linspace(0, 1, n)
    ww = (w * (1 - (1 - taper) * t ** 2))[..., None] / 2
    V = np.stack([P - S * ww, P + S * ww], 2).reshape(-1, 3)
    nn = unit(nr - T * (nr * T).sum(-1, keepdims=True) * 0.8)
    NR = np.repeat(nn.reshape(-1, 3), 2, 0)
    k = rs.randint(0, tiles, (N, 1))
    fl = rs.randint(0, 2, (N, 1))
    u0, u1 = (k + 0.03) / tiles, (k + 0.97) / tiles
    U = np.stack([np.where(fl, u0, u1) + 0 * t, np.where(fl, u1, u0) + 0 * t], 2)
    UV = np.stack([U, np.broadcast_to((1 - t)[None, :, None], U.shape)], -1).reshape(-1, 2)
    a = (np.arange(N)[:, None] * n * 2 + np.arange(n - 1)[None] * 2).ravel()
    mb.add(V, np.stack([a, a + 1, a + 3, a + 2], 1), UV, NR)


# 髯口铁丝沿上唇、两颊绕到耳前（x, y）
WIRE = np.array([(0, -104.5), (14, -103), (28, -97), (40, -87), (51, -71), (60, -50), (67, -27), (72, -6)], float)


def wire_pt(x, z=-60.0):
    ax = np.abs(x)
    y = np.interp(ax, WIRE[:, 0], WIRE[:, 1])
    return np.stack([x, y, z + 0.0032 * ax ** 2 + 0 * ax], -1)


def _curtain(b, col, xs, L, rs, layers=3, w=5.0, flare=1.0, n=16, tail=0.18, z0=-60.0, chest=-168.0, wave=2.0, puff=0.0, gather=None, lift=0.0):
    """从挂点 xs 垂下的一幅须。chest: 垂过胸前时的 y。"""
    N = len(xs)
    ly = rs.uniform(0, 1, N)
    o = wire_pt(xs, z0) + np.stack([0 * xs, -1.0 - ly * 5.0, -np.abs(rs.randn(N)) * 4.0 + 2.0], 1)
    t = np.linspace(0, 1, n)[None]
    LL = (L * (1 - tail * rs.uniform(0, 1, N) ** 2) * (1 - 0.10 * np.abs(xs / 60) ** 2))[:, None]
    c = np.zeros(N) if gather is None else gather
    x1 = c + (xs - c) * flare
    X = xs[:, None] + (x1 - xs)[:, None] * (t ** 0.8) + puff * np.sign(xs)[:, None] * np.sin(np.pi * t) * 1.0
    Z = o[:, 2:3] - LL * t + lift * np.sin(np.pi * np.clip(t * 3, 0, 1)) * 1.0
    ar = np.exp(-(LL * t / 9.0))  # 根部绕过铁丝，先向前再垂下
    Z = Z - 3.0 + 6.5 * np.exp(-((LL * t - 5.0) / 6.0) ** 2)
    d = np.clip((o[:, 2:3] - Z) / 260, 0, 1)
    o[:, 1] -= 0.0
    yb = chest + 0.0085 * X ** 2 - ly[:, None] * 11
    Y = o[:, 1:2] * (1 - d ** 1.15) + yb * d ** 1.15
    Y = Y - 5.0 * (1 - ar)
    ph = rs.uniform(0, 6.28, (N, 1))
    X = X + np.sin(t * 7 + ph) * wave * t
    Y = Y + np.cos(t * 6 + ph) * wave * t
    P = np.stack([X, Y, Z], -1)
    nr = unit(np.stack([X * 0.020, -np.ones_like(X), 0.25 + 0 * X], -1))
    nr = unit(nr + rs.randn(N, 1, 3) * 0.16)
    cards(b[f"hair_{col}"], P, w, nr, rs, twist=0.45)


def beard(b, style, col):
    """满髯 man / 三髯 san / 五髯 wu / 扎髯 zha。"""
    rs = b.rs
    if style == "man":
        for k, (w, nn) in enumerate(((7.5, 170), (5.0, 240), (2.6, 170))):
            _curtain(b, col, rs.uniform(-1, 1, nn) * 63, 500 - 12 * k, rs, w=w, flare=0.86, wave=2.2 + k)
    elif style in ("san", "wu"):
        gs = [(0, 13, 430, -76), (25, 13, 500, -57), (-25, 13, 500, -57)]
        if style == "wu":
            gs += [(52, 11, 470, -56), (-52, 11, 470, -56)]
        for cx, hw, L, z0 in gs:
            for w, nn in ((6.0, 58), (4.2, 74), (2.2, 56)):
                xs = cx + np.clip(rs.randn(nn) * 0.5, -1, 1) * hw
                _curtain(b, col, xs, L, rs, w=w, flare=0.42, gather=np.full(nn, cx * 1.22), z0=z0 - (8 if cx == 0 else 0), wave=2.6, tail=0.24)
    elif style == "zha":
        for sd in (1, -1):
            for w, nn in ((8.0, 90), (5.0, 130), (2.8, 90)):
                xs = sd * rs.uniform(17, 66, nn)
                _curtain(b, col, xs, 340, rs, w=w, flare=1.42, puff=16, wave=6, tail=0.4)
        for w, nn in ((8.0, 60), (5.0, 90), (2.8, 60)):  # 颏下一部，嘴露在外面
            xs = rs.uniform(-1, 1, nn) * 26
            _curtain(b, col, xs, 300, rs, w=w, flare=1.75, z0=-92, wave=6, tail=0.4)
    x = np.linspace(-72, 72, 60)
    p = wire_pt(x, -59)
    p[:, 2] = np.where(np.abs(x) > 60, p[:, 2] + (np.abs(x) - 60) * 2.2, p[:, 2])
    b["wire"].add(*tube(p, 0.9, 6))


def ear_tufts(b, col):
    """耳毛子：净角耳前向上炸开的一撮。"""
    rs = b.rs
    for sd in (1, -1):
        for w, nn in ((7, 70), (4, 90)):
            a = rs.uniform(-0.75, 0.75, nn)
            u = rs.uniform(0, 1, nn)
            o = np.stack([sd * (75 + 4 * u), -20 + 16 * a, -34 + 12 * rs.uniform(-1, 1, nn)], 1)
            d = unit(np.stack([sd * (0.75 + 0.35 * u), -0.55 + a * 0.6, 0.9 - 0.35 * np.abs(a)], 1))
            L = 82 * rs.uniform(0.7, 1.05, nn)
            t = np.linspace(0, 1, 9)[None, :, None]
            P = o[:, None] + d[:, None] * L[:, None, None] * t + np.array([sd * 14, -6, 0]) * t ** 2 * [1, 1, 1] + rs.randn(nn, 1, 3) * 3 * t
            cards(b[f"hair_{col}"], P, w, unit(d * 0.3 + [sd * 0.6, -0.8, 0.2]), rs, taper=0.25)


def fur_tube(b, path, rad, col, dens=9.0, L=13.0, w=4.0, droop=0.45):
    """毛绒长条（狐尾、毛边）：芯管 + 逆鳞式覆毛。"""
    rs = b.rs
    p = spline(path, 60)
    r = np.broadcast_to(rad, 60) if np.ndim(rad) == 0 else np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(rad)), rad)
    b[f"pom_{col}"].add(*tube(p, r * 0.72, 10))
    T, N, B = frames(p)
    ln = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    n = int(ln * dens)
    i = rs.randint(0, 60, n)
    a = rs.uniform(0, 2 * np.pi, n)
    o = np.cos(a)[:, None] * N[i] + np.sin(a)[:, None] * B[i]
    t = np.linspace(0, 1, 5)[None, :, None]
    base = p[i] + o * r[i][:, None] * 0.55 + T[i] * rs.uniform(-4, 4, (n, 1))
    d = unit(o * (1 - droop) + T[i] * 0.75 + rs.randn(n, 3) * 0.16)
    LL = (L * (0.45 + 0.55 * r[i] / r.max()) * rs.uniform(0.7, 1.2, n))[:, None, None]
    P = base[:, None] + d[:, None] * LL * t + np.array([0, 0, -1]) * LL * 0.22 * t ** 2
    cards(b[f"hair_{col}"], P, w, unit(o + rs.randn(n, 3) * 0.12), rs, taper=0.3)


def lingzi(b, base, ctrl, w=24.0):
    """雉尾翎：一根翎杆，两侧羽枝成浅 V 形，沿长度起伏。"""
    p = spline([np.asarray(base, float) + np.asarray(c, float) for c in ctrl], 130)
    t = np.linspace(0, 1, len(p))
    b["quill"].add(*tube(p, np.linspace(2.0, 0.5, len(p)), 6))
    T, N, B = frames(p, (1, 0, 0.0))
    # 羽面宽度方向：水平侧向
    side = np.cross(T, np.gradient(T, axis=0) + [0, 1e-3, 1e-3])
    side = unit(side)
    for i in range(1, len(side)):
        if side[i] @ side[i - 1] < 0:
            side[i] = -side[i]
    up = np.cross(side, T)
    ww = w * np.clip(t * 14, 0, 1) * np.clip((1 - t) * 5, 0, 1) ** 0.6 * (1 - 0.32 * t)
    for sd in (1, -1):
        rows = []
        for u in (0, 0.5, 1.0):
            rows.append(p + side * (sd * u * ww / 2)[:, None] + up * (u * ww * 0.10)[:, None] - T * (u * 5)[..., None] if False else p + side * (sd * u * ww / 2)[:, None] + up * (u * ww * 0.10)[:, None])
        R = np.stack(rows, 1)
        n, c, _ = R.shape
        a = (np.arange(n - 1)[:, None] * c + np.arange(c - 1)[None]).ravel()
        uv = np.stack([np.tile(0.5 + sd * np.array([0, 0.25, 0.5]), n), np.repeat(1 - t, c)], 1)
        b["feather"].add(R.reshape(-1, 3), np.stack([a, a + 1, a + c + 1, a + c], 1), uv)
    return p
