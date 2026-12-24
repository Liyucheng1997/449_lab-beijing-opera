"""眼球、发丝图集、雉翎、锦缎与乌纱底纹。"""
import os
import cv2
import numpy as np
from atelier import Art, OUT, rgb, curve, xf, brush

rs = np.random.RandomState(3)


def png(a, name):
    a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    a = a[..., [2, 1, 0] + ([3] if a.shape[-1] == 4 else [])]
    cv2.imencode(".png", a)[1].tofile(os.path.join(OUT, name))


def eye(name, iris=(0.20, 0.10, 0.05), rim=(0.05, 0.03, 0.02)):
    N = 1024
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    u, v = (x + .5) / N * 2 - 1, 1 - (y + .5) / N * 2
    r, a = np.hypot(u, v), np.arctan2(v, u)
    c = np.ones((N, N, 3), np.float32) * np.array([0.90, 0.87, 0.83], np.float32)
    c *= (1 - 0.35 * np.clip((r - 0.55) / 0.45, 0, 1)[..., None] * np.array([0.6, 1.0, 1.0]))
    for _ in range(46):  # 血丝
        a0 = rs.uniform(0, 6.28)
        q = np.array([[np.cos(a0 + rs.randn() * 0.012 * k) * (0.98 - k * 0.05), np.sin(a0 + rs.randn() * 0.012 * k) * (0.98 - k * 0.05)] for k in range(rs.randint(3, 8))])
        p = np.stack([(q[:, 0] + 1) / 2 * N, (1 - q[:, 1]) / 2 * N], 1)
        m = np.zeros((N, N), np.uint8)
        cv2.polylines(m, [np.round(p * 16).astype(np.int32)], False, 255, 1, cv2.LINE_AA, 4)
        c = c * (1 - (m / 255. * 0.14)[..., None] * np.array([0.1, 0.8, 0.8]))
    R = 0.56
    fib = 0.5 + 0.5 * np.sin(a * 120 + 3 * np.sin(a * 17) + 5 * np.sin(r * 26))
    f2 = 0.5 + 0.5 * np.sin(a * 43 + 1.3)
    ic = np.array(iris)[None, None] * (0.55 + 0.9 * fib * f2 + 0.6 * np.clip((r / R), 0, 1) ** 2)[..., None]
    ic = ic * (1 - np.clip((r - R * 0.80) / (R * 0.2), 0, 1)[..., None]) + np.array(rim) * np.clip((r - R * 0.80) / (R * 0.2), 0, 1)[..., None]
    m = np.clip((R - r) / 0.02, 0, 1)[..., None]
    c = c * (1 - m) + ic * m
    p = np.clip((0.235 - r) / 0.012, 0, 1)[..., None]
    c = c * (1 - p) + 0.006 * p
    png(c, name)


def hair():
    """4 列发片：中段密实、边缘与发梢散开。"""
    W, H, K = 256, 1024, 4
    A = np.zeros((H, W * K), np.float32)
    V = np.full((H, W * K), 0.55, np.float32)
    for k in range(K):
        n = (90, 70, 54, 40)[k]
        for i in range(n):
            x0 = W / 2 + np.clip(rs.randn() * 0.40, -0.92, 0.92) * W / 2
            L = H * rs.uniform(0.62, 1.0)
            t = np.linspace(0, 1, 40)
            xs = x0 + rs.uniform(-1, 1) * 9 * t ** 2 + 3.0 * np.sin(t * rs.uniform(3, 9) + rs.uniform(0, 6))
            pts = np.stack([np.clip(xs, 3, W - 3) + k * W, t * L], 1)
            m = np.zeros((H, W * K), np.uint8)
            j = int(rs.uniform(0.6, 0.86) * 40)
            cv2.polylines(m, [np.round(pts[:j] * 16).astype(np.int32)], False, 255, int(rs.choice([3, 4, 5, 6])), cv2.LINE_AA, 4)
            cv2.polylines(m, [np.round(pts[j - 1:] * 16).astype(np.int32)], False, 230, 2, cv2.LINE_AA, 4)
            m = m.astype(np.float32) / 255
            V = V * (1 - m) + rs.uniform(0.45, 1.0) * m
            A = np.maximum(A, m)
    A[:6] = np.maximum(A[:6], 0.9)
    png(np.stack([V, V, V, A], -1), "hair.png")


def feather():
    """雉翎：米白底、深褐横斑（近根密、近梢疏），羽枝斜出。"""
    W, H = 256, 4096
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, t = (x + .5) / W * 2 - 1, 1 - (y + .5) / H  # t: 0 根 → 1 梢
    au = np.abs(u)
    s = t - au * 0.010  # 横斑向梢倾斜
    ph = 46 * np.clip(s, 0, None) ** 0.85
    fr = ph % 1
    bar = np.clip((0.30 - np.abs(fr - 0.5)) / 0.07, 0, 1) * (0.75 + 0.25 * np.sin(np.floor(ph) * 7))
    core = np.clip((0.13 - np.abs(fr - 0.5)) / 0.05, 0, 1)
    base = np.array([0.86, 0.76, 0.56]) * (1 - 0.2 * au[..., None]) + np.array([0.12, 0.03, -0.06]) * np.clip(au * 1.3 - 0.4, 0, 1)[..., None]
    c = base * (1 - bar[..., None]) + np.array([0.36, 0.17, 0.07]) * bar[..., None]
    c = c * (1 - core[..., None]) + np.array([0.08, 0.04, 0.03]) * core[..., None]
    barb = 0.5 + 0.5 * np.sin((y + au * W * 0.9) * 0.9)
    c *= (0.80 + 0.28 * barb)[..., None]
    sh = np.clip(1 - au / 0.035, 0, 1)[..., None]
    c = c * (1 - sh) + np.array([0.90, 0.80, 0.58]) * sh
    n = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 1.5)
    n = (n - n.min()) / (n.max() - n.min())
    a = np.clip((0.90 - au - 0.16 * n - 0.05 * barb) * 14, 0, 1)
    split = cv2.GaussianBlur((rs.rand(H, 1) > 0.985).astype(np.float32), (0, 0), 1.2)
    a *= 1 - np.clip(split * 3, 0, 1) * np.clip(au * 3 - 1.4, 0, 1)
    png(np.concatenate([c, a[..., None]], -1), "feather.png")


CL = dict(green=("#0f5a34", "#0a3f25"), black=("#17151a", "#0c0b0e"), blue=("#163f94", "#0e2b6b"), purple=("#4c1c66", "#331045"),
          gold=("#c98f22", "#a06b12"), red=("#a81a1e", "#7c0f14"), yellow=("#e3a81f", "#bd8310"), white=("#ece5d8", "#d6cdbd"))


def tile_art(size, mm, base, rough=0.42):
    return Art(size, size, mm, mm, base=base, rough=rough)


def brocade(key):
    """锦缎：暗纹卍字锦地 + 盘金如意云与缠枝莲，四方连续，60mm 一循环。"""
    c0, c1 = CL[key]
    f = tile_art(1024, 60, c0, 0.40)
    X, Y = f.grid()
    # 斜纹缎地
    tw = 0.5 + 0.5 * np.sin((X + Y) * 2 * np.pi / 1.0)
    f.C *= (0.93 + 0.10 * tw)[..., None]
    f.Hh += tw * 0.10
    # 菱格暗纹
    d = np.abs(((X + Y) / 10) % 1 - 0.5) + np.abs(((X - Y) / 10) % 1 - 0.5)
    m = np.clip((0.09 - np.abs(d - 0.5)) / 0.05, 0, 1) * 0.55
    f.C = f.C * (1 - m[..., None]) + rgb(c1) * m[..., None]
    f.R = f.R * (1 - m) + 0.62 * m
    GO = "#dba83c"

    def lotus_(cx, cy, s):
        for k in range(8):
            a = k * np.pi / 4
            for (L, w, col) in ((8.2, 5.2, GO), (6.0, 3.4, c0)):
                pl = np.array([(0, 1.5), (w / 2, L * 0.45), (0, L), (-w / 2, L * 0.45)])
                f.fill(xf(pl, s, a, (cx, cy)), col, h=0.9 if col == GO else 0.3, rough=0.30 if col == GO else 0.45, metal=0.95 if col == GO else 0.0, stitch=(a, 0.6, 0.5) if col == GO else None)
        f.dot((cx, cy), 2.0 * s, GO, h=1.0, rough=0.28, metal=0.95)
        f.dot((cx, cy), 1.0 * s, c1, h=0.5, metal=0.0)

    def curl(cx, cy, s, rot, fl):
        t = np.linspace(0, 1, 30)
        a = t * 1.55 * 2 * np.pi
        r = 6.0 * (1 - 0.86 * t)
        p = np.stack([np.cos(a) * r, np.sin(a) * r], 1)
        p = np.vstack([[(7.6, -9.5), (7.0, -4.5)], p])
        f.stroke(xf(p, s, rot, (cx, cy), fl), brush(1.5 * s, 0.3, 0.3), GO, h=0.8, rough=0.3, metal=0.95)
        for q, rr in (((7.6, -7.5), -0.7), ((6.8, 1.5), -1.4), ((0.5, 7.0), 0.3)):
            f.fill(xf(xf([(0, 0), (1.4, 2.4), (0, 5.0), (-1.4, 2.4)], 1, rr, q), s, rot, (cx, cy), fl), GO, h=0.8, rough=0.3, metal=0.95)
    for dx in (-60, 0, 60):
        for dy in (-60, 0, 60):
            lotus_(15 + dx, 15 + dy, 1.0)
            lotus_(45 + dx, 45 + dy, 1.0)
            curl(41 + dx, 17 + dy, 1.0, 0.3, False)
            curl(13 + dx, 43 + dy, 1.0, 3.5, False)
            curl(30 + dx, 30 + dy, 0.62, 1.2, True)
            curl(0 + dx, 0 + dy, 0.62, 2.6, True)
    f.save(f"brocade_{key}", nstr=4.0, nblur=0.7)


def gauze():
    """乌纱：六角漆纱孔 + 暗金云纹。"""
    f = tile_art(1024, 40, "#0b0a0c", 0.30)
    X, Y = f.grid()
    p = 40 / 16
    py = 40 / 9.0 / 2
    m = np.zeros_like(X)
    for ox, oy in ((0, 0), (0.5, 0.5)):
        u = ((X / p + ox) % 1 - 0.5) * p
        v = ((Y / (2 * py) + oy) % 1 - 0.5) * 2 * py
        m = np.maximum(m, np.clip((0.82 - np.hypot(u, v)) / 0.25, 0, 1))
    f.C = f.C * (1 - m[..., None]) + rgb("#1f1c22") * m[..., None] * 0.8
    f.R = f.R * (1 - m) + 0.75 * m
    f.Hh += (1 - m) * 1.0
    f.save("gauze", nstr=4.0, nblur=0.8)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(8) as p:
        r = [p.apply_async(eye, ("eye_brown.png",)), p.apply_async(eye, ("eye_gold.png", (0.80, 0.42, 0.06), (0.25, 0.08, 0.0))),
             p.apply_async(hair), p.apply_async(feather), p.apply_async(gauze)] + [p.apply_async(brocade, (k,)) for k in CL]
        [x.get() for x in r]
