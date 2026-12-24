"""画室：脸谱与刺绣共用的矢量绘制器（opencv 光栅化，按包围盒局部合成，4K 画布也很快）。

每一笔同时写入 颜色 / 高度 / 粗糙度 / 金属度，因此颜料有厚薄、绣线有走向、金线会反光。
坐标单位毫米，横轴向右、纵轴向上。
"""
import os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "tex")
os.makedirs(OUT, exist_ok=True)


def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255
    return np.asarray(c, np.float32)


def mixc(a, b, t):
    return rgb(a) * (1 - t) + rgb(b) * t


def curve(pts, closed=False, n=14):
    """Catmull-Rom。"""
    p = np.asarray(pts, float)
    if len(p) < 3:
        return p
    P = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    k = len(p) if closed else len(p) - 1
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * P[i + 1] + (P[i + 2] - P[i]) * t + (2 * P[i] - 5 * P[i + 1] + 4 * P[i + 2] - P[i + 3]) * t ** 2 + (3 * P[i + 1] - P[i] - 3 * P[i + 2] + P[i + 3]) * t ** 3) for i in range(k)]
    out = np.vstack(out)
    return out if closed else np.vstack([out, p[-1]])


def ribbon(c, w):
    """c 为已加密的折线，w 为逐点宽度。"""
    c = np.asarray(c, float)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    n = np.stack([-d[:, 1], d[:, 0]], 1) * (np.broadcast_to(w, len(c))[:, None] / 2)
    return np.vstack([c + n, (c - n)[::-1]])


def brush(w, head=0.12, tail=0.35):
    """毛笔笔势：起笔略收、中段饱满、收笔出锋。"""
    def f(t):
        a = np.clip(t / head, 0, 1) ** 0.6 * 0.6 + 0.4 if head else 1
        b = np.clip((1 - t) / tail, 0, 1) ** 0.75 if tail else 1
        return w * np.minimum(a, 1) * np.maximum(b, 0.06)
    return f


def mirror(p):
    return np.asarray(p, float) * [-1, 1]


def sym(half):
    """右半轮廓（从上中线到下中线）→ 左右对称闭合轮廓。"""
    h = curve(half)
    return np.vstack([h, mirror(h)[::-1]])


def xf(p, s=1.0, rot=0.0, at=(0, 0), flip=False):
    p = np.asarray(p, float) * [(-s if flip else s), s]
    c, n = np.cos(rot), np.sin(rot)
    return p @ np.array([[c, n], [-n, c]]) + np.asarray(at, float)


class Art:
    def __init__(self, W, H, w_mm, h_mm, x0=0.0, y0=0.0, base="#888888", rough=0.5, metal=0.0, seed=1):
        self.W, self.H, self.x0, self.y0 = W, H, x0, y0
        self.kx, self.ky = W / w_mm, H / h_mm
        self.k = (self.kx * self.ky) ** 0.5
        self.C = np.empty((H, W, 3), np.float32)
        self.C[:] = rgb(base)
        self.Hh = np.zeros((H, W), np.float32)
        self.R = np.full((H, W), rough, np.float32)
        self.M = np.full((H, W), metal, np.float32)
        self.rs = np.random.RandomState(seed)

    def px(self, p):
        p = np.asarray(p, float)
        return np.stack([(p[:, 0] - self.x0) * self.kx, self.H - (p[:, 1] - self.y0) * self.ky], 1)

    def grid(self, box=None):
        a, b, c, d = box or (0, self.H, 0, self.W)
        x = self.x0 + (np.arange(c, d, dtype=np.float32) + 0.5) / self.kx
        y = self.y0 + (self.H - np.arange(a, b, dtype=np.float32) - 0.5) / self.ky
        return np.meshgrid(x, y)

    def raster(self, polys, blur=0.0, pad=3):
        q = [self.px(p) for p in polys]
        lo = np.min([a.min(0) for a in q], 0)
        hi = np.max([a.max(0) for a in q], 0)
        pd = pad + int(blur * self.k * 3)
        c, a = np.floor(lo).astype(int) - pd
        d, b = np.ceil(hi).astype(int) + pd
        a, b, c, d = max(a, 0), min(b, self.H), max(c, 0), min(d, self.W)
        if b <= a or d <= c:
            return None, None
        m = np.zeros((b - a, d - c), np.uint8)
        for p in q:
            cv2.fillPoly(m, [np.round((p - [c, a]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        m = m.astype(np.float32) / 255
        if blur > 0:
            m = cv2.GaussianBlur(m, (0, 0), blur * self.k)
        return m, (a, b, c, d)

    def put(self, m, box, color, h=0.0, rough=None, metal=None, alpha=1.0, stitch=None, puff=0.0, sheen=0.0):
        """stitch: (角度rad, 线距mm, 强度)；puff: 垫绣鼓起高度，用距离变换成形。"""
        if m is None:
            return
        a, b, c, d = box
        A = m * alpha
        S = (slice(a, b), slice(c, d))
        col = color(*self.grid(box)) if callable(color) else rgb(color)
        hh = np.full(m.shape, h, np.float32)
        if puff:
            dt = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / self.k
            r = max(dt.max(), 1e-3)
            hh += puff * np.sqrt(np.clip(1 - (1 - np.clip(dt / min(r, 6), 0, 1)) ** 2, 0, 1))
        if stitch:
            ang, per, amp = stitch
            X, Y = self.grid(box)
            u = X * np.sin(ang) - Y * np.cos(ang)
            v = X * np.cos(ang) + Y * np.sin(ang)
            row = np.floor(u / per)
            jit = np.sin(row * 12.9898) * 43758.5453
            jit -= np.floor(jit)
            tw = 0.5 + 0.5 * np.cos(2 * np.pi * u / per)
            seg = np.abs(((v / (per * 9) + jit) % 1) - 0.5) * 2
            line = tw * (0.75 + 0.25 * np.clip(seg * 6, 0, 1))
            hh += amp * 0.5 * line
            col = np.broadcast_to(col, m.shape + (3,)) * (1 - 0.16 * amp + 0.2 * amp * line + 0.10 * (jit - 0.5))[..., None]
        A3 = A[..., None]
        self.C[S] = self.C[S] * (1 - A3) + col * A3
        self.Hh[S] = self.Hh[S] * (1 - A) + np.maximum(hh, 0) * A + self.Hh[S] * A * (0.35 if not puff else 0.0)
        if rough is not None:
            self.R[S] = self.R[S] * (1 - A) + rough * A
        if metal is not None:
            self.M[S] = self.M[S] * (1 - A) + metal * A

    def fill(self, pts, color, smooth=True, both=False, blur=0.0, **k):
        polys = pts if isinstance(pts, list) and np.ndim(pts[0]) == 2 else [pts]
        polys = [curve(p, True) if smooth else np.asarray(p, float) for p in polys]
        for ps in ([polys, [mirror(p) for p in polys]] if both else [polys]):
            self.put(*self.raster(ps, blur), color, **k)

    def stroke(self, pts, w, color, smooth=True, both=False, closed=False, blur=0.0, **k):
        c = curve(pts, closed) if smooth else np.asarray(pts, float)
        if closed:
            c = np.vstack([c, c[:2]])
        ww = w(np.linspace(0, 1, len(c))) if callable(w) else np.full(len(c), float(w))
        r = ribbon(c, ww)
        for q in ([r, mirror(r)] if both else [r]):
            # 细分成段绘制，避免自交处被奇偶填充挖空
            n = len(c)
            seg = max(2, min(12, n - 1))
            parts = []
            for i in range(0, n - 1, seg):
                j = min(i + seg, n - 1)
                parts.append(np.vstack([q[i:j + 1], q[2 * n - 1 - j:2 * n - i]]))
            self.put(*self.raster(parts, blur), color, **k)

    def dot(self, c, r, color, ry=None, both=False, rot=0.0, **k):
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        p = xf(np.stack([np.cos(t) * r, np.sin(t) * (ry or r)], 1), 1, rot, c)
        self.fill(p, color, smooth=False, both=both, **k)

    def glow(self, c, rx, ry, color, alpha=1.0, power=1.5, both=False, rot=0.0):
        """揉色：柔和晕染，不改变厚度。"""
        X, Y = self.grid()
        m = 0
        for sx in ((1, -1) if both else (1,)):
            dx, dy = X - c[0] * sx, Y - c[1]
            ca, sa = np.cos(rot * sx), np.sin(rot * sx)
            u, v = dx * ca + dy * sa, -dx * sa + dy * ca
            m = np.maximum(m, np.clip(1 - np.sqrt((u / rx) ** 2 + (v / ry) ** 2), 0, 1) ** power)
        a = (m * alpha)[..., None]
        self.C[:] = self.C * (1 - a) + rgb(color) * a

    def noise(self, scale_mm, seed=0):
        r = np.random.RandomState(seed)
        n = r.randn(max(4, int(self.H / (scale_mm * self.ky)) + 3), max(4, int(self.W / (scale_mm * self.kx)) + 3)).astype(np.float32)
        n = cv2.resize(n, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        return n / (n.std() + 1e-6)

    def wobble(self, amp_mm=0.25, scale_mm=9.0):
        """手绘感：整幅做轻微的低频扭动。"""
        gx, gy = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        gx += self.noise(scale_mm, 3) * amp_mm * self.kx
        gy += self.noise(scale_mm, 4) * amp_mm * self.ky
        for n in ("C", "Hh", "R", "M"):
            setattr(self, n, cv2.remap(getattr(self, n), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))

    def normal(self, strength, blur=0.0):
        h = self.Hh if not blur else cv2.GaussianBlur(self.Hh, (0, 0), blur)
        gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8 * strength
        gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8 * strength
        n = np.stack([-gx, gy, np.ones_like(gx)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def save(self, name, nstr=3.0, nblur=0.6, size=None):
        def w(arr, suf, q):
            im = np.clip(arr * 255 + 0.5, 0, 255).astype(np.uint8)[..., ::-1]
            if size:
                im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
            p = os.path.join(OUT, f"{name}_{suf}.png")
            ok, buf = cv2.imencode(".png", im, [cv2.IMWRITE_PNG_COMPRESSION, 2])
            buf.tofile(p)  # 路径含中文，不能直接用 imwrite
        w(self.C, "base", 92)
        w(np.stack([np.ones_like(self.R), np.clip(self.R, 0.04, 1), np.clip(self.M, 0, 1)], -1), "orm", 90)
        w(self.normal(nstr, nblur) * 0.5 + 0.5, "nrm", 90)
        return name


def sheet(names, path, crop=None, cols=4, th=512):
    ims = []
    for n in names:
        im = cv2.imdecode(np.fromfile(os.path.join(OUT, f"{n}_base.png"), np.uint8), 1)
        if crop:
            H, W = im.shape[:2]
            im = im[int(crop[0] * H):int(crop[1] * H), int(crop[2] * W):int(crop[3] * W)]
        ims.append(cv2.resize(im, (int(th * im.shape[1] / im.shape[0]), th), interpolation=cv2.INTER_AREA))
    w = max(i.shape[1] for i in ims)
    ims = [cv2.copyMakeBorder(i, 0, 4, 0, w - i.shape[1] + 4, cv2.BORDER_CONSTANT) for i in ims]
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    s = np.vstack([np.hstack(ims[r:r + cols]) for r in range(0, len(ims), cols)])
    cv2.imencode(".png", s)[1].tofile(path)
