"""八张脸谱（柱面展开贴图）。横轴 s=80·φ，纵轴 z，毫米。

勾脸按行内次序分层：揉底色 → 勾眉窝眼窝 → 鼻窝嘴窝 → 细纹与点缀 → 定妆。
stages 参数可只画到第 n 步，供网页“勾脸步骤”逐层展示。
"""
import math
import os
import sys
import numpy as np
from atelier import Art, brush, curve, sym, mirror, rgb, mixc, xf, sheet, ROOT

sys.path.insert(0, os.path.join(ROOT, "blender"))
from face_params import CHAR, R_UV, TEX_S, TEX_Z0  # noqa: E402

INK = "#0d0b0c"
WHITE = "#f4efe6"
RED = "#b3161b"
SKIN = "#d9a988"


class Face(Art):
    def __init__(self, cid, size=2048):
        super().__init__(size, size, TEX_S, TEX_S, -TEX_S / 2, TEX_Z0, base=SKIN, rough=0.5)
        self.p = CHAR[cid]
        self.cid = cid

    def eye(self, grow=0.0, n=26, tail=0.0):
        """与雕刻出的眼裂严丝合缝的轮廓（右眼，展开坐标）。"""
        p = self.p
        ex, ey, ez = p["eye"]
        t = np.linspace(-1, 1, n)
        b = 1 - t * t
        zu = p["eye_up"] * b * (1 - 0.18 * t) + p["eye_tilt"] * t
        zl = -p["eye_lo"] * b * (1 + 0.15 * t) + p["eye_tilt"] * t
        x = ex + p["eye_w"] * t
        r = p["eye_r"] + 1.7

        def s(z):
            y = ey - np.sqrt(np.maximum(r * r - (x - ex) ** 2 - z * z, 4))
            return R_UV * np.arctan2(x, -y)
        q = np.sqrt(np.clip(b, 0, 1) + 0.08)
        ext = np.sign(t) * grow * np.abs(t) ** 6
        up = np.stack([s(zu) + ext + tail * np.clip(t, 0, 1) ** 8, zu + grow * q + ez], 1)
        lo = np.stack([s(zl) + ext + tail * np.clip(t, 0, 1) ** 8, zl - grow * q + ez], 1)
        return up, lo

    def eye_poly(self, grow=0.0):
        u, l = self.eye(grow)
        return np.vstack([u, l[::-1]])

    def base(self, color, dark=None, light=None, rough=0.42):
        """揉脸 / 抹底：四周略深，面中提亮。"""
        self.C[:] = rgb(color)
        self.R[:] = rough
        X, Z = self.grid()
        if dark:
            r = np.sqrt((X / 100) ** 2 + ((Z + 25) / 118) ** 2)
            a = np.clip((r - 0.45) / 0.65, 0, 1)[..., None] ** 1.3 * 0.75
            self.C[:] = self.C * (1 - a) + rgb(dark) * a
        if light:
            self.glow((0, 34), 46, 26, light, 0.45)
            self.glow((40, -32), 30, 26, light, 0.35, both=True)
        # 油彩手抹的浓淡
        n = self.noise(10, 5) * 0.010 + self.noise(3, 6) * 0.010
        self.C *= (1 + n * (0.3 if self.cid == "yangguifei" else 1))[..., None]

    def line(self, pts, w, color=INK, both=True, head=0.15, tail=0.4, h=0.5, rough=0.34, **k):
        self.stroke(pts, brush(w, head, tail), color, both=both, h=h, rough=rough, metal=0.0, **k)

    def shape(self, pts, color, both=True, h=0.8, rough=0.34, edge=None, ew=1.6, **k):
        """色块，可带描边（先画边、再压色）。"""
        if edge:
            c = curve(pts, True)
            self.stroke(c, ew * 2, edge, smooth=False, both=both, closed=True, h=h, rough=0.42)
        self.fill(pts, color, both=both, h=h, rough=rough, **k)

    def whole(self, half, color, edge=None, ew=1.6, h=0.8, rough=0.34, **k):
        p = sym(half)
        if edge:
            self.stroke(p, ew * 2, edge, smooth=False, closed=True, h=h, rough=0.42)
        self.fill(p, color, smooth=False, h=h, rough=rough, **k)

    def liner(self, w=1.5, wing=None, color=INK, lower=1.0):
        up, lo = self.eye(w * 0.35)
        up = np.vstack([up, wing]) if wing is not None else up
        self.line(up, w * 1.35, color, head=0.12, tail=0.12 if wing is None else 0.3)
        self.line(lo, w * lower, color, head=0.2, tail=0.15)
        # 眼睑内缘一圈都压黑
        self.stroke(np.vstack([self.eye_poly(0.0)]), 1.0, color, smooth=False, closed=True, both=True, h=0.3, rough=0.3)

    def lips(self, color, w=1.0, rough=0.26):
        p = self.p
        mw, mz, sm = p["mouth_w"] * 0.92 * w, p["mouth_z"] * p["zs"], p["smile"]
        up = [(0, mz + 7.6), (5, mz + 9.4), (mw * 0.55, mz + 5.6), (mw, mz - 0.2 + sm), (mw * 0.6, mz - 7.0), (0, mz - 11.2)]
        self.fill(sym(up), color, smooth=False, h=0.4, rough=rough)
        self.line([(-mw * 0.96, mz - 0.4 + sm), (-6, mz + 0.4), (0, mz - 0.7), (6, mz + 0.4), (mw * 0.96, mz - 0.4 + sm)], 1.0, mixc(color, "#000000", 0.75), both=False, tail=0.12)

    def finish(self, tag, stage):
        self.wobble(0.22, 8)
        if self.cid != "sunwukong":  # 勾脸只到耳前、颌下，往外是演员本来的肤色
            X, Z = self.grid()
            e = np.maximum((np.abs(X) - 104) / 9, (-Z - 128) / 10) + self.noise(9, 31) * 0.22
            m = np.clip(e, 0, 1)
            m = (m * m * (3 - 2 * m))[..., None]
            sk = rgb("#f3d3c4" if self.cid == "yangguifei" else "#c98f6c") * (1 + self.noise(5, 32)[..., None] * 0.012)
            self.C[:] = self.C * (1 - m) + sk * m
            self.R[:] = self.R * (1 - m[..., 0]) + 0.52 * m[..., 0]
        por = self.noise(0.5, 9) * 0.05 + self.noise(1.4, 10) * 0.05
        self.Hh += por
        self.R += por * 0.35 + self.noise(6, 12) * 0.02
        name = f"face_{self.cid}" + ("" if tag is None else f"_s{tag}")
        return self.save(name, nstr=2.4, nblur=1.1, size=None if tag is None else (1024, 1024))


# ------------------------------------------------------------------ 关羽 · 红整脸
def guanyu(f, st):
    f.base("#a8141a", "#6d0a10", "#c4262a", 0.40)
    if st < 2:
        return
    # 卧蚕眉：蚕头圆厚，眉身上挑入鬓
    f.shape([(7.5, 23), (9, 28.5), (17, 33), (29, 38), (43, 46), (57, 56.5), (70, 69), (71.5, 66), (64, 54), (52, 43.5), (38, 34.5), (24, 27.5), (13, 21.5)], INK, h=1.0)
    for k in range(11):  # 眉丝
        t = k / 10
        x, z = 13 + 48 * t, 24.5 + 32 * t ** 1.25
        f.line([(x, z), (x + 4, z + 5), (x + 9, z + 8.5)], 0.55, "#5b1114", h=0.2, head=0, tail=0.7)
    # 丹凤眼：上睑线一笔拖入鬓角
    f.liner(2.0, wing=[(52, 5.5), (62, 12), (73, 22)])
    f.line([(17, 7.5), (30, 11), (44, 11.5), (57, 18), (66, 26)], 1.1, INK)
    if st < 3:
        return
    # 鼻窝、法令
    f.line([(12.5, -33), (19.5, -38), (21.5, -47), (15, -53)], 1.9, INK, head=0.3)
    f.dot((6.2, -52.5), 3.4, INK, ry=2.3, both=True, h=0.3)
    f.line([(23, -44), (30, -55), (34, -70), (33, -84)], 1.1, INK)
    f.lips("#5a0a10")
    if st < 4:
        return
    # 印堂冲天纹与额纹
    f.line([(2.2, 22), (3.2, 34), (6.5, 47), (13, 62)], 1.5, INK)
    f.line([(0, 27), (0, 42), (0, 60)], 1.3, INK, both=False)
    for z, w in ((44, 20), (51, 25), (58, 29)):
        f.line([(8, z), (w * 0.7, z + 3.4), (w, z + 1)], 0.9, INK)
    f.line([(50, -1), (59, -4), (66, -10)], 0.9, INK)
    f.line([(48, -6), (55, -11), (59, -18)], 0.8, INK)
    f.line([(23, -9), (32, -13), (43, -12)], 0.8, INK, alpha=0.8)
    # “破脸”：七星痣，敬而不似
    for x, z in ((-33, -27), (36, -34), (-46, -43)):
        f.dot((x, z), 1.9, INK, h=1.2)


# ------------------------------------------------------------------ 包拯 · 黑整脸
def baozheng(f, st):
    f.base("#171416", "#0a090a", "#3a2a2b", 0.30)
    f.glow((40, -30), 26, 22, "#5a2a26", 0.40, both=True)
    if st < 2:
        return
    G = "#d8cfc4"
    # 白色蹙眉：两股拧起，眉梢上扬
    f.shape([(5, 19), (6.5, 27), (12, 35.5), (23, 42), (38, 46), (54, 45), (68, 39), (70, 36.5), (56, 40), (40, 40), (26, 35.5), (15, 28), (9, 19)], G, h=1.0, rough=0.45)
    f.line([(9.5, 22), (18, 31.5), (32, 37.5), (48, 39)], 1.4, INK, h=0.6)
    f.line([(17, 24), (30, 30.5), (45, 32), (58, 28)], 1.3, G, rough=0.45)
    # 眼：白圈细勾
    up, lo = f.eye(3.4)
    f.line(np.vstack([up, [(53, 5), (62, 11), (72, 14)]]), 1.9, G, rough=0.45, tail=0.45)
    f.line(np.vstack([lo, [(54, 0), (62, 2)]]), 1.4, G, rough=0.45)
    if st < 3:
        return
    f.line([(8, 4), (8.5, -12), (11, -27), (20, -36), (25, -46), (20, -55)], 1.9, G, rough=0.45, head=0.3)
    f.line([(27, -42), (36, -54), (41, -70), (39, -86)], 1.8, G, rough=0.45)
    f.line([(33, -44), (43, -56), (49, -72)], 1.1, G, rough=0.45)
    f.lips("#4a1014")
    if st < 4:
        return
    # 额上月牙
    t = np.linspace(-1.95, 1.95, 40)
    out = np.stack([np.sin(t) * 12.4, 53.5 - np.cos(t) * 12.4], 1)
    t2 = np.linspace(1.72, -1.72, 40)
    inn = np.stack([np.sin(t2) * 11.6, 57.6 - np.cos(t2) * 10.6], 1)
    f.fill(np.vstack([out, inn]), "#f6f1e6", smooth=False, h=1.3, rough=0.45)
    f.line([(0, 18), (0, 27), (0, 36)], 1.5, G, both=False, rough=0.45)
    f.line([(3.4, 14), (3.8, 26), (6.5, 37)], 1.2, G, rough=0.45)
    f.line([(55, -6), (64, -10), (72, -18)], 1.1, G, rough=0.45)
    f.line([(53, -12), (60, -19), (64, -28)], 1.0, G, rough=0.45)
    f.line([(20, -12), (31, -16.5), (43, -14)], 1.0, G, rough=0.45, alpha=0.8)


# ------------------------------------------------------------------ 曹操 · 水白脸
def caocao(f, st):
    f.base("#f1ebe0", "#ddd2c4", "#fbf7ef", 0.50)
    if st < 2:
        return
    GR = "#8d8580"
    f.glow((30, 9), 22, 11, "#c98d84", 0.42, both=True)
    f.glow((9, 26), 10, 14, "#b9706a", 0.35, both=True)
    # 细长刀眉：眉头拧、眉梢飞
    f.shape([(6, 17.5), (7.2, 23), (14, 26.5), (26, 31), (40, 38.5), (54, 49), (66, 62), (56, 47), (43, 35), (29, 26), (16, 21)], INK, h=0.7)
    f.line([(11, 27.5), (24, 33.5), (37, 41)], 0.8, GR)
    # 三角眼
    f.liner(1.5, wing=[(51, 4), (60, 10), (70, 20)])
    f.line([(17, 6.5), (24, 11.5), (35, 11.5), (48, 9.5), (58, 14)], 0.95, INK)
    f.line([(46, -4), (55, -2), (64, 4), (72, 11)], 0.9, INK)
    if st < 3:
        return
    f.line([(12, -32), (19.5, -37), (22, -46), (16, -53)], 1.4, INK, head=0.3)
    f.dot((6.4, -53), 3.0, INK, ry=2.0, both=True, h=0.3)
    f.line([(22, -42), (30, -54), (35, -70), (34, -88)], 1.4, INK)
    f.line([(26, -43), (35, -54), (41, -68)], 0.8, GR)
    f.lips("#a3202a", 0.9)
    if st < 4:
        return
    # 额纹：抬头三道、印堂川字
    for i, (z, w) in enumerate(((40, 19), (47, 25), (54, 30))):
        f.line([(-w, z + 1.5), (-w * 0.55, z + 4.2), (0, z), (w * 0.55, z + 4.2), (w, z + 1.5)], 1.0, INK, both=False, tail=0.25, head=0.25)
    f.line([(3.0, 15), (2.6, 24), (4.6, 34)], 1.2, INK)
    f.line([(0, 18), (0, 30)], 0.8, GR, both=False)
    f.shape([(0.0, 21), (1.7, 25.5), (0, 33), (-1.7, 25.5)], "#a3202a", both=False, h=0.4)
    # 鱼尾、眼袋、颧纹
    for a, b, c in (((55, -7), (64, -9), (73, -8)), ((54, -10), (62, -15), (70, -18)), ((51, -13), (58, -21), (64, -28))):
        f.line([a, b, c], 0.9, INK)
    f.line([(18, -8), (28, -12.5), (40, -11.5), (47, -8)], 0.9, INK)
    f.line([(21, -13), (31, -17.5), (42, -16)], 0.7, GR)
    f.line([(44, -34), (50, -46), (51, -60)], 0.8, GR)
    # 左颊一点黑痣
    f.dot((-29, -62), 1.6, INK, h=1.0)


# ------------------------------------------------------------------ 张飞 · 黑十字门蝴蝶脸
def zhangfei(f, st):
    f.base("#f2ece2", "#d9d0c4", "#fffaf2", 0.44)
    f.glow((42, -34), 30, 25, "#e88d84", 0.75, both=True)
    f.glow((0, 54), 40, 20, "#e2a39a", 0.45)
    if st < 2:
        return
    # 十字门：一笔黑从额顶贯到鼻尖，与眼窝相交成“十”字
    f.whole([(0, 82), (9.5, 82), (8.2, 60), (6.2, 42), (5.2, 26), (6.0, 10), (6.4, -6), (0, -8)], INK, h=1.0)
    # 蝶翅眼窝：眼梢向下兜圆带笑
    wing = [(7, 14), (12, 24), (24, 30), (39, 30), (54, 25), (68, 14), (77, -1), (76, -15), (69, -22), (63, -18), (66, -9), (60, -4), (51, -10), (38, -15), (24, -12), (12, -5), (7, 3)]
    f.shape(wing, INK, h=1.0)
    # 眉：黑翅之上另起一笔，眉梢卷如蝶须
    f.shape([(10, 30), (13, 41), (24, 52), (40, 58), (56, 54), (67, 43), (69, 35), (64, 33), (60, 41), (50, 46), (38, 45), (26, 39), (17, 31)], INK, h=1.0)
    f.line([(17, 35.5), (27, 44.5), (40, 50), (53, 48), (61, 41)], 1.8, WHITE, rough=0.45, tail=0.3)
    f.line([(64, 33), (71, 30), (76, 34), (74, 40), (70, 39)], 1.8, INK, tail=0.2)
    if st < 3:
        return
    # 白笑眼圈
    up, lo = f.eye(3.2)
    f.line(np.vstack([up, [(52, 1), (59, -3), (64, -10)]]), 2.0, WHITE, rough=0.45, tail=0.45)
    f.line(np.vstack([lo, [(51, -5), (57, -10)]]), 1.6, WHITE, rough=0.45)
    # 鼻：黑鼻头，鼻窝如蝶腹
    f.whole([(0, -6), (6.4, -8), (8.4, -20), (13, -31), (21, -37), (24.5, -46), (20, -54), (10, -56.5), (0, -54.5)], INK, h=1.0)
    f.line([(10.5, -28), (19, -33.5), (27, -42), (26, -53), (18, -59)], 1.8, WHITE, rough=0.45, tail=0.25)
    f.line([(0, -14), (0, -26), (0, -36)], 1.6, WHITE, both=False, rough=0.45)
    # 笑口：嘴岔高挑
    f.whole([(0, -60), (14, -60.5), (28, -58), (42, -48), (54, -36), (58, -40), (53, -54), (42, -68), (26, -79), (10, -84), (0, -84.5)], INK, h=1.0)
    f.lips("#8d1a20", 0.92)
    if st < 4:
        return
    f.line([(46, -50), (53, -45), (56.5, -42)], 1.2, WHITE, rough=0.45)
    # 额上红光与白缝
    f.whole([(0, 72), (2.8, 64), (3.4, 54), (2.2, 44), (0, 38)], "#c62a26", h=0.8, rough=0.4)
    f.line([(14.5, 72), (13, 56), (10.5, 42)], 1.4, INK)
    for z, w in ((61, 20), (67, 25)):
        f.line([(15, z), (w + 6, z + 3), (w + 16, z + 1)], 1.0, INK)
    f.line([(78, -18), (84, -10), (86, 2)], 1.4, INK)
    f.line([(66, -30), (74, -36), (78, -46)], 1.2, INK)


# ------------------------------------------------------------------ 窦尔敦 · 蓝花三块瓦
def douerdun(f, st):
    f.base("#1c4da6", "#0e2c6c", "#3a73cf", 0.38)
    if st < 2:
        return
    YE, GR = "#e7b53a", "#2f8a57"
    # 眼窝：黑瓦，外镶白边
    socket = [(8, 16), (14, 24), (27, 27), (42, 26), (57, 20), (70, 10), (79, -3), (72, -9), (62, -15), (48, -21), (32, -20), (18, -13), (9, -3)]
    f.shape(socket, INK, edge=WHITE, ew=2.4, h=1.0)
    # 眉：火焰眉三层——白、红、黑
    brow = [(9, 27), (11, 38), (21, 48), (36, 54), (50, 64), (60, 75), (59, 62), (70, 66), (64, 54), (76, 52), (64, 44), (50, 40), (34, 36), (19, 30)]
    f.shape(brow, WHITE, h=0.7, rough=0.45)
    f.shape(xf(np.array(brow) - [36, 46], 0.82, 0.0, (36.5, 46)), "#c5201f", h=0.9)
    f.shape(xf(np.array(brow) - [36, 46], 0.55, 0.02, (36, 45)), INK, h=1.0)
    if st < 3:
        return
    # 眼圈：绿白双线，眼尾上卷
    up, lo = f.eye(3.0)
    f.line(np.vstack([up, [(52, 5), (61, 8), (68, 5), (66, 0)]]), 2.0, WHITE, rough=0.45, tail=0.2)
    f.line(np.vstack([lo, [(51, -4), (58, -4)]]), 1.5, WHITE, rough=0.45)
    f.line([(16, 15), (28, 20), (43, 19), (56, 13.5)], 1.6, GR, rough=0.4)
    # 鼻窝：红地黑勾白边
    nose = [(0, -9), (6, -11), (8.5, -23), (14, -32), (22, -38), (26, -47), (21, -55), (10, -57.5), (0, -55)]
    f.whole(nose, INK, edge=WHITE, ew=2.2, h=1.0)
    f.whole([(0, -14), (3.2, -16), (4.6, -28), (6.5, -38), (0, -44)], "#c5201f", h=1.0)
    f.line([(13, -40), (18.5, -44), (17, -51)], 1.5, YE)
    # 嘴窝
    f.whole([(0, -61), (18, -62), (34, -58), (45, -50), (46, -60), (36, -74), (20, -83), (0, -86)], INK, edge=WHITE, ew=1.8, h=1.0)
    f.lips("#9e1c20", 0.92)
    if st < 4:
        return
    # 额心虎头双钩：绘其兵器
    f.whole([(0, 77), (6, 72), (7, 60), (5, 48), (6.5, 38), (3.6, 26), (0, 21)], "#c5201f", edge=WHITE, ew=1.8, h=0.9)
    hook = [(3.0, 30), (4.0, 44), (3.4, 58), (6.0, 70), (12.5, 77), (20, 74), (21.5, 66), (16.5, 62), (13, 65.5), (14.6, 69)]
    f.stroke(hook, 5.2, INK, both=True, h=1.0, rough=0.34)
    f.line(hook, 3.0, YE, h=1.2, tail=0.12, rough=0.36)
    f.line([(0.8, 38), (7.5, 40.5), (11, 45)], 2.0, YE, h=1.2)
    f.dot((0, 65), 2.6, YE, h=1.2)
    f.dot((0, 65), 1.2, INK, h=1.2)
    # 颊上卷纹
    f.line([(80, -8), (74, -20), (62, -28), (52, -29), (47, -34), (51, -39), (57, -36)], 2.6, WHITE, rough=0.45, tail=0.15)
    f.line([(80, -8), (74, -20), (62, -28), (52, -29), (47, -34), (51, -39), (57, -36)], 1.2, "#c5201f", tail=0.15)
    f.line([(84, -22), (76, -33), (66, -42), (62, -54), (68, -60), (73, -55)], 2.2, WHITE, rough=0.45, tail=0.15)
    f.line([(84, -22), (76, -33), (66, -42), (62, -54), (68, -60), (73, -55)], 0.9, INK, tail=0.15)
    f.line([(30, -30), (38, -36), (42, -45)], 1.8, WHITE, rough=0.45)
    f.line([(82, 24), (88, 14), (90, 0)], 1.8, WHITE, rough=0.45)


# ------------------------------------------------------------------ 孙悟空 · 猴脸
def sunwukong(f, st):
    GO = "#d99a22"
    f.base("#d08a1c", "#8a4f0e", "#f0bd4a", 0.44)
    X, Z = f.grid()
    # 毛流底纹：自面心向外辐射
    ang = np.arctan2(Z + 10, X)
    rad = np.hypot(X, Z + 10)
    hair = np.sin(ang * 150 + np.sin(rad * 0.22) * 2.2 + f.noise(5, 21) * 1.0) * 0.5 + 0.5
    f.C *= (0.84 + 0.26 * hair)[..., None]
    f.Hh += hair * 0.35
    if st < 2:
        return
    # 倒栗形红脸，外勾白、黑两道
    peach = [(0, 47), (7, 53), (20, 58), (37, 54), (52, 42), (60, 25), (61, 6), (56, -14), (47, -32), (37, -46), (28, -56), (0, -60)]
    f.whole(peach, "#c01a1d", edge=INK, ew=4.4, h=0.9)
    p = sym(peach)
    f.stroke(p, 4.6, "#f7ecd4", smooth=False, closed=True, h=1.0, rough=0.45)
    f.fill(p, "#c01a1d", smooth=False, h=0.8, rough=0.36)
    f.glow((0, 26), 34, 26, "#e2482f", 0.5)
    if st < 3:
        return
    # 火眼金睛：金圈、黑勾，外眼角挑起
    ring = [(12, 1), (17, 11), (29, 15.5), (42, 13), (53, 9), (60, 13), (55, 1), (47, -8), (34, -12.5), (20, -9.5)]
    f.shape(ring, "#f3bf3c", edge=INK, ew=1.7, h=1.1, rough=0.3)
    f.fill(ring, "#f3bf3c", both=True, h=1.1, rough=0.30, metal=0.65)
    f.liner(2.4, wing=[(49, 4), (55, 9)])
    # 眉：火苗短眉
    f.shape([(9, 18), (12, 26), (23, 33), (37, 34), (50, 29), (57, 21), (47, 24), (35, 26), (22, 23)], INK, h=1.0)
    f.line([(15, 23.5), (25, 28.8), (38, 29.5)], 1.5, "#f3bf3c", h=1.0)
    # 白嘴套与猴吻
    f.whole([(0, -26), (9, -28), (20, -36), (30, -48), (35, -63), (33, -80), (24, -94), (10, -101), (0, -102)], "#f6eee0", edge=INK, ew=1.4, h=0.9, rough=0.46)
    f.whole([(0, -29), (5, -31), (9, -39), (13, -46), (10, -51), (0, -52.5)], "#c01a1d", h=0.8)
    f.dot((6.0, -50.5), 3.4, INK, ry=2.2, both=True, rot=0.4, h=0.3)
    f.line([(0, -53), (0, -62)], 1.3, INK, both=False, tail=0.1)
    f.line([(-30, -61), (-21, -69), (-9, -68), (0, -63), (9, -68), (21, -69), (30, -61)], 2.0, INK, both=False, head=0.25, tail=0.25)
    f.lips("#a31a1c", 0.72)
    if st < 4:
        return
    # 额上舍利珠、毛旋
    f.dot((0, 41), 5.4, INK, h=1.0)
    f.dot((0, 41), 4.3, "#f3bf3c", h=1.4, metal=0.8, rough=0.22)
    f.dot((0, 41), 1.8, "#c01a1d", h=1.6)
    f.line([(0, 32), (0, 24), (0, 15)], 1.6, INK, both=False)
    f.line([(4, 14), (4.4, 24), (8, 33)], 1.2, INK)
    for z, x in ((-73, 21), (-79, 20), (-86, 16)):  # 嘴边须点
        for k in range(3):
            f.dot((x - k * 5.0, z - k * 0.8), 0.8, INK, both=True, h=0.6)
    for k in range(5):
        t = k / 4
        f.line([(27 + 15 * t, -22 - 5 * t + 9 * t * t), (31 + 17 * t, -28 + 10 * t), (33 + 19 * t, -35 + 13 * t)], 1.0, INK, tail=0.7)
    for k in range(34):  # 面框一圈毛笔触
        a = -0.95 + 3.14 * 1.02 * k / 33 * 0.62
        c = np.array([math.cos(a), math.sin(a)])
        o = np.array([0, 2]) + c * [67, 62]
        f.line([o, o + c * 7 + [0, -1.5], o + c * 14 + [0, -5]], 1.9, "#4a2408", tail=0.85, h=0.4)


# ------------------------------------------------------------------ 项羽 · 无双脸（寿字眉、哭眼）
def xiangyu(f, st):
    f.base("#f0eadf", "#d6ccbe", "#fdf9f0", 0.46)
    if st < 2:
        return
    # 大眼窝：眼梢下垂如泣
    f.shape([(6.5, 17), (13, 24), (27, 26), (43, 23), (58, 14), (69, -2), (74, -22), (73, -44), (67, -57), (60, -50), (59, -36), (51, -25), (39, -17), (25, -12), (12, -7), (7, 3)], INK, h=1.0)
    # 寿字眉：主笔 + 上挑卷钩
    f.shape([(9, 28), (12, 36), (24, 43), (40, 45), (55, 40), (67, 29), (76, 13), (80, -4), (76, 2), (67, 17), (54, 29), (40, 35), (25, 34)], INK, h=1.0)
    f.line([(16, 32.5), (28, 38.5), (42, 40), (54, 35.5), (64, 26.5)], 1.6, WHITE, rough=0.45, tail=0.3)
    f.line([(38, 46), (47, 54), (59, 55), (66, 48), (63, 42), (57, 45)], 2.8, INK, tail=0.15)
    f.line([(22, 43), (28, 53), (38, 59), (47, 60)], 2.4, INK)
    if st < 3:
        return
    up, lo = f.eye(3.0)
    f.line(np.vstack([up, [(52, -4), (60, -14), (64, -27)]]), 2.0, WHITE, rough=0.45)
    f.line(np.vstack([lo, [(50, -9), (55, -16)]]), 1.6, WHITE, rough=0.45)
    # 钢叉鼻窝
    f.whole([(0, 6), (3.2, 4), (4.4, -10), (8, -24), (14, -33), (22, -39), (26, -48), (21, -56), (10, -58), (0, -55.5)], INK, h=1.0)
    f.line([(0, -4), (0, -18), (0, -32)], 1.7, WHITE, both=False, rough=0.45)
    f.line([(13, -40), (18.5, -44), (17.5, -51)], 1.3, WHITE, rough=0.45)
    f.whole([(0, -61), (16, -62), (32, -66), (45, -77), (52, -92), (47, -93), (38, -86), (22, -84), (0, -87)], INK, h=1.0)
    f.lips("#8d1a20", 0.92)
    if st < 4:
        return
    # 额间“寿”字
    f.line([(0, 80), (0, 60), (0, 42), (0, 24)], 3.6, INK, both=False, tail=0.3, head=0.1)
    for z, w, b in ((68, 13, 2.2), (60, 10, 2.0), (52, 14, 2.2), (43.5, 8.5, 1.9)):
        f.line([(-w, z - 1.8), (-w * 0.5, z + 0.6), (0, z), (w * 0.5, z + 0.6), (w, z - 1.8)], b, INK, both=False, head=0.2, tail=0.2)
    f.line([(13, 66), (17, 60), (15.5, 54)], 1.8, INK, tail=0.2)
    f.dot((0, 74.5), 3.0, "#b3161b", h=1.2)
    f.line([(30, -24), (40, -31), (47, -43), (49, -58)], 1.6, INK)
    f.line([(82, -8), (84, -26), (80, -44)], 1.8, INK)
    f.glow((38, -46), 14, 16, "#caa79a", 0.35, both=True)


# ------------------------------------------------------------------ 杨贵妃 · 旦角俊扮
def yangguifei(f, st):
    f.base("#fbe9e2", "#f6d5cb", "#fff7f3", 0.46)
    if st < 2:
        return
    X, Z = f.grid()
    # 胭脂：上眼睑最浓，晕到颊、鬓，鼻梁留白
    f.glow((33, 0), 34, 58, "#e8677a", 0.80, 1.15, both=True, rot=-0.18)
    f.glow((34, 10), 25, 19, "#d63a55", 0.78, 1.0, both=True, rot=0.12)
    f.glow((40, -24), 24, 24, "#e97a86", 0.50, 1.3, both=True)
    br = np.clip(1 - np.abs(X) / 9.5, 0, 1) ** 0.8 * np.clip((Z + 50) / 18, 0, 1) * np.clip((40 - Z) / 22, 0, 1)
    f.C[:] = f.C * (1 - 0.85 * br[..., None]) + rgb("#fff4ee") * 0.85 * br[..., None]
    f.glow((0, -105), 20, 14, "#f2a9a8", 0.35)
    if st < 3:
        return
    BL = "#120d10"
    # 柳叶眉吊梢
    f.shape([(10, 21.5), (12, 25.0), (22, 28.6), (35, 31.8), (48, 34.4), (63, 38), (50, 32.0), (37, 28.6), (24, 24.8)], BL, h=0.5)
    # 吊眼：上眼线拖长、眼尾挑
    f.liner(1.9, wing=[(54, 7), (63, 13), (71, 20)], color=BL, lower=0.9)
    f.line([(47, -1.5), (54, 2.5), (61, 8)], 1.0, BL)
    f.line([(15, 8.5), (28, 14), (42, 13.5), (54, 14)], 0.9, "#7d2434", alpha=0.85)
    up, lo = f.eye(1.2)
    for k in range(9):  # 睫毛
        a = up[10 + k * 2 if 10 + k * 2 < len(up) else -1]
        f.line([a, a + [1.6 + k * 0.25, 2.6]], 0.45, BL, tail=0.8, h=0.2)
    if st < 4:
        return
    # 樱桃口
    f.lips("#c4122c", 0.84, 0.20)
    mz = f.p["mouth_z"] * f.p["zs"]
    f.glow((5, mz - 5.5), 6, 2.6, "#f0697a", 0.55, both=True)
    # 眉心花钿
    for a in np.radians([90, 162, 234, 306, 18]):
        f.fill(xf([(0, 0.8), (1.7, 2.6), (1.3, 5.0), (0, 6.0), (-1.3, 5.0), (-1.7, 2.6)], 0.92, a - math.pi / 2, (0, 34)), "#c4122c", h=0.9, rough=0.3)
    f.dot((0, 34), 1.2, "#f1c04a", h=1.3, metal=0.9, rough=0.25)


ALL = dict(guanyu=guanyu, baozheng=baozheng, caocao=caocao, zhangfei=zhangfei, douerdun=douerdun, sunwukong=sunwukong, xiangyu=xiangyu, yangguifei=yangguifei)


def job(a):
    cid, st = a
    f = Face(cid)
    ALL[cid](f, st)
    return f.finish(None if st == 4 else st, st)


if __name__ == "__main__":
    from multiprocessing import Pool
    ids = [a for a in sys.argv[1:] if a in ALL] or list(ALL)
    sts = (4,) if "--final" in sys.argv else (1, 2, 3, 4)
    with Pool(8) as p:
        p.map(job, [(c, s) for c in ids for s in sts], chunksize=1)
    sheet([f"face_{c}" for c in ids], os.path.join(ROOT, "build", "preview", "faces.png"), crop=(0.1, 0.92, 0.15, 0.85))
