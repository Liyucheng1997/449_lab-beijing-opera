"""八个角色的头部雕刻：连续的面部模壳（按解剖截面插值）+ 眼睑、鼻、唇、耳、颈。

坐标：毫米；脸朝 -Y，Z 向上，原点在两眼连线中点正后方（两耳之间）。
输出 build/mesh/head_<id>.npz（verts 单位米，quads）。
"""
import os
import sys
import numpy as np
from scipy.interpolate import RectBivariateSpline

import sdfkit as S
from sdfkit import smin, smax, ssub, ell, sph, cone, curve

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "mesh")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender"))
from face_params import CHAR, NECK_CUT  # noqa: E402

PHI = np.radians([0, 14, 27, 42, 58, 74, 90, 110, 140, 180])
ZR = [95, 72, 50, 30, 14, 0, -14, -30, -46, -62, -78, -92, -104, -114, -122, -130]
# 半径表 r(z, φ)，φ=0 为正前方
RT = np.array([
    # 0    14   27   42   58   74   90  110  140  180
    [36,  36,  36,  37,  39,  40,  42,  46,  56,  62],   # 95
    [64,  64,  63,  62,  61,  61,  63,  68,  82, 92],   # 72
    [81,  81,  80,  78,  74,  73,  75,  80,  95, 106],   # 50
    [86.5, 87, 86,  81.5, 75, 73,  75,  81,  95, 106],   # 30
    [88,  88,  86,  81,  75,  73,  75,  80,  93, 103],   # 14
    [83,  79,  78.5, 79, 75.5, 73.5, 74.5, 78, 88, 96],   # 0
    [82,  81,  82.5, 82, 77,  74,  73.5, 75, 80,  86],   # -14
    [84,  84,  84.5, 81.5, 75.5, 71.5, 70.5, 71, 72, 76],   # -30
    [87,  87,  84,  78,  72,  68.5, 67,  66,  66,  70],   # -46
    [91,  90,  84,  75,  69,  65.5, 63,  61,  61,  66],   # -62
    [90.5, 89, 82,  72,  65.5, 61,  57,  54,  55,  62],   # -78
    [88.5, 87, 78,  67,  59.5, 53,  46,  44,  48,  60],   # -92
    [92,  88,  74.5, 60, 50,  42,  36,  36,  44,  58],   # -104
    [88,  82,  65,  49,  40,  33,  28,  30,  40,  56],   # -114
    [70,  64,  50,  38,  30,  25,  22,  25,  36,  54],   # -122
    [42,  40,  34,  28,  23,  20,  18,  20,  30,  50],   # -130
], float)


def head_f(p):
    R = RT.copy()
    ph = np.degrees(PHI)
    z = np.array(ZR, float)
    side = np.exp(-((ph - 72) / 34) ** 2)[None, :]
    diag = np.exp(-((ph - 38) / 20) ** 2)[None, :]
    front = np.exp(-(ph / 22) ** 2)[None, :]

    def band(c, w):
        return np.exp(-((z - c) / w) ** 2)[:, None]
    R += p["wide"] * side * band(-10, 70)
    R += p["jaw"] * np.exp(-((ph - 62) / 30) ** 2)[None, :] * band(-84, 26)
    R += p["cheekbone"] * np.exp(-((ph - 46) / 16) ** 2)[None, :] * band(-16, 13)
    R += p["cheek"] * diag * band(-50, 24)
    R += p["brow"] * np.exp(-((ph - 16) / 18) ** 2)[None, :] * band(19, 9)
    R += p["chin"] * front * band(-104, 12)
    R += p["muzzle"] * np.exp(-(ph / 24) ** 2)[None, :] * band(-64, 20)
    R += p["forehead"] * np.exp(-(ph / 34) ** 2)[None, :] * band(58, 24)
    if p["soft"]:  # 旦角：颧下饱满、下颌收圆，去掉棱面
        so = p["soft"]
        R += so * 3.6 * np.exp(-((ph - 40) / 20) ** 2)[None, :] * band(-44, 22)
        R -= so * 3.0 * np.exp(-((ph - 34) / 14) ** 2)[None, :] * band(-92, 18)
        R -= so * 7.0 * np.exp(-((ph - 62) / 28) ** 2)[None, :] * band(-88, 26)
        R -= so * 4.0 * np.exp(-((ph - 30) / 16) ** 2)[None, :] * band(-108, 14)
        R += so * 1.6 * np.exp(-((ph - 30) / 20) ** 2)[None, :] * band(8, 14)
    zi = z[::-1]
    spl = RectBivariateSpline(zi, np.r_[-PHI[2:0:-1], PHI, 2 * np.pi - PHI[-2:-4:-1]],
                              np.concatenate([R[::-1][:, 2:0:-1], R[::-1], R[::-1][:, -2:-4:-1]], 1), kx=3, ky=3, s=0)
    # 半径表烘成查找表，双线性取样（比逐点样条快两个数量级）
    lz, lp = np.linspace(-130, 95, 901), np.linspace(0, np.pi, 721)
    LUT = spl(lz, lp).astype(np.float32)

    def radius(z_, phi_):
        a = (z_ + 130) / 225 * 900
        b = phi_ / np.pi * 720
        i = np.clip(a.astype(np.int32), 0, 899)
        j = np.clip(b.astype(np.int32), 0, 719)
        a, b = a - i, b - j
        return (LUT[i, j] * (1 - a) + LUT[i + 1, j] * a) * (1 - b) + (LUT[i, j + 1] * (1 - a) + LUT[i + 1, j + 1] * a) * b
    ex, ey, ez = p["eye"]
    er = p["eye_r"]
    ew, eu, el, et = p["eye_w"], p["eye_up"], p["eye_lo"], p["eye_tilt"]
    ns = p["nose"]

    def f(P):
        X, Y, Z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        if p["zs"] != 1.0:  # 下半脸按比例收短
            Z = np.where(Z > 0, Z, np.where(Z > -120 * p["zs"], Z / p["zs"], Z - 120 * (1 - p["zs"])))
        Q = np.stack([X, Y, Z], 1)  # 左右对称
        phi = np.arctan2(X, -Y)
        rho = np.sqrt(X * X + Y * Y)
        zc = np.clip(Z, -130, 95)
        r = radius(zc, phi)
        mould = (rho - r) * 0.86
        mould = np.maximum(mould, np.maximum(Z - 95, -130 - Z) * 0.9)
        d = smin(mould, ell(Q, (0, 13, 26), (77, 99, 93)), 12)
        # 颈与胸锁乳突肌
        nr = p["neck"]
        d = smin(d, cone(Q, (0, 16, -60), (0, 26, -240), nr, nr + 4), 16)
        d = smin(d, curve(Q, [(54, 24, -56), (38, 2, -120), (12, -14, -205)], [6, 7.5, 6]) + 1.5, 16)
        if p["adam"]:
            d = smin(d, ell(Q, (0, -31.5, -152), (7, 8, 12)), 14)
        # 眉弓
        d = smin(d, curve(Q, [(8, -86.5, 17), (24, -83.5, 21), (42, -71, 19), (54, -57, 12)], [5.5, 6.2, 5.4, 4.5]) + 1.6 - p["brow"] * 0.25 + p["soft"] * 3.5, 9)
        # 眼窝
        d = ssub(d, ell(Q, (ex + 1, ey - 16.5, ez + 1.5), (18.5, 12 - 2.5 * p["soft"], 10.5)), 8 + 3 * p["soft"])
        d = ssub(d, ell(Q, (13.5, -90, 3), (6, 9, 7)), 8)  # 内眼角凹
        # 眼睑：球壳 + 上睑褶
        lid = sph(Q, (ex, ey, ez), er + 1.7)
        lid = np.maximum(lid, ell(Q, (ex, ey - 4, ez), (er + 7, er + 6, 13.2)))
        d = smin(d, lid, 5)
        tt = np.clip((X - ex) / ew, -1, 1)
        bell = 1 - tt * tt
        zu = eu * bell * (1 - 0.18 * tt) + et * tt
        zl = -el * bell * (1 + 0.15 * tt) + et * tt
        dz = Z - ez
        dy = np.abs(np.sqrt((X - ex) ** 2 + (Y - ey) ** 2 + dz * dz) - er - 1.7)
        crease = np.sqrt((dz - zu * 1.0 - 3.1 - 1.2 * bell) ** 2 + dy ** 2) - 0.55
        crease = np.where(np.abs(X - ex) < ew + 5, crease, 9)
        d = ssub(d, crease, 1.6)
        bag = np.sqrt((dz - zl + 5.2 + 0.8 * bell) ** 2 + dy ** 2) - 0.1 + p["soft"] * 1.2
        bag = np.where(np.abs(X - ex) < ew + 1, bag, 9)
        d = ssub(d, bag, 1.8)
        op = np.maximum(np.maximum(dz - zu, zl - dz), np.abs(X - ex) - ew)
        op = np.maximum(op, Y - (ey + 2))
        op = np.maximum(op, -Y - 110)
        d = smax(d, -op, 0.9)
        # 鼻
        d = smin(d, cone(Q, (0, -74, 8), (0, -83, -40), 9.0, 15.5 * ns["w"]), 8)   # 鼻体楔形
        d = smin(d, curve(Q, [(0, -82, 14), (0, -86 - ns["b"], -3), (0, -95 - ns["b"], -21), (0, -102.5 - ns["l"], -36)], [5.4, 5.8 * ns["w"], 6.6 * ns["w"], 8.0 * ns["w"]]), 8)
        d = smin(d, sph(Q, (0, -104 - ns["l"], -41), 8.8 * ns["w"]), 5)
        d = smin(d, cone(Q, (0, -103 - ns["l"], -47.5), (0, -92, -52), 4.0, 4.6), 4)
        aw = ns["w"]
        d = smin(d, ell(Q, (12.4 * aw, -95.5 - ns["l"] * 0.6, -45), (6.8 * aw, 10, 7.0)), 5.0)
        d = ssub(d, curve(Q, [(11.5 * aw, -103 - ns["l"], -37), (18.5 * aw, -95, -37), (21.6 * aw, -87, -44), (19 * aw, -88, -52)], [0.1, 0.7, 1.0, 0.5]), 3.4)
        d = ssub(d, ell(Q, (7.0 * aw, -98 - ns["l"] * 0.8, -52), (3.6 * aw, 6.0, 3.4)), 1.6)
        # 法令纹
        nl = p["naso"]
        if nl > 0:
            g = curve(Q, [(20, -91, -42), (28, -86.5, -54), (33, -82.5, -67), (34, -80, -78)], [0.2, 0.9 * nl, 0.4 * nl, -3.5])
            d = ssub(d, g, 6)
        # 人中
        d = ssub(d, cone(Q, (0, -100.5, -54), (0, -103, -61.5), 1.4, 2.0), 3)
        # 唇
        mw, mz, lf = p["mouth_w"], p["mouth_z"], p["lip"]
        my = 2.6 - p["muzzle"]
        up = curve(Q, [(0, -96.0 + my, mz + 4.0), (6.5, -96.0 + my, mz + 5.0), (mw * 0.6, -91.5 + my, mz + 2.4), (mw, -83.0 + my, mz - 0.2 + p["smile"])],
                   [4.0 * lf, 4.2 * lf, 3.0 * lf, 1.2], n=15)
        lo = curve(Q, [(0, -94.2 + my, mz - 5.6), (8, -93.6 + my, mz - 5.4), (mw * 0.65, -89.6 + my, mz - 3.6), (mw * 0.97, -83.2 + my, mz - 0.6 + p["smile"])],
                   [5.0 * lf, 4.8 * lf, 3.4 * lf, 1.2], n=15)
        d = smin(d, up, 3.2)
        d = smin(d, lo, 3.2)
        seam = curve(Q, [(0, -101.5 + my, mz - 0.6), (6, -101.3 + my, mz + 0.4), (mw * 0.6, -96 + my, mz - 0.6), (mw * 1.02, -86 + my, mz - 0.4 + p["smile"])],
                     [0.55, 0.55, 0.5, 0.5], n=15)
        slab = np.abs(Z - np.interp(X, [0, 6, mw * 0.6, mw], [mz - 0.6, mz + 0.4, mz - 0.6, mz - 0.4 + p["smile"]])) - 0.35
        slab = np.maximum(slab, X - mw * 1.0)
        slab = np.maximum(slab, Y - (-90 + my + (X / mw) ** 2 * 8))
        d = ssub(d, np.minimum(seam, slab), 1.3)
        d = ssub(d, sph(Q, (mw + 1.6, -83.5 + my - 1.5 * p["soft"], mz - 1 + p["smile"]), 1.6 - p["soft"]), 4.5)
        d = ssub(d, ell(Q, (0, -97.5 + my, mz - 16), (13, 5.5, 3.2)), 5)
        # 耳
        ca, sa = np.cos(np.radians(24)), np.sin(np.radians(24))
        ex0, ey0, ez0 = 74.5 + p["wide"] * 0.6, 10.0, -12.0
        dx, dyy, dzz = X - ex0, Y - ey0, Z - ez0
        lx = dx * ca - dyy * sa      # 外法向
        ly = dx * sa + dyy * ca      # 向后
        L = np.stack([lx, ly, dzz + ly * 0.18], 1).astype(np.float32)
        plate = ell(L, (0, 4, 2), (3.0, 15.5, 28))
        helix = curve(L, [(1.0, -7, 4), (2.6, -8, 16), (3.6, 1, 28), (3.8, 14, 24), (3.4, 19, 8), (2.6, 16, -10), (1.6, 8, -20)],
                      [2.0, 2.3, 2.6, 2.7, 2.5, 2.1, 2.0], n=24)
        anti = curve(L, [(1.2, 2, 18), (2.4, 9, 9), (2.6, 9.5, -4), (2.2, 3, -14)], [1.6, 2.2, 2.4, 1.9], n=15)
        lobe = ell(L, (1.4, 3, -24), (3.2, 7.5, 9))
        trag = ell(L, (2.2, -7, -5), (2.6, 3.6, 5))
        ear = smin(plate, helix, 2.0)
        ear = ssub(ear, ell(L, (4.5, 0, -4), (5.2, 6.2, 10.5)), 2.5)
        ear = smin(ear, anti, 1.8)
        ear = smin(ear, lobe, 3)
        ear = smin(ear, trag, 2)
        d = smin(d, ear, 4.5)
        return np.maximum(d, NECK_CUT * 1000 - P[:, 2])
    return f


def build(cid, h=0.75):
    p = CHAR[cid]
    v, q = S.mesh(head_f(p), (-100, -130, NECK_CUT * 1000 - 6), (100, 126, 128), h, smooth=3, sym=True)
    np.savez_compressed(os.path.join(OUT, f"head_{cid}.npz"), v=(v / 1000).astype(np.float32), q=q.astype(np.int32))
    print(cid, len(v), len(q))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    from multiprocessing import Pool
    with Pool(8) as pool:  # 每个角色一个进程
        pool.map(build, sys.argv[1:] or list(CHAR), chunksize=1)
