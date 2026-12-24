"""手型：骨架参数化的 SDF 手。腕在原点，+Z 指向指尖，掌心朝 -Y，拇指在 +X（左手由镜像得到）。"""
import math
import os
import sys
import numpy as np
import sdfkit as S
from sdfkit import smin, ssub, ell, cone

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "mesh")
# 指根 (x, y, z)、三节长、根部半径、外展角
F = [((25, 0, 88), (43, 26, 21), 8.8, 7), ((8, 2, 92), (47, 29, 22), 9.0, 1), ((-9, 1, 88), (43, 27, 21), 8.6, -5), ((-24, -2, 80), (34, 20, 18), 7.6, -12)]
# 每指三节屈曲角；拇指：根方向 (屈, 展)，两节屈
POSE = dict(
    grip=([(72, 88, 50), (76, 90, 50), (78, 90, 50), (80, 88, 48)], (58, 28, 30, 38)),
    belt=([(38, 62, 34), (42, 64, 36), (46, 64, 36), (50, 62, 34)], (40, 38, 18, 20)),
    stroke=([(30, 40, 26), (36, 44, 26), (42, 48, 28), (46, 50, 30)], (52, 26, 14, 20)),
    orchid=([(62, 58, 30), (58, 62, 30), (18, 26, 14), (-4, 16, 10)], (56, 20, 18, 26)),
    visor=([(10, 12, 8), (8, 10, 8), (8, 12, 8), (10, 14, 10)], (26, 18, 14, 16)),
    fist=([(84, 98, 60), (86, 98, 60), (86, 98, 60), (86, 96, 58)], (66, 18, 34, 46)),
)


def rx(a):
    """绕 X 屈曲：+Z 朝 -Y 弯。"""
    a = math.radians(a)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def ry(a):
    a = math.radians(a)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def chains(pose):
    fs, th = POSE[pose]
    out = []
    for (b, L, r, sp), fl in zip(F, fs):
        R = ry(sp * (1 - 0.75 * min(1, max(fl[0], 0) / 80)))
        p = np.array(b, float)
        pts = [p]
        for l, a in zip(L, fl):
            R = R @ rx(a)
            p = p + R @ [0, 0, l]
            pts.append(p)
        out.append((pts, [r, r * 0.92, r * 0.86, r * 0.74]))
    R = ry(th[1] + 14) @ rx(th[0] * 0.75)
    p = np.array([20, -5, 24.0])
    pts = [p]
    for l, a in zip((44, 33, 27), (0, th[2], th[3])):
        R = R @ rx(a * 0.6) @ ry(-a * 0.55)
        p = p + R @ [0, 0, l]
        pts.append(p)
    out.append((pts, [13.5, 10.2, 9.4, 7.8]))
    return out


def f_hand(pose):
    ch = chains(pose)

    def f(P):
        d = cone(P, (0, 2, -70), (0, 1, 6), 24, 21)
        d = smin(d, ell(P, (0, 1, 2), (27, 18, 24)), 10)
        for (b, _, r, _) in F:
            d = smin(d, cone(P, (b[0] * 0.55, 0, 14), b, 11, r + 2.4), 9)
        d = smin(d, ell(P, (17, -8, 38), (13, 12, 27)), 9)
        d = smin(d, ell(P, (-17, -6, 36), (11, 11, 28)), 9)
        d = ssub(d, ell(P, (2, -21, 58), (15, 9, 22)), 9)
        fin = None
        for i, (pts, rs) in enumerate(ch):
            e = None
            for j in range(3):
                q = cone(P, pts[j], pts[j + 1], rs[j], rs[j + 1])
                q = smin(q, S.sph(P, pts[j], rs[j] * 1.04), 2.0)
                e = q if e is None else smin(e, q, 2.2)
            # 指甲：背侧一道浅槽衬出甲片
            fin = e if fin is None else smin(fin, e, 1.4)
        return smin(d, fin, 5.0)
    return f


def build(pose):
    v, q = S.mesh(f_hand(pose), (-62, -100, -66), (92, 42, 200), 1.15, smooth=2)
    np.savez_compressed(os.path.join(OUT, f"hand_{pose}.npz"), v=(v / 1000).astype(np.float32), q=q.astype(np.int32))
    print(pose, len(v))


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(6) as p:
        p.map(build, sys.argv[1:] or list(POSE), chunksize=1)
