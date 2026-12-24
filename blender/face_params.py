"""角色头型参数与贴图投影（雕刻 / 贴图 / Blender 三处共用，纯 Python）。

坐标系：Blender 世界坐标（米）。脸朝 -Y，Z 向上。
脸谱贴图为柱面展开：横轴 s = R_UV·φ（φ 为绕竖轴的方位角，正前方为 0，+X 方向为正），纵轴 z，单位毫米。
这样画到两颊、鬓角的笔触不会像正面投影那样被拉花。
"""
import math

R_UV = 80.0          # 展开半径 mm
TEX_S = 300.0        # 贴图宽 / 高对应的毫米数
TEX_Z0 = -175.0      # 贴图底边对应的 z
NECK_CUT = -0.215


def face_uv(x, y, z):
    """世界坐标（米）→ UV。"""
    s = R_UV * math.atan2(x, -y)
    return s / TEX_S + 0.5, (z * 1000 - TEX_Z0) / TEX_S


BASE = dict(
    wide=0.0, jaw=0.0, cheekbone=0.0, cheek=0.0, brow=0.0, chin=0.0, muzzle=0.0, forehead=0.0,
    neck=52.0, adam=True, naso=1.0,
    eye=(32.0, -70.5, 0.0), eye_r=12.4, eye_w=14.6, eye_up=6.6, eye_lo=4.6, eye_tilt=1.0,
    nose=dict(b=0.0, l=0.0, w=1.0), mouth_w=25.0, mouth_z=-70.5, lip=1.0, smile=0.0, soft=0.0, zs=1.0,
)


def _c(**k):
    d = dict(BASE)
    d.update(k)
    return d


CHAR = {
    # 红生：清癯挺拔，丹凤眼细长上挑
    "guanyu": _c(jaw=-1.5, cheekbone=1.5, brow=1.0, eye_w=15.6, eye_up=5.0, eye_lo=3.4, eye_tilt=2.4, nose=dict(b=1.5, l=1.0, w=1.0)),
    # 净：宽额阔腮，环眼
    "baozheng": _c(wide=3.5, jaw=5.0, cheek=2.0, brow=2.0, neck=57.0, eye_up=7.2, eye_lo=5.0, nose=dict(b=0.5, l=1.0, w=1.14), lip=1.1),
    "caocao": _c(wide=1.5, jaw=1.5, cheekbone=2.0, cheek=-1.0, brow=1.5, neck=54.0, eye_up=5.6, eye_lo=3.8, eye_tilt=2.0, naso=1.5, nose=dict(b=1.5, l=2.0, w=1.05), lip=0.9),
    "zhangfei": _c(wide=4.5, jaw=6.0, cheek=3.0, cheekbone=1.5, brow=2.5, neck=58.0, eye_up=8.0, eye_lo=5.6, nose=dict(b=0.0, l=1.0, w=1.2), lip=1.15, smile=3.0),
    "douerdun": _c(wide=4.0, jaw=5.5, cheek=1.5, cheekbone=2.0, brow=2.5, neck=57.0, eye_up=7.8, eye_lo=5.4, nose=dict(b=0.5, l=1.0, w=1.16), lip=1.1),
    "xiangyu": _c(wide=3.5, jaw=4.5, cheek=1.0, cheekbone=2.0, brow=2.5, neck=57.0, eye_up=7.2, eye_lo=5.2, eye_tilt=-0.6, nose=dict(b=1.0, l=1.0, w=1.12), lip=1.05),
    # 猴：嘴部前凸，额窄
    "sunwukong": _c(wide=-1.0, jaw=-2.0, cheek=-2.0, cheekbone=2.5, brow=3.0, muzzle=4.0, neck=48.0, eye_up=8.0, eye_lo=5.6, nose=dict(b=-2.5, l=-3.0, w=0.98), lip=0.85, smile=1.5),
    # 旦：鹅蛋脸，柔和
    "yangguifei": _c(soft=1.0, zs=0.91, wide=-4.0, jaw=-4.0, cheek=1.0, cheekbone=-1.5, brow=-3.0, chin=-2.5, muzzle=-0.5, forehead=2.0, neck=37.0, adam=False, naso=0.0,
                     eye=(31.0, -71.0, 0.0), eye_r=13.0, eye_w=17.0, eye_up=8.2, eye_lo=4.6, eye_tilt=2.6, nose=dict(b=-1.5, l=-5.5, w=0.66), mouth_w=18.5, mouth_z=-68.5, lip=1.05, smile=1.4),
}
