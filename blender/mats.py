"""共享材质库。名称前缀供网页端识别并升级（Hair_ 各向异性、Cloth_ 绒光、Face_ 油彩清漆……）。"""
import os
from blib import pbr, TEX

_cache = {}
T = lambda n: os.path.join(TEX, n)

HAIR = dict(black=(0.020, 0.018, 0.020), red=(0.62, 0.035, 0.02), white=(0.93, 0.90, 0.84), yellow=(0.90, 0.60, 0.10),
            redtassel=(0.62, 0.02, 0.03), pink=(0.88, 0.32, 0.42), gold=(0.75, 0.44, 0.08), blue=(0.05, 0.16, 0.5))
POM = dict(red=(0.62, 0.012, 0.018), yellow=(0.93, 0.56, 0.05), white=(0.93, 0.90, 0.85), black=(0.02, 0.018, 0.02),
           pink=(0.9, 0.3, 0.42), green=(0.04, 0.35, 0.16), blue=(0.04, 0.16, 0.55))
PLAIN = {
    "gold": dict(color=(1.0, 0.68, 0.24, 1), rough=0.24, metal=1.0),
    "silver": dict(color=(0.9, 0.9, 0.93, 1), rough=0.22, metal=1.0),
    "mirror": dict(color=(0.95, 0.97, 1.0, 1), rough=0.04, metal=1.0),
    "pearl": dict(color=(0.93, 0.89, 0.83, 1), rough=0.16, coat=1.0),
    "jade": dict(color=(0.36, 0.68, 0.46, 1), rough=0.12, coat=1.0),
    "ruby": dict(color=(0.55, 0.008, 0.03, 1), rough=0.06, coat=1.0),
    "cui": dict(color=(0.010, 0.20, 0.62, 1), rough=0.30, metal=0.35, coat=0.6),
    "cui_light": dict(color=(0.03, 0.46, 0.66, 1), rough=0.30, metal=0.35, coat=0.6),
    "lacquer_hair": dict(color=(0.008, 0.007, 0.009, 1), rough=0.22, coat=0.7),
    "lacquer_red": dict(color=(0.42, 0.012, 0.012, 1), rough=0.22, coat=1.0),
    "lacquer_black": dict(color=(0.010, 0.009, 0.010, 1), rough=0.20, coat=1.0),
    "steel": dict(color=(0.72, 0.75, 0.80, 1), rough=0.20, metal=1.0),
    "wood": dict(color=(0.13, 0.035, 0.018, 1), rough=0.35, coat=0.5),
    "wire": dict(color=(0.05, 0.05, 0.05, 1), rough=0.4, metal=0.6),
    "quill": dict(color=(0.86, 0.72, 0.42, 1), rough=0.4),
    "satin_white": dict(color=(0.90, 0.87, 0.82, 1), rough=0.45, sheen=0.4, double=True),
    "silk_white": dict(color=(0.93, 0.92, 0.90, 1), rough=0.38, sheen=0.5, double=True),
    "satin_black": dict(color=(0.014, 0.013, 0.016, 1), rough=0.42, sheen=0.2, double=True),
    "satin_red": dict(color=(0.50, 0.012, 0.018, 1), rough=0.38, sheen=0.3, double=True),
    "wangzi": dict(color=(0.012, 0.011, 0.013, 1), rough=0.55, sheen=0.3),
    "sole": dict(color=(0.90, 0.88, 0.83, 1), rough=0.6),
    "skin": dict(color=(0.80, 0.52, 0.40, 1), rough=0.48, sss=0.1),
    "skin_fair": dict(color=(0.93, 0.74, 0.66, 1), rough=0.45, sss=0.1),
    "skin_monkey": dict(color=(0.72, 0.42, 0.20, 1), rough=0.5),
}


def get(k):
    if k not in _cache:
        _cache[k] = make(k)
    return _cache[k]


def cloth(name, nstr=1.0, sheen=0.25, double=True):
    if name not in _cache:
        _cache[name] = pbr(f"Cloth_{name}", base_tex=T(f"{name}_base.png"), rough_tex=T(f"{name}_orm.png"), normal_tex=T(f"{name}_nrm.png"),
                           normal_strength=nstr, sheen=sheen, double=double)
    return _cache[name]


def make(k):
    if k in PLAIN:
        return pbr(k.capitalize(), **PLAIN[k])
    p, _, c = k.partition("_")
    if p == "face":
        return pbr(f"Face_{c}", base_tex=T(f"face_{c}_base.png"), rough_tex=T(f"face_{c}_orm.png"), normal_tex=T(f"face_{c}_nrm.png"), normal_strength=0.8, sss=0.05, extend=True)
    if p == "hair":
        return pbr(f"Hair_{c}", color=(*HAIR[c], 1), rough=0.42, base_tex=T("hair.png"), alpha_tex="same", double=True, sheen=0.2)
    if p == "pom":
        return pbr(f"Pom_{c}", color=(*POM[c], 1), rough=0.9, sheen=0.6, double=True)
    if p == "brocade":
        return pbr(f"Cloth_{k}", base_tex=T(f"{k}_base.png"), rough_tex=T(f"{k}_orm.png"), normal_tex=T(f"{k}_nrm.png"), sheen=0.2, double=True)
    if p == "gauze":
        return pbr("Gauze_black", base_tex=T("gauze_base.png"), rough_tex=T("gauze_orm.png"), normal_tex=T("gauze_nrm.png"), double=True)
    if p == "eye":
        return pbr(f"Eye_{c}", base_tex=T(f"eye_{c}.png"), rough=0.06, coat=1.0)
    if k == "feather":
        return pbr("Feather", rough=0.55, base_tex=T("feather.png"), alpha_tex="same", double=True, sheen=0.3)
    raise KeyError(k)
