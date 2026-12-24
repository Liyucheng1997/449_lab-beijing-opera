"""平面剪裁：前后两片 T 形衣片的尺寸（毫米）。贴图与布料模拟共用。肩线 y=0，衣长向 -y。"""
import math

# span 半通袖长；cuff 袖口高；arm 袖根高；bw 腋下半身宽；hw 下摆半宽；neck/neck_d 领口半径与前领深
MANG = dict(span=750.0, cuff=400.0, arm=330.0, bw=292.0, hw=470.0, len=1370.0, neck=80.0, neck_d=88.0, neck_b=30.0)
NVMANG = dict(span=720.0, cuff=340.0, arm=285.0, bw=250.0, hw=400.0, len=900.0, neck=72.0, neck_d=80.0, neck_b=26.0)
HOUYI = dict(span=690.0, cuff=120.0, arm=205.0, bw=235.0, hw=240.0, len=545.0, neck=76.0, neck_d=84.0, neck_b=26.0)

KAO = dict(span=705.0, cuff=130.0, arm=230.0, bw=250.0, hw=300.0, len=700.0, neck=80.0, neck_d=88.0, neck_b=30.0)


def body_half(P, y):
    """离肩线 -y 处的衣身半宽。"""
    t = min(1.0, max(0.0, (-y - P["arm"]) / (P["len"] - P["arm"])))
    return P["bw"] + (P["hw"] - P["bw"]) * t ** 0.9


def uv(P, x, y):
    return (x + P["span"] + 20) / (2 * P["span"] + 40), (y + P["len"] + 40) / (P["len"] + 80)
