"""渲染缩略图、勾脸步骤图、戏台布景贴图 → WebP（网页用）。"""
import glob
import os
from PIL import Image

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(R, "build", "tex")
S = os.path.join(R, "site", "textures")
os.makedirs(S, exist_ok=True)
for f in glob.glob(os.path.join(R, "site", "thumbs", "*.png")):
    im = Image.open(f)
    im.thumbnail((560, 760), Image.LANCZOS)
    im.save(f[:-4] + ".webp", quality=88, method=6)
    os.remove(f)
for f in glob.glob(os.path.join(T, "face_*_s[123]_base.png")):
    Image.open(f).convert("RGB").save(os.path.join(S, os.path.basename(f).replace("_base.png", ".webp")), quality=88, method=6)
for n, size in (("curtain_base", (4096, 2048)), ("curtain_nrm", (2048, 1024)), ("curtain_orm", (1024, 512)), ("carpet_base", (2048, 2048)), ("carpet_nrm", (1024, 1024)), ("carpet_orm", (512, 512))):
    p = os.path.join(T, n + ".png")
    if os.path.exists(p):
        Image.open(p).convert("RGB").resize(size, Image.LANCZOS).save(os.path.join(S, n + ".webp"), quality=84, method=6)
print("webp ok")
