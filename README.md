# 粉墨 · 京剧脸谱与戏服 3D

一座可以转着看的戏台：八张脸谱、五套戏服，盔头、髯口、刺绣、身段都由脚本在 Blender 里做出来，网页用 Three.js 实时展示。

在线版：https://liyucheng1997.github.io/449_lab-beijing-opera/

## 看什么

- **脸谱**：关羽红整脸、包拯黑整脸、曹操水白脸、张飞十字门蝴蝶脸、窦尔敦蓝花三块瓦、孙悟空猴脸、项羽寿字眉哭脸、杨贵妃旦角俊扮。可以按“揉底 → 开眉眼 → 勾口鼻 → 点睛”四步回看一张脸怎么勾成。
- **戏服**：关羽绿蟒（捋髯端带，旁立青龙偃月刀）、曹操红蟒（抖袖）、项羽黑靠（靠旗、霸王枪）、杨贵妃黄女蟒（云肩、马面裙、折扇）、孙悟空猴衣（金鸡独立、手搭凉棚）。点“讲解”可以逐处看名称和来历。
- **戏台**：绣幕、宫灯、转台；戏台 / 明场 / 月下三种灯光；锣鼓点由 WebAudio 合成，默认关闭。
- 可以摘盔头、摘髯口、撤靠旗、放下兵器，也可以给戏服换一张脸。

操作：拖动转台，滚轮或双指缩放，右键（或 Shift）上下平移，左右方向键换人。

链接可直达：`#mask/baozheng`、`#costume/xiangyu`、`#costume/guanyu/zhangfei`（给绿蟒换上张飞的脸）。

## 运行

```bash
python -m http.server 8449 --directory site
```

打开 http://localhost:8449 。

## 重建模型

需要 Blender 5.0 与 Python（numpy、scipy、opencv-python、Pillow）。

```bash
python build_all.py --blender D:/Blender/blender.exe
```

`--only textures|sim|heads|costumes|thumbs` 只跑某一步。

## 做法

| 路径 | 作用 |
| --- | --- |
| `sculpt/heads.py`、`hands.py` | 雕刻：按解剖截面插值的面部模壳加眼睑、鼻、唇、耳，八个角色各有骨相；手由指节角度摆出捋髯、兰花指、握兵器等手型 |
| `blender/face_params.py` | 头型参数与贴图投影，雕刻、贴图、装配共用 |
| `textures/atelier.py` | 矢量画室：每一笔同时写颜色、厚度、粗糙度、金属度 |
| `textures/faces.py` | 八张脸谱（柱面展开），分四步 |
| `textures/motif.py`、`embroider.py` | 刺绣：龙、凤、牡丹、如意云、海水江崖、鱼鳞甲、虎头，绣线有走向，盘金会反光 |
| `blender/pattern.py`、`garment.py` | 平面剪裁的前后衣片，缝合后套在人台上做布料模拟，人台从平举摆到身段 |
| `blender/ornament.py`、`headgear.py` | 盔头：绒球、颤簧、珠串、点翠、累丝龙凤、流苏 |
| `blender/hair.py` | 髯口、耳毛、狐尾、翎子 |
| `blender/costumes.py` | 成套装配：玉带、云肩、靠、靴、手、兵器、讲解标注点 |
| `site/js/` | 网页：`stage.js` 灯光镜头后期，`scenery.js` 布景，`looks.js` 材质，`gong.js` 锣鼓，`app.js` 界面 |
| `tools/shoot.py` | 无头浏览器截图检查 |

模型用 Draco 压缩，环境光遮蔽烘在顶点色里。纹样与扮相依据传统程式作了取舍，各流派画法不尽相同，以舞台实物为准。
