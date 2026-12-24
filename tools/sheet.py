"""拼图检查：sheet.py out.png 列数 高 图..."""
import sys, cv2, numpy as np
o, c, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
im = [cv2.imdecode(np.fromfile(f, np.uint8), 1) for f in sys.argv[4:]]
im = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h), interpolation=cv2.INTER_AREA) for i in im]
w = max(i.shape[1] for i in im); im = [cv2.copyMakeBorder(i, 0, 0, 0, w - i.shape[1], cv2.BORDER_CONSTANT) for i in im]
while len(im) % c: im.append(im[0] * 0)
cv2.imencode(".png", np.vstack([np.hstack(im[r:r + c]) for r in range(0, len(im), c)]))[1].tofile(o)
