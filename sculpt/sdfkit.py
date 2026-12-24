"""点集式 SDF 雕刻工具（系统 Python：numpy + scipy）。单位毫米。

形体用函数 f(P)->距离 描述（P 为 (N,3)）；mesh() 先粗采样再只在表面附近细采样，
用 Surface Nets 出四边面，最后做保体积平滑。
"""
import numpy as np
from scipy import sparse


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def ssub(a, b, k):
    return smax(a, -b, k)


def ell(P, c, r):
    q = (P - np.asarray(c, np.float32)) / np.asarray(r, np.float32)
    k0 = np.sqrt((q * q).sum(1))
    g = q / np.asarray(r, np.float32)
    k1 = np.sqrt((g * g).sum(1)) + 1e-6
    return k0 * (k0 - 1.0) / k1


def sph(P, c, r):
    d = P - np.asarray(c, np.float32)
    return np.sqrt((d * d).sum(1)) - r


def cone(P, a, b, r1, r2=None):
    r2 = r1 if r2 is None else r2
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    ba = b - a
    pa = P - a
    h = np.clip(pa @ ba / float(ba @ ba + 1e-9), 0, 1)
    d = pa - h[:, None] * ba
    return np.sqrt((d * d).sum(1)) - (r1 + (r2 - r1) * h)


def chain(P, pts, rs, k=1.5):
    """变半径折线（样条加密后近似曲线管）。"""
    d = None
    for i in range(len(pts) - 1):
        e = cone(P, pts[i], pts[i + 1], rs[i], rs[i + 1])
        d = e if d is None else (np.minimum(d, e) if k <= 0 else smin(d, e, k))
    return d


def spline(pts, n=24):
    pts = np.asarray(pts, float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = P[i:i + 4]
        for t in np.linspace(0, 1, max(2, n // (len(pts) - 1)), endpoint=False):
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1])
    return np.array(out)


def curve(P, pts, rs, n=12, k=0.0, margin=14.0):
    """曲线管。离包围盒较远的点直接返回盒距离，省掉绝大多数求值。"""
    s = spline(np.c_[np.asarray(pts, float), np.asarray(rs, float)], n).astype(np.float32)
    r = s[:, 3].max()
    c, e = (s[:, :3].max(0) + s[:, :3].min(0)) / 2, (s[:, :3].max(0) - s[:, :3].min(0)) / 2 + r
    q = np.maximum(np.abs(P - c) - e, 0)
    d = np.sqrt((q * q).sum(1)) + 0.5
    near = d < margin + 0.5
    if near.any():
        d[near] = chain(P[near], s[:, :3], s[:, 3], k)
    return d


def mesh(f, lo, hi, h, block=8, smooth=2, lip=1.15, chunk=120000, sym=False):
    lo = np.asarray(lo, np.float32)
    hi = np.asarray(hi, np.float32)
    nb = np.ceil((hi - lo) / (h * block)).astype(int)
    if sym:  # 左右对称：只算 X>=0 的一半（格点关于 0 对称）
        nb[0] = int(np.ceil(hi[0] / (h * block)))
        lo[0] = h * 0.5
    bi = np.stack(np.meshgrid(*[np.arange(n) for n in nb], indexing="ij"), -1).reshape(-1, 3)
    cen = lo + (bi + 0.5) * h * block
    dc = np.concatenate([f(cen[i:i + chunk].astype(np.float32)) for i in range(0, len(cen), chunk)])
    F = np.repeat(np.repeat(np.repeat(dc.reshape(*nb), block, 0), block, 1), block, 2).astype(np.float32)
    act = bi[np.abs(dc) < h * block * 0.87 * lip + 2 * h]
    off = np.stack(np.meshgrid(*[np.arange(block)] * 3, indexing="ij"), -1).reshape(-1, 3)
    step = max(1, chunk // len(off))
    for i in range(0, len(act), step):
        idx = (act[i:i + step, None, :] * block + off[None]).reshape(-1, 3)
        F[tuple(idx.T)] = f((lo + idx * h).astype(np.float32))
    if sym:
        F = np.concatenate([F[::-1], F], 0)
        lo[0] = -(F.shape[0] / 2 - 0.5) * h
    v, q = nets(F, lo, h)
    if smooth:
        v = taubin(v, q, smooth)
    return v, q


def nets(F, origin, h):
    ins = F < 0
    n = np.array(F.shape)
    any_in = np.zeros(tuple(n - 1), bool)
    all_in = np.ones(tuple(n - 1), bool)
    cs = [(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
    for c in cs:
        s = ins[tuple(slice(o, m - 1 + o) for o, m in zip(c, n))]
        any_in |= s
        all_in &= s
    act = any_in & ~all_in
    idx = np.argwhere(act)
    cid = np.full(act.shape, -1, np.int64)
    cid[act] = np.arange(len(idx))
    acc = np.zeros((len(idx), 3))
    cnt = np.zeros(len(idx))
    val = {c: F[tuple((idx + c).T)].astype(float) for c in cs}
    for a in cs:
        for ax in range(3):
            if a[ax]:
                continue
            b = list(a)
            b[ax] = 1
            fa, fb = val[a], val[tuple(b)]
            cr = (fa < 0) != (fb < 0)
            t = np.where(cr, fa / np.where(cr, fa - fb, 1), 0)
            p = np.tile(np.array(a, float), (len(idx), 1))
            p[:, ax] = t
            acc[cr] += p[cr]
            cnt[cr] += 1
    v = np.asarray(origin) + (idx + acc / np.maximum(cnt, 1)[:, None]) * h
    quads = []
    for ax in range(3):
        o1, o2 = [(1, 2), (2, 0), (0, 1)][ax]
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[ax], s1[ax] = slice(0, -1), slice(1, None)
        e0, e1 = ins[tuple(s0)], ins[tuple(s1)]
        p = np.argwhere(e0 != e1)
        ok = (p[:, o1] >= 1) & (p[:, o2] >= 1) & (p[:, o1] < n[o1] - 1) & (p[:, o2] < n[o2] - 1)
        p = p[ok]
        fl = e0[tuple(p.T)]

        def g(d1, d2):
            q = p.copy()
            q[:, o1] -= d1
            q[:, o2] -= d2
            return cid[tuple(q.T)]
        f = np.stack([g(1, 1), g(0, 1), g(0, 0), g(1, 0)], 1)
        f[~fl] = f[~fl][:, ::-1]
        quads.append(f)
    q = np.concatenate(quads)
    q = q[(q >= 0).all(1)]
    return v, q


def taubin(v, q, it, lam=0.55, mu=-0.57):
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    n = len(v)
    A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    A.data[:] = 1
    D = np.asarray(A.sum(1)).ravel()
    for _ in range(it):
        for w in (lam, mu):
            v = v + w * ((A @ v) / D[:, None] - v)
    return v
