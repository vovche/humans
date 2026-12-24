"""Shoes, hats and glasses fitted to a character's own feet, skull, eyes and ears."""

import numpy as np, mh, garments as G, trimesh, fast_simplification as fs
from scipy import ndimage as nd
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree, ConvexHull


def clean(v, f, n=None):
    m = trimesh.Trimesh(v, f, process=True)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    if n and len(f) > n:
        v, f = fs.simplify(v.astype("f4"), f.astype("i4"), target_count=n, agg=4)
    return np.asarray(v, float), np.asarray(f, int)


class P:  # part accumulator with slot ids
    def __init__(s):
        s.v = []
        s.f = []
        s.s = []
        s.n = 0

    def add(s, v, f, slot):
        s.v.append(np.asarray(v, float))
        s.f.append(np.asarray(f, int) + s.n)
        s.s.append(np.full(len(f), slot))
        s.n += len(v)
        return s

    def get(s):
        return np.concatenate(s.v), np.concatenate(s.f), np.concatenate(s.s)


def grid(nu, nv, wrap=True):
    f = []
    for i in range(nv - 1):
        for j in range(nu if wrap else nu - 1):
            a, b = i * nu + j, i * nu + (j + 1) % nu
            f += [[a, b, b + nu], [a, b + nu, a + nu]]
    return np.array(f)


def tube(path, r, k=6, closed=False):
    path = np.asarray(path, float)
    n = len(path)
    t = np.gradient(path, axis=0) if not closed else np.roll(path, -1, 0) - np.roll(path, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    u = np.zeros_like(t)
    u0 = np.cross(t[0], [0, 0, 1.0])
    u0 = u0 if np.linalg.norm(u0) > 0.1 else np.cross(t[0], [0, 1.0, 0])
    for i in range(n):
        u0 = u0 - (u0 @ t[i]) * t[i]
        u0 /= np.linalg.norm(u0)
        u[i] = u0
    w = np.cross(t, u)
    a = np.arange(k) / k * 2 * np.pi
    r = np.broadcast_to(np.asarray(r, float).reshape(-1, 1) if np.ndim(r) else r, (n, 1))
    v = (
        path[:, None] + (u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]) * r[:, None]
    ).reshape(-1, 3)
    f = grid(k, n)
    if closed:
        e = []
        for j in range(k):
            a_, b_ = (n - 1) * k + j, (n - 1) * k + (j + 1) % k
            e += [[a_, b_, (j + 1) % k], [a_, (j + 1) % k, j]]
        f = np.r_[f, e]
    return v, f


# ---------------- shoes
def shoe(v, H, W, style):
    k = np.linalg.norm(H[mh.IX["LeftFoot"]] - H[mh.IX["LeftToeBase"]]) / 0.223  # size vs adult male
    t = G.TI
    p = t.B @ v
    m = G.clip(t, 1.45 - t.F["leg"])
    p = m.B @ v
    L = p[:, 0] > 0
    q = p[L]
    an = H[mh.IX["LeftFoot"]]
    h = 0.003 * max(k, 0.75)
    lo = q.min(0) - 0.03
    lo[2] = -0.012
    sh = np.ceil((q.max(0) + 0.03 - lo) / h).astype(int) + 1
    tr = m.f[L[m.f].all(1)]
    s = trimesh.sample.sample_surface(trimesh.Trimesh(p, tr, process=False), 60000, seed=1)[0]
    g = np.zeros(sh, bool)
    i = ((s - lo) / h).astype(int)
    g[tuple(i.T)] = 1
    g = nd.binary_dilation(g, iterations=1)
    for z in range(sh[2]):
        g[:, :, z] = nd.binary_fill_holes(g[:, :, z])
    for y in range(sh[1]):
        c = g[:, y, :].copy()
        top = int((an[2] * 0.9 - lo[2]) / h)
        c[:, top:] |= False
        g[:, y, :] |= nd.binary_fill_holes(c)
    r = int(0.014 * k / h)
    pad = np.pad(g, r + 2)
    dc = nd.distance_transform_edt(~pad)
    cl = dc <= r
    cl = nd.distance_transform_edt(cl) > r
    g = cl[r + 2 : -r - 2, r + 2 : -r - 2, r + 2 : -r - 2] | g
    d = (nd.distance_transform_edt(~g) - nd.distance_transform_edt(g)) * h
    d = nd.gaussian_filter(d, 2.0)
    X, Y, Z = [lo[a] + np.arange(sh[a]) * h for a in range(3)]
    off = {"sneakers": 0.006, "boots": 0.007, "flats": 0.0035, "shoes": 0.005}[style] * k**0.5
    d = d - off
    # collar
    front = (an[1] - Y) / (0.223 * k)  # 0 ankle, +1 ball of the foot
    top = {
        "sneakers": an[2] + 0.012 * k - 0.030 * k * np.clip(front * 2.2, 0, 1) + 0.02 * k * (front < -0.12),
        "boots": an[2] + 0.15 * k + 0 * front,
        "flats": np.where(front < 0.12, 0.052 * k, np.where(front < 1.02, 0.030 * k, 0.06 * k)),
        "shoes": an[2] - 0.012 * k - 0.012 * k * np.clip(front * 2, 0, 1),
    }[style]
    if style == "flats":
        top = nd.gaussian_filter1d(top, 3)
    if style in ("sneakers", "shoes"):
        top = np.where(front > 0.45, 0.2, top)
    d = np.maximum(d, (Z[None, None, :] - top[None, :, None]))
    d = np.maximum(d, (0.002 - Z)[None, None, :])
    vv, ff, _, _ = marching_cubes(np.pad(d, 1, constant_values=0.05), 0.0)
    vv = (vv - 1) * h + lo
    vv, ff = clean(vv, ff, {"boots": 2200}.get(style, 1700))
    O = P()
    cz = vv[ff].mean(1)
    fy = (an[1] - cz[:, 1]) / (0.223 * k)
    slot = np.where((style == "sneakers") & (((fy > 1.12) & (cz[:, 2] < 0.045 * k)) | (fy < -0.30)), 2, 0)
    for s_ in np.unique(slot):
        O.add(vv, ff[slot == s_], int(s_))
    # sole
    foot = (d < 0.0) & (Z[None, None, :] < 0.02 * k + 0.004)
    fp = foot.any(2)
    e = nd.gaussian_filter((nd.distance_transform_edt(~fp) - nd.distance_transform_edt(fp)) * h, 2.5) - 0.0045 * k**0.5
    lift = {"sneakers": 0.022, "boots": 0.026, "flats": 0.007, "shoes": 0.014}[style] * k**0.5
    from skimage.measure import find_contours

    ct = max(find_contours(-np.pad(e, 1, constant_values=0.05), 0.0), key=len)[:-1] - 1
    n = 56
    s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ct, axis=0), axis=1))]
    u = np.linspace(0, s0[-1], n, endpoint=False)
    ring = np.c_[np.interp(u, s0, ct[:, 0]), np.interp(u, s0, ct[:, 1])] * h + lo[:2]
    c = ring.mean(0)
    fr = (an[1] - ring[:, 1]) / (0.223 * k)
    spring = 0.010 * k * np.clip(fr - 1.0, 0, 1) ** 1.5 * 2
    rows = [(0.965, -lift), (1.0, -lift * 0.8), (1.005, 0.004 * k), (0.985, 0.011 * k)]
    if style == "shoes":
        rows = [(0.965, -lift), (1.0, -lift * 0.9), (1.005, 0.000), (0.985, 0.007 * k)]
    vs = np.concatenate([np.c_[c + (ring - c) * a, np.full(n, z) + spring * (z < 0.002)] for a, z in rows])
    vs = np.r_[vs, [[*c, -lift]]]
    fs_ = grid(n, 4)
    fs_ = np.r_[fs_, [[len(vs) - 1, (j + 1) % n, j] for j in range(n)]]
    O.add(vs, fs_, 1)
    if style == "sneakers":  # laces follow the instep
        T = cKDTree(vv)
        for a in np.linspace(0.22, 0.70, 4) if style == "sneakers" else np.r_[np.linspace(0.25, 0.75, 4)]:
            y = an[1] - a * 0.223 * k
            b = vv[np.abs(vv[:, 1] - y) < 0.006 * k]
            x0 = an[0] + (H[mh.IX["LeftToeBase"]][0] - an[0]) * a
            xs = np.linspace(-0.017, 0.017, 7) * k
            pt = []
            for x in xs:
                w = b[np.abs(b[:, 0] - x0 - x) < 0.007 * k]
                pt.append([x0 + x, y, (w[:, 2].max() if len(w) else np.nan)])
            pt = np.array(pt)
            if np.isnan(pt).any():
                continue
            pt[:, 2] = np.polyval(np.polyfit(xs / k, pt[:, 2], 2), xs / k) + 0.0016 * k
            O.add(*tube(pt, 0.0032 * k, 5), 3)
    v1, f1, s1 = O.get()
    v2 = v1 * [-1, 1, 1]
    return np.r_[v1, v2], np.r_[f1, f1[:, ::-1] + len(v1)], np.r_[s1, s1], lift


# ---------------- skull frame
def skull(v):
    W = mh.weights()
    q = np.unique(mh.FQ[mh.BODY])
    hd = q[W[q, mh.IX["Head"]] > 0.8]
    p = v[hd]
    top = p[:, 2].max()
    eye = np.array([v[mh.GV[f"helper-{s}-eye"]].mean(0) for s in "lr"])
    ez = eye[:, 2].mean()
    ear = p[np.abs(p[:, 0]).argmax()]
    er = p[(np.abs(p[:, 0]) > np.abs(p[:, 0]).max() * 0.93) & (p[:, 0] > 0)]
    return dict(p=p, top=top, eye=eye, ez=ez, h=top - ez, ear=er, k=(top - ez) / 0.125)


def ring_r(p, z, c, n, dz=0.012):
    b = p[np.abs(p[:, 2] - z) < dz]
    b = b[np.abs(b[:, 0]) < np.percentile(np.abs(b[:, 0]), 97)]
    hull = b[ConvexHull(b[:, :2]).vertices, :2] - c[:2]
    th = np.arange(n) / n * 2 * np.pi
    d = np.c_[np.sin(th), -np.cos(th)]
    r = np.zeros(n)
    for a, b_ in zip(hull, np.roll(hull, -1, 0)):
        e = b_ - a
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        t = (a[0] * e[1] - a[1] * e[0]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        s = (a[0] * d[:, 1] - a[1] * d[:, 0]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        ok = (s >= -1e-6) & (s <= 1 + 1e-6) & (t > 0)
        r = np.where(ok, np.maximum(r, t), r)
    return nd.gaussian_filter1d(r, 1.2, mode="wrap"), d


def hat(v, style):
    S = skull(v)
    k = S["k"]
    n = 40
    p = S["p"]
    z0 = S["ez"] + S["h"] * {"cap": 0.42, "beanie": 0.36, "fedora": 0.44, "bucket": 0.42, "sunhat": 0.46}[style]
    tilt = 0.10 if style != "beanie" else 0.16
    c = np.array([0, (p[p[:, 2] > z0][:, 1].max() + p[p[:, 2] > z0][:, 1].min()) / 2, z0])
    r, d = ring_r(p, z0 + 0.008, c, n)
    r = np.maximum(r, 0.2 * k * 0) + 0.010 * k
    O = P()
    back = -d[:, 1]  # 1 at front

    def rim(rr, dz):
        return np.c_[c[:2] + d * rr[:, None], z0 + dz + tilt * back * rr * 1.0]

    top = S["top"] - z0 + {"cap": 0.016, "beanie": 0.022, "fedora": 0.034, "bucket": 0.022, "sunhat": 0.022}[style] * k
    rows = []
    ex = {"cap": 2.3, "beanie": 2.1, "fedora": 5.0, "bucket": 4.0, "sunhat": 2.5}[style]
    A = np.sin(np.linspace(0, 1, 9) * np.pi / 2)
    for a in A[:-1]:
        s = (1 - a**ex) ** (1 / ex)
        q = rim(r * s * (1 + 0.0 * a), 0)
        q[:, 2] = (
            q[:, 2] * (1 - a) + (z0 + top * a) * a + (z0 + top * a) * (1 - a) - z0 * (1 - a) - tilt * 0
            if False
            else z0 + top * a + tilt * back * r * (1 - a)
        )
        rows.append(q)
    V = np.concatenate(rows)
    apex = np.array([[c[0], c[1], z0 + top]])
    if style == "fedora":
        w = (V[:, 2] - z0) / top
        V[:, 2] -= 0.028 * k * np.exp(-((V[:, 0] / (0.020 * k)) ** 2)) * np.clip((w - 0.6) / 0.4, 0, 1)
        V[:, 0] *= 1 - 0.16 * np.clip(w - 0.35, 0, 1) * np.clip(-(V[:, 1] - c[1]) / (0.09 * k), 0, 1)
        apex[0, 2] -= 0.028 * k
    F = grid(n, 8)
    F = np.r_[F, [[7 * n + j, 7 * n + (j + 1) % n, 8 * n] for j in range(n)]]
    O.add(np.r_[V, apex], F, 0)
    if style == "cap":
        a = np.linspace(-1.15, 1.15, 17)
        rr = np.interp(a, np.linspace(-np.pi, np.pi, n, endpoint=False), np.roll(r, n // 2))
        vv = []
        for j, (l, dz) in enumerate([(0, 0), (0.4, 0.001), (0.75, -0.004), (1, -0.011)]):
            L = 0.070 * k * l * np.clip(np.cos(a * 1.22), 0, 1) ** 0.42
            q = np.c_[
                np.sin(a) * (rr + 0.35 * L),
                c[1] - np.cos(a) * rr - L,
                z0 + tilt * np.cos(a) * rr + 0.004 * k + dz * k - 0.020 * k * np.sin(a) ** 2 * l,
            ]
            vv.append(q)
        vv = np.concatenate(vv)
        f = grid(17, 4, False)
        O.add(vv, f, 1)
        O.add(vv - [0, 0, 0.0028 * k], f[:, ::-1], 1)
        b = np.r_[vv[-17:], vv[-17:] - [0, 0, 0.0028 * k]]
        O.add(b, grid(17, 2, False), 1)
        u = np.linspace(0, np.pi, 5)
        O.add(
            np.r_[
                [apex[0] + [0, 0, 0.004 * k]],
                [apex[0] + [0.007 * k * np.cos(t), 0.007 * k * np.sin(t), 0] for t in np.arange(8) * np.pi / 4],
            ],
            [[0, 1 + j, 1 + (j + 1) % 8] for j in range(8)],
            1,
        )
    elif style == "beanie":
        R = [(1.015, -0.004), (1.075, 0.004), (1.085, 0.022), (1.05, 0.036), (1.0, 0.034)]
        O.add(np.concatenate([rim(r * a + 0.001, b * k) for a, b in R]), grid(n, 5), 1)
        t = np.linspace(0, np.pi, 7)
        a = np.arange(12) / 12 * 2 * np.pi
        pr = 0.021 * k
        O.add(
            np.concatenate(
                [
                    apex[0]
                    + [0, 0, 0.012 * k]
                    + np.c_[np.sin(q) * np.cos(a), np.sin(q) * np.sin(a), np.cos(q) * np.ones(12)]
                    * pr
                    * (1 + 0.10 * rng.standard_normal((12, 1)))
                    for q in t
                ]
            ),
            grid(12, 7)[:, ::-1],
            2,
        )
    else:
        w = {"fedora": 0.062, "bucket": 0.052, "sunhat": 0.115}[style] * k
        dr = {
            "fedora": [0, 0.002, -0.001, 0.004],
            "bucket": [0, -0.014, -0.029, -0.040],
            "sunhat": [0, 0.004, -0.004, -0.024],
        }[style]
        Q = []
        for l, dz in zip((0, 0.35, 0.7, 1.0), dr):
            side = (
                0.016 * k * l**2 * np.abs(d[:, 0]) ** 2
                if style == "fedora"
                else 0.010 * k * l * np.sin(np.arange(n) / n * 2 * np.pi * 3)
                if style == "sunhat"
                else 0
            )
            Q.append(
                np.c_[
                    c[:2] + d * (r + w * l * (0.6 if style == "bucket" else 1))[:, None],
                    z0 + tilt * back * r * (1 - 0.6 * l) + dz * k + side,
                ]
            )
        Q = np.concatenate(Q)
        f = grid(n, 4)[:, ::-1]
        O.add(Q, f, 0)
        O.add(Q - [0, 0, 0.0025 * k], f[:, ::-1], 0)
        b = np.r_[Q[-n:], Q[-n:] - [0, 0, 0.0025 * k]]
        O.add(b, grid(n, 2), 0)
        O.add(
            np.concatenate(
                [
                    rim(r * (1.012) + 0.001, 0.002 * k),
                    rim(r * 1.018 + 0.001, 0.012 * k),
                    rim(r * 1.004 + 0.001, 0.022 * k),
                ]
            ),
            grid(n, 3),
            1,
        )
    return (*O.get(), dict(z=float(z0), tilt=tilt, c=c.tolist(), r=(r - 0.004 * k), d=d, top=float(top)))


rng = np.random.default_rng(5)


def glasses(v, style):
    S = skull(v)
    k = np.linalg.norm(S["eye"][0] - S["eye"][1]) / 0.062
    O = P()
    e = S["eye"][S["eye"][:, 0].argmax()]
    p = S["p"]
    fr = p[(np.abs(p[:, 0] - e[0]) < 0.020 * k) & (np.abs(p[:, 2] - e[2]) < 0.016 * k)][:, 1].min()
    a, b, ex, dx, dz, tk = {
        "round": (0.0225, 0.0225, 2.0, 0, -0.002, 0.0013),
        "square": (0.0265, 0.0195, 4.0, 0.001, -0.002, 0.0021),
        "aviator": (0.0285, 0.0245, 2.3, 0.002, -0.006, 0.0010),
        "cateye": (0.0265, 0.0195, 2.7, 0.001, -0.001, 0.0022),
        "sport": (0.031, 0.019, 3.0, 0.002, -0.002, 0.0018),
    }[style]
    a *= k
    b *= k
    n = 36
    t = np.arange(n) / n * 2 * np.pi
    cx = e[0] + dx * k
    cx = max(cx, a + 0.0085 * k)
    co, si = np.cos(t), np.sin(t)
    X = np.sign(co) * np.abs(co) ** (2 / ex) * a
    Z = np.sign(si) * np.abs(si) ** (2 / ex) * b
    if style == "aviator":
        X = X * (1 - 0.16 * np.clip(-Z / b, 0, 1))
        Z = Z - 0.004 * k * np.clip(-Z / b, 0, 1) * (co < 0) * 0
    if style == "cateye":
        Z = Z + 0.0075 * k * np.clip(X / a, 0, 1) ** 2 * np.clip(Z / b + 0.4, 0, 1)
        X = X + 0.003 * k * np.clip(X / a, 0, 1) * np.clip(Z / b, 0, 1)
    y0 = fr - 0.0055 * k
    wrap = lambda x: y0 + (0.9 if style != "sport" else 1.9) * (np.clip(np.abs(x) - 0.02 * k, 0, 1)) ** 2 * 3.2 / k
    pt = np.c_[cx + X, wrap(cx + X), e[2] + dz * k + Z]
    br = p[(np.abs(p[:, 0]) < 0.012 * k) & (np.abs(p[:, 2] - (e[2] + dz * k + b * 0.45)) < 0.004 * k)][:, 1].min()
    ea = S["ear"]
    ear = np.array([np.abs(ea[:, 0]).max() - 0.010 * k, ea[:, 1].min() + 0.012 * k, e[2] + 0.004 * k])
    side = p[(p[:, 0] > 0) & (np.abs(p[:, 2] - e[2] - 0.006 * k) < 0.006 * k)]
    for s in (1, -1):
        m = np.array([s, 1, 1])
        fl = lambda f: f if s > 0 else f[:, ::-1]
        v_, f_ = tube(pt, tk * k, 6, True)
        O.add(v_ * m, fl(f_), 0)
        lens = np.r_[pt, [[cx, wrap(np.array(cx)) - 0.0012 * k, e[2] + dz * k]]]
        O.add(lens * m, fl(np.array([[n, j, (j + 1) % n] for j in range(n)])), 1)
        st = pt[np.argmax(pt[:, 0] + pt[:, 2] * 0.35)]
        mx = lambda y: (
            side[np.abs(side[:, 1] - y) < 0.012 * k][:, 0].max()
            if (np.abs(side[:, 1] - y) < 0.012 * k).any()
            else st[0]
        )
        ys = np.linspace(st[1] + 0.006 * k, ear[1], 6)
        tp = (
            [st, [st[0] + 0.004 * k, st[1] + 0.002 * k, st[2]]]
            + [
                [
                    max(min(mx(y), ear[0] + 0.004 * k) + 0.0035 * k, st[0] + 0.001) if i < 5 else ear[0] + 0.002 * k,
                    y,
                    st[2] + (ear[2] + 0.006 * k - st[2]) * (i / 5),
                ]
                for i, y in enumerate(ys)
            ]
            + [
                [ear[0], ear[1] + 0.014 * k, ear[2] - 0.008 * k],
                [ear[0] - 0.004 * k, ear[1] + 0.020 * k, ear[2] - 0.026 * k],
            ]
        )
        v_, f_ = tube(np.array(tp), np.r_[np.full(len(tp) - 2, tk * k * 0.95), tk * k * 1.2, tk * k * 1.0], 5)
        O.add(v_ * m, fl(f_), 2)
    i = np.argmin(pt[:, 0] + np.abs(pt[:, 2] - (e[2] + dz * k + b * 0.4)) * 0.6)
    q = pt[i]
    O.add(
        *tube(
            np.array(
                [
                    q,
                    [q[0] * 0.45, min(q[1], br - 0.0025 * k), q[2] + 0.004 * k],
                    [0, min(q[1], br - 0.0030 * k), q[2] + 0.0052 * k],
                    [-q[0] * 0.45, min(q[1], br - 0.0025 * k), q[2] + 0.004 * k],
                    q * [-1, 1, 1],
                ]
            ),
            tk * k,
            6,
        ),
        0,
    )
    if style == "aviator":
        q = pt[np.argmax(pt[:, 2] - pt[:, 0] * 0.35)]
        O.add(*tube(np.array([q, [0, q[1] - 0.001 * k, q[2] + 0.0015 * k], q * [-1, 1, 1]]), tk * k, 5), 0)
    return O.get()
