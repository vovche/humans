"""Gloves, masks, neckwear, capes, bags and novelty headwear. Every function returns a list of Part, sized to one character.

All designs are original and generic: no logos, no character costumes. Lengths are metres for a 1.75 m adult times `k`.
"""

import numpy as np, mh, acc, garments as G
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

BAG = len(mh.ORDER)  # extra joint in the left hand; the runtime keeps it upright, so bags hang down
IX = mh.IX


class Part:
    "v, f, W (joint weights), per-face material slots, uv, morphs {name: delta}, extras"

    def __init__(s, slot, item, v, f, W, sl=None, uv=None, mo=None, prints=None, **x):
        s.slot, s.item, s.v, s.f, s.W, s.sl, s.uv, s.mo, s.prints, s.x = (
            slot,
            item,
            v,
            f,
            W,
            sl,
            uv,
            mo or {},
            prints,
            x,
        )
        if sl is None:
            s.sl = np.zeros(len(f), int)


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def patch(q, f, W, mo, center, w, h, back=False, lift=0.0016):
    "rectangle cut out of a finished surface, with its own 0..1 uv: the place where a print goes"
    n = G.normals(q, f)
    A = G.adj(f, len(q))
    ns = unit(0.5 * n + 0.5 * (A @ n))
    x, z = q[:, 0] - center[0], q[:, 2] - center[1]
    m = G.M(sp.eye(len(q)).tocsr(), f, np.zeros((len(q), 2)), {"s": ns[:, 1] * (1 if back else -1)})
    m = G.clip(m, np.maximum(np.abs(x) - w / 2, np.abs(z) - h / 2))
    keep = m.F["s"][m.f].min(1) > 0.05
    m = G.compact(G.M(m.B, m.f[keep], m.uv, m.F))
    v = m.B @ q
    u = (v[:, 0] - center[0]) / w + 0.5
    uv = np.c_[1 - u if back else u, 0.5 - (v[:, 2] - center[1]) / h]
    if not back:
        uv[:, 0] = u
    nn = unit(m.B @ ns)
    return dict(v=v + nn * lift, f=m.f, uv=uv, n=nn, W=m.B @ W, mo={k_: m.B @ d for k_, d in mo.items()})


def along_arm(v, H):
    "1 at the elbow, 2 at the wrist, more in the hand"
    q = np.abs(v[:, :1]), v[:, 1:]
    q = np.c_[q[0], q[1]]
    a, b = H[IX["LeftForeArm"]], H[IX["LeftHand"]]
    return 1 + ((q - a) @ (b - a)) / ((b - a) @ (b - a))


class Body:
    "surface queries on one character, without arms unless asked"

    def __init__(s, v, H, W, M, cloth=None):
        s.v, s.H, s.W, s.M = v, H, W, M
        s.k = v[np.unique(mh.FQ[mh.BODY])][:, 2].max() / 1.75
        bt = G.tris(mh.FQ[mh.BODY])
        s.bt = bt
        n = G.normals(v, bt)
        A = G.adj(bt, len(v))
        for _ in range(6):
            n = 0.4 * n + 0.6 * (A @ n)
        s.n = unit(n)
        id_ = G.fields(G.M(sp.eye(mh.NV).tocsr(), bt, np.zeros((mh.NV, 2)), {}))
        s.id = id_
        b = np.unique(bt)
        s.b = b[(id_.F["w_arm"][b] < 0.3) & (id_.F["arm"][b] < 0.05) & (W[b, IX["Head"]] < 0.35)]
        s.P, s.N, s.PW, s.PM = v[s.b], s.n[s.b], W[s.b], {q: M[q][s.b] for q in ("weight", "muscle") if q in M}
        if cloth is not None:  # straps, ties and chains lie on a worn T-shirt, not on the skin
            q, cn, cW, cM = cloth
            low = s.P[:, 2] < q[:, 2].min() + 0.01
            s.P, s.N, s.PW = np.r_[q, s.P[low]], np.r_[cn, s.N[low]], np.r_[cW, s.PW[low]]
            s.PM = {a: np.r_[cM[a], d[low]] for a, d in s.PM.items()}
        s.T = cKDTree(s.P)
        sh = b[
            ((id_.F["w_arm"][b] < 0.3) | (id_.F["arm"][b] > 0)) & (id_.F["arm"][b] < 0.35) & (W[b, IX["Head"]] < 0.35)
        ]
        s.shoulders, s.shn = v[sh], s.n[sh]

    def near(s, p, k=12):
        d, i = s.T.query(p, k=k)
        w = 1 / (d + 0.006) ** 2
        return i, w / w.sum(1, keepdims=True)

    def bind(s, p, k=12):
        i, w = s.near(p, k)
        return mh.prune(np.einsum("nk,nkj->nj", w, s.PW[i]))

    def morph(s, p, names=("weight", "muscle")):
        i, w = s.near(p, 16)
        return {n: np.einsum("nk,nkj->nj", w, s.PM[n][i]) for n in names if n in s.PM}

    def lift(s, p, off, only_out=False):
        "move points to `off` above the skin"
        i, w = s.near(p, 8)
        q = np.einsum("nk,nkj->nj", w, s.P[i])
        n = unit(np.einsum("nk,nkj->nj", w, s.N[i]))
        d = off - ((p - q) * n).sum(1)
        return p + n * (np.maximum(d, 0) if only_out else d)[:, None], n


def outward(v, f):
    "flip a closed shape whose faces point inside"
    c = v.mean(0)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return f if (n * (v[f].mean(1) - c)).sum() > 0 else f[:, ::-1]


def ribbon(path, side, width, nrm, thick):
    "flat strap: path (n,3), side directions, thickness along nrm"
    a, b = side * width / 2, nrm * thick / 2
    v = np.concatenate([path - a - b, path + a - b, path + a + b, path - a + b])
    n = len(path)
    f = []
    for c in range(4):
        d = (c + 1) % 4
        i = np.arange(n - 1)
        f += [np.c_[c * n + i, d * n + i, d * n + i + 1], np.c_[c * n + i, d * n + i + 1, c * n + i + 1]]
    return v, np.concatenate(f)


def rounded_box(c, size, ex=(5.0, 5.0), nu=28, nv=13, taper=0.0):
    "superellipsoid; x wide, y deep, z tall"
    a = np.arange(nu) / nu * 2 * np.pi
    b = np.linspace(-np.pi / 2, np.pi / 2, nv)
    p = lambda t, e: np.sign(t) * np.abs(t) ** (2 / e)
    v = np.concatenate(
        [
            np.c_[
                p(np.cos(t), ex[1]) * p(np.cos(a), ex[0]) * size[0] / 2 * (1 - taper * np.sin(t)),
                p(np.cos(t), ex[1]) * p(np.sin(a), ex[0]) * size[1] / 2,
                np.full(nu, p(np.sin(t), ex[1])) * size[2] / 2,
            ]
            for t in b
        ]
    )
    return v + c, outward(v, acc.grid(nu, nv))


def rigid(n, **w):
    W = np.zeros((n, BAG + 1))
    for j, x in w.items():
        W[:, BAG if j == "Bag" else IX[j]] = x
    return W


# ---------------------------------------------------------------- hands
def gloves(B):
    out = []
    F = dict(B.id.F)
    F["arm"] = np.where(F["w_arm"] > 0.5, along_arm(B.v, B.H), 0.0)
    base = G.M(B.id.B, B.id.f, B.id.uv, F)
    tips = [
        i for n, i in IX.items() if any(q in n for q in ("Thumb", "Index", "Middle", "Ring", "Pinky")) and n[-1] in "23"
    ]
    tip = B.W[:, tips].sum(1)
    for name, a0, off in (("gloves", 1.84, 0.0016), ("fingerless", 1.86, 0.0016), ("gauntlets", 1.42, 0.0024)):
        g = np.where(F["arm"] > 0, a0 - F["arm"], 1.0)
        m = G.clip(base, g)
        if name == "fingerless":
            m.F["tip"] = m.B @ tip
            m = G.clip(m, m.F["tip"] - 0.42)
        cuff = {"gloves": 1.93, "fingerless": 1.94, "gauntlets": 1.52}[name]
        hand, rim = G.clip(m, cuff - m.F["arm"]), G.clip(m, m.F["arm"] - cuff)  # a clean line between the colours
        m = G.M(
            sp.vstack([hand.B, rim.B]),
            np.r_[hand.f, rim.f + hand.B.shape[0]],
            None,
            {"arm": np.r_[hand.F["arm"], rim.F["arm"]]},
        )
        sl = np.r_[np.zeros(len(hand.f), int), np.ones(len(rim.f), int)]
        p, n, ar = m.B @ B.v, unit(m.B @ B.n), m.F["arm"]
        o = np.full(len(p), off * B.k**0.5)
        if name == "gauntlets":
            o += (np.clip((1.95 - ar) / 0.5, 0, 1) ** 1.3 * 0.017 + 0.0045 * np.clip((2.02 - ar) / 0.06, 0, 1)) * B.k
        if name != "gauntlets":
            o += (ar < cuff) * 0.0010 * B.k
        q = p + n * o[:, None]
        mo = {k: m.B @ B.M[k] for k in ("weight", "muscle") if k in B.M}
        out.append(
            Part("gloves", name, q, m.f, m.B @ B.W, sl, None, mo, hides=["hands"] if name != "fingerless" else [])
        )
    return out


# ---------------------------------------------------------------- face
def masks(B):
    out = []
    S = acc.skull(B.v)
    k = S["k"]
    e = S["eye"][S["eye"][:, 0].argmax()]
    hd = B.W[:, IX["Head"]] > 0.5
    f = B.bt[hd[B.bt].all(1)]
    base = G.M(sp.eye(mh.NV).tocsr(), f, np.zeros((mh.NV, 2)), {})
    near = np.maximum(np.abs(B.v[:, 0]) - 0.085 * k, np.abs(B.v[:, 2] - e[2] + 0.03 * k) - 0.09 * k)
    coarse = G.subdiv(G.clip(base, near))
    fine = G.subdiv(coarse)
    p = fine.B @ B.v
    n = unit(fine.B @ B.n)
    front = np.where(n[:, 1] < 0.35, -1.0, 1.0)
    x, z = np.abs(p[:, 0]) / k, (p[:, 2] - e[2]) / k
    ex = e[0] / k
    # hero domino with pointed upper corners
    top = 0.021 + 0.020 * np.clip((x - 0.015) / 0.055, 0, 1) ** 1.6 - 0.006 * np.exp(-((x / 0.010) ** 2))
    low = -0.021 + 0.012 * np.exp(-((x / 0.011) ** 2)) + 0.020 * np.clip((x - 0.045) / 0.03, 0, 1)
    g = np.maximum(np.maximum(z - top, low - z), x - 0.070)
    hole = 1 - np.sqrt(((x - ex) / 0.0195) ** 2 + ((z + 0.0005) / 0.0118) ** 2)
    g = np.maximum(np.maximum(g, hole * 0.012), front * 0.05)
    m = G.clip(fine, g)
    q = m.B @ B.v + unit(m.B @ B.n) * 0.0022 * k
    out.append(
        Part(
            "mask",
            "domino",
            q,
            m.f,
            m.B @ B.W,
            None,
            None,
            {j: m.B @ d for j, d in B.M.items() if j not in ("weight", "muscle")},
        )
    )
    # soft face mask: a regular grid wrapped round the face, spanning from nose tip to chin and cheeks
    p, n = coarse.B @ B.v, unit(coarse.B @ B.n)
    chin = p[(np.abs(p[:, 0]) < 0.006 * k) & (n[:, 1] < -0.2)][:, 2].min()
    ax = np.array([0, e[1] + 0.075 * k])
    skin = np.where(n[:, 1] < 0.6)[0]
    dr = p[skin, :2] - ax
    ps = np.c_[np.arctan2(dr[:, 0], -dr[:, 1]) * 0.085 * k, p[skin, 2], np.linalg.norm(dr, axis=1)]
    nu, nw = 33, 15
    u, w = np.tile(np.linspace(-1, 1, nu), nw), np.repeat(np.linspace(0, 1, nw), nu)
    a = np.abs(u)
    zt = e[2] - (0.019 - 0.004 * np.exp(-((u / 0.16) ** 2)) + 0.010 * a**2) * k
    zb = max(chin, e[2] - 0.105 * k) + (0.002 + 0.040 * a**2.2) * k
    gp = np.c_[u * 0.082 * k, zt * (1 - w) + zb * w]
    d2 = ((gp[:, None] - ps[None, :, :2]) ** 2).sum(-1)
    env = (ps[None, :, 2] - d2 * 6.5 / k).max(1)
    top3 = np.argsort(d2, 1)[:, :6]
    own = np.take_along_axis(np.broadcast_to(ps[:, 2], d2.shape), top3, 1).max(1)
    away = np.minimum(np.minimum(w, 1 - w) * 0.07, (1 - a) * 0.085) / 0.014
    mix = np.clip(away, 0, 1)
    f = acc.grid(nu, nw, False)
    A = G.adj(f, len(gp))
    r = (own + 0.0025 * k) * (1 - mix) + (env + 0.0035 * k) * mix
    for _ in range(14):
        r = np.maximum(0.4 * r + 0.6 * (A @ r), own + 0.0022 * k)
    r += 0.0011 * k * np.cos(w * np.pi * 8) * mix  # pleats
    t = gp[:, 0] / (0.085 * k)
    q = np.c_[ax[0] + np.sin(t) * r, ax[1] - np.cos(t) * r, gp[:, 1]]
    if G.normals(q, f)[(nw // 2) * nu + nu // 2, 1] > 0:
        f = f[:, ::-1]
    ww = np.exp(-d2 / (2 * (0.010 * k) ** 2)) + 1e-12
    ww /= ww.sum(1, keepdims=True)
    mo = {}
    for j, d in B.M.items():
        if j not in ("weight", "muscle"):
            mo[j] = ww @ (coarse.B @ d)[skin]
    V, F_, SL, src = [q], [f], [np.zeros(len(f), int)], [np.arange(len(q))]
    c = len(q)
    ea = S["ear"]
    ear = np.array([np.abs(ea[:, 0]).max() - 0.006 * k, ea[:, 1].max() - 0.004 * k])
    for s in (1, -1):
        side = q[(q[:, 0] * s > 0)]
        edge = side[np.abs(side[:, 0]) > np.abs(side[:, 0]).max() * 0.97]
        for zz, ez in ((edge[:, 2].max(), 0.018), (edge[:, 2].min(), -0.022)):
            a = edge[np.abs(edge[:, 2] - zz).argmin()]
            b = np.array([s * ear[0], ear[1], S["ear"][:, 2].mean() + ez * k])
            t = np.linspace(0, 1, 8)[:, None]
            path = a * (1 - t) + b * t
            path[:, 0] += s * 0.009 * k * np.sin(t[:, 0] * np.pi)
            v_, f_ = acc.tube(path, 0.0012 * k, 5)
            V.append(v_)
            F_.append(f_ + c)
            SL.append(np.ones(len(f_), int))
            src.append(cKDTree(q).query(v_)[1])
            c += len(v_)
    src = np.concatenate(src)
    W = np.zeros((c, len(mh.ORDER)))
    W[:, IX["Head"]] = 1
    out.append(
        Part(
            "mask",
            "facemask",
            np.concatenate(V),
            np.concatenate(F_),
            W,
            np.concatenate(SL),
            None,
            {j: d[src] for j, d in mo.items()},
        )
    )
    return out


# ---------------------------------------------------------------- headwear that sits on the hair
def headwear(B):
    out = []
    S = acc.skull(B.v)
    k = S["k"]
    p = S["p"]
    ear = np.abs(S["ear"][:, 0]).max()
    ez = S["ear"][:, 2].mean()
    ey = S["ear"][:, 1].mean()
    head = lambda n: rigid(n, Head=1.0)

    def band(pad, y, r, w=1.0):
        t = np.linspace(0, np.pi, 25)
        half = ear * 0.93 + pad
        top = S["top"] + pad - ez
        path = np.c_[np.cos(t) * half, np.full(25, y), ez + np.sin(t) ** 0.85 * top]
        nr = unit(np.c_[np.cos(t) / half, 0 * t, np.sin(t) / top])
        return ribbon(path, np.tile([0, 1.0, 0], (25, 1)), r * w, nr, r * 0.42), path, nr

    def cat_ear(c, up, s, h):
        "hollow triangular ear with a coloured inside"
        side = unit(np.cross([0, 1.0, 0], up))
        a = np.array([-1.0, -0.62, 0, 0.62, 1.0])
        o = []
        for t in np.linspace(0, 1, 6):
            w = h * 0.50 * (1 - t) ** 0.85 + 0.0008
            o.append(
                c
                + up * h * t
                + side * (a * w)[:, None]
                + np.array([0, 1.0, 0]) * (0.30 * h * (1 - a**2) * (1 - t))[:, None]
            )
        o = np.concatenate(o)
        f = acc.grid(5, 6, False)
        inner = c + (o - c) * 0.80 + up * h * 0.03 + np.array([0, -0.0035 * k, 0])
        back = o + np.array([0, 0.005 * k, 0])
        rim = []
        I = np.arange(30).reshape(6, 5)
        loop = np.r_[I[:, 0], I[-1, 1:], I[::-1, -1][1:], I[0, ::-1][1:-1]]
        n = len(loop)
        for i in range(n):
            j = (i + 1) % n
            rim += [[loop[i], loop[j], 30 + loop[j]], [loop[i], 30 + loop[j], 30 + loop[i]]]
        return (
            np.r_[o, back, inner],
            np.r_[f, f[:, ::-1] + 30, rim, f + 60],
            np.r_[np.zeros(2 * len(f) + n * 2, int), np.ones(len(f), int)],
        )

    y = (p[:, 1].min() + p[:, 1].max()) / 2 - 0.012 * k
    # cat ears on a band
    (v, f), path, nr = band(0.021 * k, y, 0.009 * k)
    O = acc.P().add(v, f, 0)
    for i in (8, 16):
        up = unit(nr[i] + [0, 0, 0.35])
        a, b, c = cat_ear(path[i] - nr[i] * 0.004 * k, up, 0, 0.062 * k)
        for s in (0, 1):
            O.add(a, b[c == s], s)
    v, f, sl = O.get()
    out.append(Part("hat", "catears", v, f, head(len(v)), sl, loose=1))
    # gaming headphones with small ears
    (v, f), path, nr = band(0.026 * k, y + 0.004 * k, 0.017 * k)
    O = acc.P().add(v, f, 0)
    for s in (1, -1):
        c = np.array([s * (ear + 0.004 * k), ey, ez + 0.002 * k])
        a = np.arange(24) / 24 * 2 * np.pi
        rows = [
            (0.030, -0.014, 2),
            (0.039, -0.012, 2),
            (0.041, 0.0, 2),
            (0.039, 0.006, 2),
            (0.036, 0.008, 0),
            (0.035, 0.022, 0),
            (0.028, 0.027, 0),
            (0.020, 0.028, 1),
            (0.0005, 0.029, 1),
        ]
        R = np.concatenate(
            [c + np.c_[np.full(24, s * d * k), np.cos(a) * r * k * 0.92, np.sin(a) * r * k * 1.08] for r, d, _ in rows]
        )
        fg = acc.grid(24, len(rows))
        ms = np.repeat([rows[i][2] for i in range(len(rows) - 1)], 48)
        for q in np.unique(ms):
            O.add(R, fg[ms == q] if s > 0 else fg[ms == q][:, ::-1], int(q))
    for i in (8, 16):
        a, b, c = cat_ear(path[i], unit(nr[i] + [0, 0, 0.3]), 0, 0.044 * k)
        for s in (0, 1):
            O.add(a, b[c == s], s)
    v, f, sl = O.get()
    out.append(Part("hat", "headphones", v, f, head(len(v)), sl, loose=1))
    # crown
    z0 = S["ez"] + S["h"] * 0.66
    c = np.array([0, (p[p[:, 2] > z0][:, 1].max() + p[p[:, 2] > z0][:, 1].min()) / 2, z0])
    n = 80
    r, d = acc.ring_r(p, z0, c, n)
    r = r.mean() * 0.5 + r * 0.5 + 0.012 * k
    saw = np.abs(((np.arange(n) / 10) % 1) * 2 - 1)
    ring = lambda rr, z: np.c_[c[:2] + d * rr[:, None], np.broadcast_to(z, n) + 0.12 * -d[:, 1] * r]
    hi = z0 + (0.024 + 0.040 * saw) * k
    O = acc.P()
    O.add(
        np.concatenate(
            [
                ring(r, z0),
                ring(r * 1.03, z0 + 0.012 * k),
                ring(r * 1.05, hi),
                ring(r * 1.05 - 0.002 * k, hi),
                ring(r - 0.002 * k, z0),
            ]
        ),
        acc.grid(n, 5),
        0,
    )
    for i in range(0, n, 10):
        q = ring(r * 1.05, hi)[(i + 0) % n]
        a, b = rounded_box(q + [0, 0, 0.003 * k], [0.010 * k] * 3, (2, 2), 8, 6)
        O.add(a, b, 1)
        q = ring(r * 1.045, z0 + 0.016 * k)[(i + 5) % n]
        a, b = rounded_box(q, [0.011 * k, 0.011 * k, 0.014 * k], (2, 2), 8, 6)
        O.add(a, b, 1)
    v, f, sl = O.get()
    out.append(Part("hat", "crown", v, f, head(len(v)), sl, metal=1))
    # cycle helmet: a smooth shell with a coloured stripe and a small peak
    z0 = S["ez"] + S["h"] * 0.40
    c = np.array([0, (p[p[:, 2] > z0][:, 1].max() + p[p[:, 2] > z0][:, 1].min()) / 2, z0])
    n = 48
    r, d = acc.ring_r(p, z0 + 0.008, c, n)
    r = r + 0.019 * k
    top = S["top"] - z0 + 0.030 * k
    lift = -d[:, 1]
    rows = []
    for a in np.sin(np.linspace(0, 1, 11) * np.pi / 2)[:-1]:
        q = (1 - a**2.3) ** (1 / 2.3)
        rows.append(
            np.c_[
                c[:2] + d * (r * q)[:, None],
                z0 + top * a + (0.10 * lift * r - 0.020 * k * np.abs(d[:, 0]) ** 3) * (1 - a),
            ]
        )
    v = np.r_[np.concatenate(rows), [[c[0], c[1], z0 + top]]]
    f = np.r_[acc.grid(n, 10), [[9 * n + j, 9 * n + (j + 1) % n, 10 * n] for j in range(n)]]
    stripe = np.abs(v[f].mean(1)[:, 0]) < 0.017 * k
    O = acc.P().add(v, f[~stripe], 0).add(v, f[stripe], 1)
    lip = np.r_[rows[0], c + (rows[0] - c) * [0.90, 0.90, 1] + [0, 0, 0.004 * k]]
    O.add(lip, acc.grid(n, 2)[:, ::-1], 2)
    v, f, sl = O.get()
    out.append(Part("hat", "helmet", v, f, head(len(v)), sl))
    # combat helmet: a deep shell that reaches the ears, a front mount and two side rails
    z0 = S["ez"] + S["h"] * 0.18
    c = np.array([0, (p[p[:, 2] > z0][:, 1].max() + p[p[:, 2] > z0][:, 1].min()) / 2, z0])
    r, d = acc.ring_r(p, z0 + 0.010, c, n)
    r = r + 0.024 * k
    top = S["top"] - z0 + 0.030 * k
    lift = -d[:, 1]
    rows = []
    for a_ in np.sin(np.linspace(0, 1, 13) * np.pi / 2)[:-1]:
        q = (1 - a_**2.1) ** (1 / 2.1)
        flare = 1 + 0.045 * np.clip(1 - a_ * 6, 0, 1) * (1 + 0.8 * np.abs(d[:, 0]))  # the rim stands off at the sides
        rows.append(
            np.c_[
                c[:2] + d * (r * q * flare)[:, None],
                z0 + top * a_ + (0.07 * lift * r - 0.010 * k * np.abs(d[:, 0]) ** 3) * (1 - a_),
            ]
        )
    m_ = len(rows)
    v = np.r_[np.concatenate(rows), [[c[0], c[1], z0 + top]]]
    f = np.r_[acc.grid(n, m_), [[(m_ - 1) * n + j, (m_ - 1) * n + (j + 1) % n, m_ * n] for j in range(n)]]
    O = acc.P().add(v, f, 0)
    lip = np.r_[rows[0], c + (rows[0] - c) * [0.93, 0.93, 1] + [0, 0, 0.004 * k]]
    O.add(lip, acc.grid(n, 2)[:, ::-1], 2)
    i0 = int(np.argmin(np.abs(np.arctan2(d[:, 0], -d[:, 1]))))  # the point straight ahead
    fr = rows[0][i0] + [0, -0.006 * k, 0.050 * k]
    a, b = rounded_box(fr, [0.036 * k, 0.012 * k, 0.026 * k], (2, 2), 8, 6)
    O.add(a, b, 1)
    for s_ in (1, -1):
        j = int(np.argmin(np.abs(d[:, 0] - s_) + np.abs(d[:, 1])))
        a, b = rounded_box(rows[2][j] + [s_ * 0.004 * k, 0, 0.012 * k], [0.008 * k, 0.040 * k, 0.012 * k], (2, 2), 8, 6)
        O.add(a, b, 1)
    v, f, sl = O.get()
    out.append(Part("hat", "combat_helmet", v, f, head(len(v)), sl))
    # beret: a flat soft disc pulled to one side, with a band
    z0 = S["ez"] + S["h"] * 0.40
    c = np.array([0, (p[p[:, 2] > z0][:, 1].max() + p[p[:, 2] > z0][:, 1].min()) / 2, z0])
    r, d = acc.ring_r(p, z0 + 0.010, c, n)
    r = r + 0.014 * k
    rows = []
    band_ = np.c_[c[:2] + d * (r * 0.995)[:, None], np.full(n, z0 - 0.012 * k) + 0.10 * lift * r]
    rows.append(band_)
    for a_ in np.linspace(0, 1, 9):
        puff = 1 + 0.30 * np.sin(np.pi * min(a_ * 1.5, 1)) ** 0.8
        rr = r * puff * (1 - 0.72 * a_**2.4)
        z_ = z0 + (0.016 + 0.052 * np.sin(a_ * np.pi / 2)) * k * 1.0
        rows.append(
            np.c_[
                c[:2] + d * rr[:, None] + np.c_[(0.020 * k * a_) * np.ones(n), np.zeros(n)],
                z_ + 0.07 * lift * r * (1 - a_) - 0.028 * k * d[:, 0] * (0.4 + a_),
            ]
        )
    v = np.r_[np.concatenate(rows), [rows[-1].mean(0)]]
    f = np.r_[
        acc.grid(n, len(rows)),
        [[(len(rows) - 1) * n + j, (len(rows) - 1) * n + (j + 1) % n, len(rows) * n] for j in range(n)],
    ]
    O = acc.P().add(v, f[: n * 2], 1).add(v, f[n * 2 :], 0)
    v, f, sl = O.get()
    out.append(Part("hat", "beret", v, f, head(len(v)), sl))
    return out


# ---------------------------------------------------------------- neck
def neck_ring(B, drop, wx, wy, off, n=48, power=1.6):
    "closed loop round the neck, `drop` metres lower in front"
    H = B.H[IX["Neck"]]
    t = np.arange(n) / n * 2 * np.pi
    z = H[2] + 0.012 * B.k - drop * np.clip(0.5 + 0.5 * np.cos(t), 0, 1) ** power
    p = np.c_[np.sin(t) * wx, H[1] + 0.010 * B.k - np.cos(t) * wy, z]
    for _ in range(8):
        p, _n = B.lift(p, off)
        p = np.c_[[gaussian_filter1d(p[:, a], 1.5, mode="wrap") for a in range(3)]].T
    return p, t


def neckwear(B):
    out = []
    k = B.k
    # scarf: two soft coils and two tails that the runtime can blow back
    p, t = neck_ring(B, 0.035 * k, 0.085 * k, 0.075 * k, 0.018 * k)
    O = acc.P()
    for r, dz, a in ((0.026, -0.004, 0.0), (0.024, 0.026, 0.9)):
        q = p + np.c_[0 * t, 0 * t, dz * k + 0.007 * k * np.sin(t + a)]
        v, f = acc.tube(q, r * k * (1 + 0.10 * np.sin(5 * t + a)), 9, True)
        O.add(v, f, 0)
    ring = len(O.v[0]) + len(O.v[1])
    flow = [np.zeros((ring, 3))]
    for s, L in ((1, 0.46), (-1, 0.38)):
        n = 16
        u = np.linspace(0, 1, n)
        H = B.H[IX["Neck"]]
        path = np.c_[s * (0.030 + 0.030 * u) * k, np.full(n, H[1] + 0.06 * k), H[2] - (0.01 + L * u) * k]
        for _ in range(3):
            path, _n = B.lift(path, 0.028 * k, True)
            path = gaussian_filter1d(path, 1.0, axis=0, mode="nearest")
        v, f = ribbon(path, np.tile([1.0, 0, 0], (n, 1)), 0.075 * k, np.tile([0, 1.0, 0], (n, 1)), 0.010 * k)
        fz = u[f % n].mean(1)
        for q in (0, 1):
            O.add(v, f[(fz > 0.80) == bool(q)], q)
            uu = np.tile(u, 4)
            flow.append(
                np.c_[
                    0.05 * np.sin(uu * 7) * uu * k * s,
                    0.95 * L * uu * k,
                    (0.72 * L * uu + 0.05 * np.sin(uu * 9 + s) * uu) * k,
                ]
            )
    v, f, sl = O.get()
    W = B.bind(v)
    W *= 0
    W[:, IX["Spine2"]] = 0.6
    W[:, IX["Neck"]] = 0.4
    W[ring:, IX["Spine2"]], W[ring:, IX["Neck"]] = 0.9, 0.1
    out.append(Part("neck", "scarf", v, f, W, sl, None, {"flow": np.concatenate(flow)}, fabric="knit"))
    # necktie over a shirt
    z0, z1 = B.H[IX["Neck"]][2] - 0.012 * k, B.H[IX["Hips"]][2] + 0.085 * k
    n = 18
    u = np.linspace(0, 1, n)
    path = np.c_[0 * u, np.full(n, -0.2), z0 + (z1 - z0) * u]
    path[:, 1] = [
        B.P[(np.abs(B.P[:, 0]) < 0.035 * k) & (np.abs(B.P[:, 2] - z) < 0.012 * k)][:, 1].min()
        for z in np.minimum(path[:, 2], z0 - 0.02 * k)
    ]
    path[:, 1] = np.minimum(gaussian_filter1d(path[:, 1], 1.5, mode="nearest"), path[:, 1]) - 0.011 * k
    path[0, 1] += 0.004 * k
    w = np.interp(u, [0, 0.03, 0.075, 0.09, 0.92, 1], [0.040, 0.042, 0.026, 0.030, 0.082, 0.004]) * k
    v = np.concatenate(
        [path + [1, 0, 0] * w[:, None] * a + [0, b * k, 0] for a, b in ((-0.5, 0.001), (0, -0.004), (0.5, 0.001))]
    )
    I = np.arange(3 * n).reshape(3, n)
    f = np.concatenate(
        [
            [[I[a, i], I[a, i + 1], I[a + 1, i + 1]], [I[a, i], I[a + 1, i + 1], I[a + 1, i]]]
            for a in (0, 1)
            for i in range(n - 1)
        ]
    )
    fz = u[f % n].mean(1)
    v0 = len(v)
    O = acc.P().add(v, f[fz > 0.08], 0).add(v, f[fz <= 0.08], 1)
    v, f, sl = O.get()
    out.append(Part("neck", "tie", v, f, B.bind(v, 24), sl, None, {**B.morph(v), "overOuter": np.zeros_like(v)}))
    # chain with a round pendant
    p, t = neck_ring(B, 0.150 * k, 0.078 * k, 0.070 * k, 0.007 * k, 96, 2.2)
    O = acc.P()
    v, f = acc.tube(p, 0.0036 * k * (1 + 0.45 * np.cos(t * 48)), 6, True)
    O.add(v, f, 0)
    a, b = rounded_box(p[0] + [0, -0.004 * k, -0.026 * k], np.array([0.048, 0.008, 0.048]) * k, (2, 2), 24, 9)
    O.add(a, b, 0)
    v, f, sl = O.get()
    out.append(Part("neck", "chain", v, f, B.bind(v, 24), sl, None, B.morph(v), metal=1))
    return out


# ---------------------------------------------------------------- back
def cape(B):
    k, H = B.k, B.H
    zn, zs, ze = H[IX["Neck"]][2] - 0.012 * k, H[IX["LeftArm"]][2], H[IX["LeftLeg"]][2] - 0.06 * k
    nu, nz = 41, 26
    s = np.linspace(0, 1, nz)
    z = np.where(
        s < 0.32, zn + (zs - 0.055 * k - zn) * (s / 0.32), zs - 0.055 * k + (ze - zs + 0.055 * k) * (s - 0.32) / 0.68
    )
    c = np.array([0, H[IX["Neck"]][1] + 0.012 * k, 0])
    N = 96
    R = []
    for q in z:
        r, _ = acc.ring_r(B.shoulders, max(q, H[IX["LeftUpLeg"]][2] + 0.02), c, N, 0.016 * k)
        R.append(r)
    R = np.maximum.accumulate(np.array(R), 0)
    R = gaussian_filter1d(gaussian_filter1d(R, 1.6, axis=0, mode="nearest"), 2.0, axis=1, mode="wrap")
    u = np.linspace(-1, 1, nu)
    half = np.interp(s, [0, 0.10, 0.32, 0.55, 1], [2.45, 2.25, 1.75, 1.40, 1.30])
    V = []
    for i in range(nz):
        th = np.pi + u * half[i]
        r = np.interp((th / (2 * np.pi) * N) % N, np.arange(N + 1), np.r_[R[i], R[i][0]])
        dn = np.clip((s[i] - 0.25) / 0.75, 0, 1)
        r = r + (0.034 + 0.105 * dn) * k + 0.024 * k * dn * np.cos(u * 15 + 0.4 * np.sin(u * 4))
        V.append(np.c_[c[0] + np.sin(th) * r, c[1] - np.cos(th) * r, np.full(nu, z[i])])
    v = np.concatenate(V)
    f = acc.grid(nu, nz, False)
    A = G.adj(f, len(v))
    T = cKDTree(B.shoulders)
    top = np.repeat(np.clip((0.55 - s) / 0.15, 0, 1), nu)
    for _ in range(6):  # over the shoulders the cloth must clear whatever is worn below
        dd, i = T.query(v, k=6)
        w = 1 / (dd + 0.004) ** 2
        w /= w.sum(1, keepdims=True)
        n_ = unit((B.shn[i] * w[..., None]).sum(1))
        h_ = ((v - (B.shoulders[i] * w[..., None]).sum(1)) * n_).sum(1)
        v = v + n_ * (np.clip(0.022 * k - h_, 0, 0.03) * top)[:, None]
        v = v + 0.25 * (A @ v - v) * (top * (np.abs(np.tile(u, nz)) < 0.99) * (np.repeat(s, nu) > 0))[:, None]
    if G.normals(v, f)[(nz // 2) * nu + nu // 2, 1] < 0:
        f = f[:, ::-1]
    ss, uu = np.repeat(s, nu), np.tile(u, nz)
    zz = v[:, 2]
    W = np.zeros((len(v), len(mh.ORDER)))
    chain = [("Spine2", H[IX["Spine2"]][2] + 0.03), ("Spine1", H[IX["Spine1"]][2]), ("Hips", H[IX["Hips"]][2])]
    zs_ = [q for _, q in chain]
    for a, (j, _) in enumerate(chain):
        W[:, IX[j]] = np.interp(zz, zs_[::-1], np.eye(3)[a][::-1])
    lg = np.clip((H[IX["Hips"]][2] - zz) / (H[IX["Hips"]][2] - ze), 0, 1) * 0.42
    x = np.clip(v[:, 0] / (0.16 * k) * 0.5 + 0.5, 0, 1)
    W[:, IX["Hips"]] *= 1 - lg
    W[:, IX["LeftUpLeg"]], W[:, IX["RightUpLeg"]] = lg * x, lg * (1 - x)
    d = np.clip((ss - 0.22) / 0.78, 0, 1)
    flow = np.c_[
        0.05 * d * np.sin(uu * 5) * k,
        (0.62 * d**1.35 + 0.045 * d * np.sin(uu * 7 + ss * 9)) * k,
        (0.30 * d**2 + 0.03 * d * np.cos(uu * 6)) * k,
    ]
    pr = patch(v, f, W, {"flow": flow}, (0, zs - 0.21 * k), 0.30 * k, 0.30 * k, True, 0.003)
    n = G.normals(v, f)
    out = np.r_[v, v - n * 0.004 * k]
    F = np.r_[f, f[:, ::-1] + len(v)]
    O = acc.P()
    clasp = []
    for sg in (0, nu - 1):
        a, b = rounded_box(v[nu * 1 + sg] + [0, -0.004 * k, 0], np.array([0.030, 0.016, 0.030]) * k, (2, 2), 12, 7)
        clasp.append((a, b))
    V, F_, sl, m = [out], [F], [np.r_[np.zeros(len(f), int), np.ones(len(f), int)]], len(out)
    W2, fl = [W, W], [flow, flow]
    for a, b in clasp:
        V.append(a)
        F_.append(b + m)
        sl.append(np.full(len(b), 1))
        m += len(a)
        w = np.zeros((len(a), len(mh.ORDER)))
        w[:, IX["Spine2"]] = 1
        W2.append(w)
        fl.append(np.zeros_like(a))
    return Part(
        "back",
        "cape",
        np.concatenate(V),
        np.concatenate(F_),
        np.concatenate(W2),
        np.concatenate(sl),
        None,
        {"flow": np.concatenate(fl)},
        dict(print_back=pr),
    )


def backpack(B, cat=False):
    k, H = B.k, B.H
    zc = (H[IX["Neck"]][2] + H[IX["Hips"]][2]) / 2 + 0.005 * k
    size = np.array([0.28, 0.13, 0.38]) * k
    P_ = B.P
    s = P_[(np.abs(P_[:, 2] - zc) < size[2] * 0.42) & (np.abs(P_[:, 0]) < 0.10 * k)]
    c = np.array([0, s[:, 1].max() + size[1] / 2 + 0.018 * k, zc])
    O = acc.P()
    v, f = rounded_box(c, size, (4.5, 5.0), 36, 15, 0.05)
    O.add(v, f, 0)
    pk = np.array([0.215, 0.05, 0.165]) * k
    pc = c + [0, size[1] / 2, -0.085 * k]
    vp, fp = rounded_box(pc, pk, (5, 5), 28, 11)
    O.add(vp, fp, 1)
    z = np.linspace(-1, 1, 21)  # zip line
    path = c + np.c_[z * size[0] * 0.44, np.full(21, size[1] * 0.40), size[2] * (0.16 + 0.27 * (1 - z**6))]
    O.add(*acc.tube(path, 0.0035 * k, 5), 2)
    t = np.linspace(0, np.pi, 11)
    O.add(
        *acc.tube(
            c + np.c_[np.cos(t) * 0.035 * k, np.full(11, -0.02 * k), size[2] / 2 - 0.004 * k + np.sin(t) * 0.035 * k],
            0.006 * k,
            6,
        ),
        1,
    )
    if cat:
        for sg in (1, -1):
            a = (
                np.array([[-1, 0, 0], [1, 0, 0], [0.45 * sg, 0, 1.5], [-1, 1, 0], [1, 1, 0], [0.45 * sg, 0.8, 1.45]])
                * np.array([0.045, 0.045, 0.05])
                * k
            )
            O.add(
                a + c + [sg * 0.082 * k, -0.02 * k, size[2] * 0.45],
                [[0, 1, 2], [4, 3, 5], [0, 2, 5], [0, 5, 3], [1, 4, 5], [1, 5, 2]],
                0,
            )
    rn = sum(len(q) for q in O.v)
    W = [rigid(rn, Spine2=0.65, Spine1=0.35)]
    over = [np.tile([0, 0.022 * k, 0], (rn, 1))]
    # straps: over the shoulder, down the chest, back under the arm
    for sg in (1, -1):
        zt, sh = c[2] + size[2] * 0.40, H[IX["LeftArm"]]
        xs = 0.095 * k
        front = P_[(np.abs(P_[:, 0] - xs) < 0.02 * k)]
        col = lambda z_: front[np.abs(front[:, 2] - z_) < 0.02 * k]
        zl = zc - 0.03 * k
        key = [
            [xs * 0.8, c[1] - size[1] * 0.42, zt],
            [xs * 0.95, sh[1] + 0.045 * k, sh[2] + 0.045 * k],
            [xs, sh[1] - 0.015 * k, sh[2] + 0.05 * k],
        ]
        for q in np.linspace(sh[2] - 0.02 * k, zl + 0.04 * k, 4):
            r = col(q)
            key.append([xs * (1 + 0.10 * (sh[2] - q) / 0.2), (r[:, 1].min() if len(r) else -0.1), q])
        side = P_[np.abs(P_[:, 2] - zl) < 0.02 * k]
        hw = side[:, 0].max()
        ym = (side[:, 1].min() + side[:, 1].max()) / 2
        key += [
            [hw * 0.93, ym - 0.045 * k, zl + 0.005 * k],
            [hw, ym, zl - 0.01 * k],
            [hw * 0.95, ym + 0.05 * k, zl - 0.03 * k],
            [size[0] * 0.42, c[1] - size[1] * 0.40, c[2] - size[2] * 0.36],
        ]
        key = np.array(key)
        from scipy.interpolate import PchipInterpolator

        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(key, axis=0), axis=1))]
        u = np.linspace(0, L[-1], 40)
        path = PchipInterpolator(L, key, axis=0)(u)
        ends = np.clip(np.minimum(u, u[-1] - u) / (0.05 * k), 0, 1)[:, None]
        for _ in range(4):
            q, nn = B.lift(path, 0.012 * k)
            path = path * (1 - ends) + q * ends
            path = path * 0.4 + 0.6 * gaussian_filter1d(path, 1.0, axis=0, mode="nearest")
        T = unit(np.gradient(path, axis=0))
        _, nn = B.lift(path, 0.02)
        nn = unit(nn - (nn * T).sum(1, keepdims=True) * T)
        sd = np.cross(T, nn)
        v, f = ribbon(path, sd, 0.042 * k, nn, 0.007 * k)
        v = v * [sg, 1, 1]
        O.add(v, f if sg > 0 else f[:, ::-1], 1)
        w = np.zeros((len(v), BAG + 1))
        w[:, : len(mh.ORDER)] = B.bind(v, 20)
        e = np.tile(ends, (4, 1))
        w = w * e + rigid(len(v), Spine2=0.65, Spine1=0.35) * (1 - e)
        W.append(w)
        over.append(np.tile(nn, (4, 1)) * [sg, 1, 1] * 0.022 * k * e + np.array([0, 0.022 * k, 0]) * (1 - e))
    v, f, sl = O.get()
    W, over = np.concatenate(W), np.concatenate(over)
    pr = patch(
        vp,
        fp,
        rigid(len(vp), Spine2=0.65, Spine1=0.35),
        {"overOuter": np.tile([0, 0.022 * k, 0], (len(vp), 1))},
        (0, pc[2]),
        0.13 * k,
        0.13 * k,
        True,
        0.0015,
    )
    return Part("back", "catpack" if cat else "backpack", v, f, W, sl, None, {"overOuter": over}, dict(print_back=pr))


def wings(B):
    k, H = B.k, B.H
    P_ = B.P
    z0 = H[IX["Spine2"]][2] + 0.10 * k
    y0 = P_[(np.abs(P_[:, 2] - z0) < 0.03 * k) & (np.abs(P_[:, 0]) < 0.08 * k)][:, 1].max() + 0.024 * k
    O = acc.P()
    fl = []
    for sg in (1, -1):
        for row, (n, L0, L1, w0) in enumerate(((8, 0.24, 0.50, 0.075), (7, 0.15, 0.30, 0.065), (5, 0.09, 0.17, 0.055))):
            for i in range(n):
                q = i / (n - 1)
                root = np.array([0.03 + 0.26 * q, 0.018 + 0.05 * q - 0.010 * row, 0.02 + 0.15 * np.sin(q * 1.7)]) * k
                a = np.radians(-78 + 92 * q)  # inner feathers hang, outer ones reach out
                L = (L0 + (L1 - L0) * q) * k
                d, sd = np.array([np.cos(a), 0.22, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
                t = np.linspace(0, 1, 7)
                w = w0 * k * np.sqrt(np.clip(np.sin(np.pi * np.clip(0.14 + 0.86 * t, 0, 1)), 0, 1)) * 0.6
                mid = root + d * (L * t)[:, None] + np.array([0, 0.05 * k, 0]) * (t**2)[:, None]
                v = np.concatenate([mid - sd * w[:, None], mid + np.array([0, 0.006 * k, 0]), mid + sd * w[:, None]])
                I = np.arange(21).reshape(3, 7)
                f = np.concatenate(
                    [
                        [[I[a_, j], I[a_, j + 1], I[a_ + 1, j + 1]], [I[a_, j], I[a_ + 1, j + 1], I[a_ + 1, j]]]
                        for a_ in (0, 1)
                        for j in range(6)
                    ]
                )
                v = v * [sg, 1, 1] + [0, y0, z0]
                O.add(v, f if sg < 0 else f[:, ::-1], 1 if row == 2 else 0)
                x = np.abs(v[:, 0])
                fl.append(np.c_[-0.35 * v[:, 0], 0.75 * x, 0.10 * x])
    v, f, sl = O.get()
    return Part(
        "back",
        "wings",
        v,
        f,
        rigid(len(v), Spine2=1.0),
        sl,
        None,
        {"flow": np.concatenate(fl), "overOuter": np.tile([0, 0.022 * k, 0], (len(v), 1))},
    )


# ---------------------------------------------------------------- bags
def hand_point(B):
    "joint of the hanging bag, in the palm of the left hand"
    H = B.H
    return H[IX["LeftHand"]] * 0.35 + 0.65 * H[IX["LeftMiddle1" if "LeftMiddle1" in IX else "LeftHandMiddle1"]]


def bags(B):
    k = B.k
    h = hand_point(B)
    out = []
    # tote ("shopper"): soft cloth bag with two loops
    w, d, t, hd = 0.36 * k, 0.09 * k, 0.37 * k, 0.17 * k
    nu, nv = 40, 12
    a = np.arange(nu) / nu * 2 * np.pi
    V = []
    for i, s in enumerate(np.linspace(0, 1, nv)):
        ex = 4.0
        X = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / ex) * w / 2 * (1 - 0.05 * s)
        Y = (
            np.sign(np.sin(a))
            * np.abs(np.sin(a)) ** (2 / ex)
            * d
            / 2
            * (0.40 + 0.75 * np.sin(np.clip(s, 0, 1) * np.pi * 0.72))
        )
        Y += 0.006 * k * np.sin(a * 3 + s * 5) * s
        V.append(np.c_[X, Y, np.full(nu, -hd - t * s)])
    v = np.concatenate(V + [np.array([[0, 0, -hd - t]])])
    f = np.r_[acc.grid(nu, nv), [[(nv - 1) * nu + (j + 1) % nu, (nv - 1) * nu + j, nv * nu] for j in range(nu)]]
    f = outward(v, f)
    # x is along the walking direction: the bag hangs flat against the leg, printed side outwards
    turn = lambda q: np.c_[q[:, 1] + 0.045 * k, -q[:, 0], q[:, 2]]
    body, bf = v, f
    O = acc.P().add(turn(v), f, 0)
    for s in (1, -1):
        u = np.linspace(-1, 1, 21)
        path = np.c_[
            u * w * 0.21 * (1 - 0.45 * (1 - u**2)),
            np.full(21, s * d * 0.20) * np.abs(u) ** 0.7,
            -hd - 0.03 * k + (hd + 0.032 * k) * (1 - np.abs(u) ** 2.4),
        ]
        T = unit(np.gradient(path, axis=0))
        nn = np.tile([0, 1.0, 0], (21, 1))
        x, g = ribbon(path, np.cross(T, nn), 0.024 * k, nn, 0.004 * k)
        O.add(turn(x), g, 1)
    v, f, sl = O.get()
    # shift the handles over the palm, the cloth stays outside the thigh
    v = v - [0.045 * k, 0, 0] * np.clip((v[:, 2] + hd) / hd, 0, 1)[:, None]
    prs = {}
    for nm, sg in (("print_bag", -1), ("printback_bag", 1)):  # outward side, then the side next to the leg
        pr = patch(body * [sg, sg, 1], bf, rigid(len(body), Bag=1.0), {}, (0, -hd - t * 0.52), 0.27 * k, 0.27 * k)
        pr["v"] = turn(pr["v"] * [sg, sg, 1]) + h
        pr["n"] = turn(pr["n"] * [sg, sg, 1]) - [0.045 * k, 0, 0]
        prs[nm] = pr
    out.append(Part("bag", "shopper", v + h, f, rigid(len(v), Bag=1.0), sl, None, {}, prs, held=1))
    # handbag with a flap and a clasp
    O = acc.P()
    hd = 0.105 * k
    sz = np.array([0.25, 0.095, 0.165]) * k
    c = np.array([0, 0, -hd - sz[2] / 2])
    v, f = rounded_box(c, sz, (6, 5), 32, 13, 0.10)
    O.add(turn(v), f, 0)
    v, f = rounded_box(c + [0, 0, sz[2] * 0.20], sz * [0.955, 1.10, 0.62], (6, 5), 32, 9, 0.06)
    O.add(turn(v), f, 1)
    for s in (1, -1):
        a, b = rounded_box(c + [0, s * sz[1] * 0.57, -sz[2] * 0.08], np.array([0.030, 0.010, 0.024]) * k, (4, 4), 14, 7)
        O.add(turn(a), b, 2)
    t_ = np.linspace(0, np.pi, 17)
    O.add(
        turn(
            np.array(
                acc.tube(
                    np.c_[np.cos(t_) * 0.062 * k, 0 * t_, -hd - 0.002 * k + np.sin(t_) ** 0.8 * (hd + 0.004 * k)],
                    0.0055 * k,
                    7,
                )[0]
            )
        ),
        acc.tube(np.c_[np.cos(t_), 0 * t_, np.sin(t_)], 0.1, 7)[1],
        1,
    )
    v, f, sl = O.get()
    v = v - np.array([0.045 * k, 0, 0]) * np.clip((v[:, 2] + hd) / hd, 0, 1)[:, None]
    out.append(Part("bag", "handbag", v + h, f, rigid(len(v), Bag=1.0), sl, None, {}, held=1))
    # crossbody: strap from the right shoulder to the left hip
    H = B.H
    zh = H[IX["Hips"]][2] + 0.045 * k
    P_ = B.P
    hip = P_[np.abs(P_[:, 2] - zh) < 0.02 * k]
    A, Z = (
        np.array([-0.075 * k, H[IX["LeftArm"]][1], H[IX["LeftArm"]][2] + 0.05 * k]),
        np.array([hip[:, 0].max(), hip[:, 1].mean(), zh]),
    )
    e = unit(Z - A)
    mid = (A + Z) / 2
    n = 64
    th = np.arange(n) / n * 2 * np.pi
    rl = np.linalg.norm(Z - A) / 2 + 0.05 * k
    p = mid + e * (np.cos(th) * rl)[:, None] + np.array([0, 1.0, 0]) * (np.sin(th) * 0.17 * k)[:, None]
    for _ in range(10):
        q, nn = B.lift(p, 0.011 * k)
        p = gaussian_filter1d(q, 1.6, axis=0, mode="wrap")
    p, nn = B.lift(p, 0.011 * k, True)
    p, nn = np.r_[p, p[:1]], np.r_[nn, nn[:1]]
    T = unit(np.gradient(p, axis=0))
    nn = unit(nn - (nn * T).sum(1, keepdims=True) * T)
    v, f = ribbon(p, np.cross(T, nn), 0.026 * k, nn, 0.005 * k)
    O = acc.P().add(v, f, 1)
    ns = len(v)
    i = np.argmin(np.linalg.norm(p - Z, axis=1))
    c = np.array([hip[:, 0].max() * 0.86 + 0.052 * k, Z[1] - 0.075 * k, zh - 0.045 * k])
    sz = np.array([0.20, 0.068, 0.135]) * k
    a, b = rounded_box([0, 0, 0], sz, (5, 5), 30, 11)
    tr = lambda q: np.c_[q[:, 1], -q[:, 0], q[:, 2]] + c
    O.add(tr(a), b, 0)
    vp, fp = a, b
    a, b = rounded_box([0, sz[1] * 0.42, -0.012 * k], sz * [0.78, 0.42, 0.55], (5, 5), 24, 9)
    O.add(tr(a), b, 1)
    a, b = acc.tube(
        np.c_[np.linspace(-0.4, 0.4, 9) * sz[0], np.full(9, sz[1] * 0.42), np.full(9, sz[2] * 0.30)], 0.003 * k, 5
    )
    O.add(tr(a), b, 2)
    v, f, sl = O.get()
    W = np.zeros((len(v), BAG + 1))
    W[:ns, : len(mh.ORDER)] = B.bind(v[:ns], 24)
    W[ns:] = rigid(len(v) - ns, Hips=0.8, LeftUpLeg=0.2)
    over = np.zeros_like(v)
    over[:ns] = np.tile(nn, (4, 1)) * 0.022 * k
    over[ns:] = [0.022 * k, 0, 0]
    out.append(Part("bag", "crossbody", v, f, W, sl, None, {"overOuter": over}))
    return out


def everything(v, H, W, M, cloth=None):
    B = Body(v, H, W, M, cloth)
    return gloves(B) + masks(B) + headwear(B) + neckwear(B) + [
        cape(B),
        backpack(B),
        backpack(B, True),
        wings(B),
    ] + bags(B), hand_point(B)
