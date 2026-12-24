"""Procedural hairstyles: strand cards grown over the character's own scalp with collision."""

import numpy as np, mh, acc, trimesh, garments as G
from scipy.spatial import cKDTree

HL_T = np.array([0, 0.5, 0.85, 1.12, 1.30, 1.50, 1.8, 2.2, np.pi])
HL_Z = np.array([0.064, 0.062, 0.040, 0.004, -0.012, 0.016, -0.020, -0.050, -0.056])


class Scalp:
    def __init__(s, v):
        s.S = S = acc.skull(v)
        s.k = k = S["k"]
        bt = G.tris(mh.FQ[mh.BODY])
        s.v = v
        n = G.normals(v, bt)
        A = G.adj(bt, len(v))
        for _ in range(4):
            n = n * 0.3 + 0.7 * (A @ n)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        H = mh.heads(v)
        b = np.unique(bt)
        b = b[v[b][:, 2] > H[mh.IX["Spine1"]][2]]
        W = mh.weights()
        ear = np.abs(v[b][:, 0]) > np.abs(S["ear"][:, 0]).max() * 0.90
        b = b[~(ear & (W[b, mh.IX["Head"]] > 0.8))]
        s.T = cKDTree(v[b])
        s.p = v[b]
        s.n = n[b]
        s.H = H
        hd = W[:, mh.IX["Head"]] > 0.8
        pp = S["p"]
        s.c = np.array(
            [
                0,
                (pp[pp[:, 2] > S["ez"] + 0.03 * k][:, 1].min() + pp[pp[:, 2] > S["ez"] + 0.03 * k][:, 1].max()) / 2,
                S["ez"] + 0.02 * k,
            ]
        )
        f = bt[hd[bt].all(1)]
        m = trimesh.Trimesh(v, f, process=False)
        P, fi = trimesh.sample.sample_surface(m, 60000, seed=2)
        s.cn = m.face_normals[fi]
        ok = s.inside(P) & ((s.cn * (P - s.c)).sum(1) > 0) & (np.abs(P[:, 0]) < np.abs(S["ear"][:, 0]).max() * 0.93)
        s.P = P[ok]

    def ang(s, p):
        d = p - s.c
        return np.abs(np.arctan2(d[:, 0], -d[:, 1]))

    def inside(s, p):
        return (p[:, 2] - s.S["ez"]) / s.k > np.interp(s.ang(p), HL_T, HL_Z)

    def sd(s, p):
        d, i = s.T.query(p, k=5)
        w = 1 / (d + 1e-4) ** 2
        w /= w.sum(1, keepdims=True)
        q = (s.p[i] * w[..., None]).sum(1)
        n = (s.n[i] * w[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        return ((p - q) * n).sum(1), n

    def roots(s, n, rng):  # blue-noise-ish
        P = s.P[rng.permutation(len(s.P))[: n * 14]]
        o = [0]
        d = np.linalg.norm(P - P[0], axis=1)
        for _ in range(n - 1):
            i = int(d.argmax())
            o.append(i)
            d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
        return P[o]


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def grow(sc, P, D, L, seg, lift, grav=0.0, stiff=0.75, target=None, curl=0, cr=0.0, ph=None, stop=None, field=None):
    k = sc.k
    n = len(P)
    p = P.copy()
    _, nr = sc.sd(p)
    d = unit(D)
    path = [p + nr * 0.001]
    N = [nr]
    st = (L / seg)[:, None]
    done = np.zeros(n, bool)
    lift = np.broadcast_to(lift, n)
    for i in range(seg):
        if target is not None:
            t = unit(target - p)
            d = unit(d * 0.35 + t * 0.65)
        if field is not None:
            d = unit(d * 0.5 + 0.5 * field(p))
        d = unit(d * stiff + (1 - stiff) * d + np.array([0, 0, -1.0]) * grav * (0.4 + i / seg))
        q = p + d * st
        s, nn = sc.sd(q)
        m = lift * min(1, (i + 1.0) / 2.2)
        q = q + nn * np.clip(m - s, 0, 0.03)[:, None]
        if target is not None or lift.max() < 0.02:
            q = q - nn * np.clip(s - m * 1.35, 0, 0.02)[:, None] * (s < 0.05)[:, None] * (
                0.8 if target is not None else 0.0
            )
        d2 = unit(q - p)
        d = np.where((s < m)[:, None], unit(d2), d)
        q = np.where(done[:, None], p, q)
        if stop is not None:
            done |= np.linalg.norm(q - stop, axis=1) < 0.016 * k
        p = q
        path.append(p.copy())
        N.append(nn)
    path = np.stack(path, 1)
    N = np.stack(N, 1)
    if curl:
        t = np.linspace(0, 1, seg + 1)[None, :, None]
        T = unit(np.gradient(path, axis=1))
        B = unit(np.cross(T, N))
        ph = ph[:, None, None]
        path = path + (
            B * np.sin(ph + t * curl * 2 * np.pi) + N * (np.cos(ph + t * curl * 2 * np.pi) + 0.6)
        ) * cr * np.minimum(1, t * 3)
    return path, N


def cards(path, N, width, rng, bow=0.18, taper=(0.75, 1.0, 0.45), strips=4):
    n, m = path.shape[:2]
    T = unit(np.gradient(path, axis=1))
    B = unit(np.cross(T, N))
    t = np.linspace(0, 1, m)
    w = np.interp(t, [0, 0.4, 1], taper)[None, :, None] * np.broadcast_to(width, n)[:, None, None]
    tw = rng.normal(0, 0.22, (n, 1, 1))
    B = unit(B + N * tw)
    V = np.stack([path - B * w / 2, path + N * w * bow, path + B * w / 2], 2)
    u0 = rng.integers(0, strips, n)[:, None, None] / strips
    fl = rng.random(n)[:, None, None] < 0.5
    U = np.broadcast_to(np.array([0.02, 0.5, 0.98])[None, None, :], (n, m, 3))
    U = np.where(fl, 1 - U, U) / strips + u0
    uv = np.stack([U, np.broadcast_to(1 - t[None, :, None], (n, m, 3))], -1)
    nn = unit(np.stack([N - B * 0.5, N, N + B * 0.5], 2))
    I = np.arange(n * m * 3).reshape(n, m, 3)
    f = []
    for a in range(2):
        f += [
            np.stack([I[:, :-1, a], I[:, :-1, a + 1], I[:, 1:, a + 1]], -1).reshape(-1, 3),
            np.stack([I[:, :-1, a], I[:, 1:, a + 1], I[:, 1:, a]], -1).reshape(-1, 3),
        ]
    sh = np.broadcast_to((0.62 + 0.38 * np.minimum(1, t * 1.6))[None, :, None], (n, m, 3)) * rng.uniform(
        0.86, 1.1, (n, 1, 1)
    )
    return V.reshape(-1, 3), np.concatenate(f), uv.reshape(-1, 2), nn.reshape(-1, 3), sh.ravel()


def drop_front(sc, path, N):
    nk = sc.H[mh.IX["Neck"]]
    p = path
    bad = (
        (np.abs(p[..., 0]) < 0.036 * sc.k) & (p[..., 1] < nk[1] - 0.02 * sc.k) & (p[..., 2] < sc.S["ez"] - 0.10 * sc.k)
    ).any(1)
    return path[~bad], N[~bad]


def merge(L):
    c = 0
    V = []
    F = []
    U = []
    N = []
    S = []
    for v, f, u, n, s in L:
        V.append(v)
        F.append(f + c)
        U.append(u)
        N.append(n)
        S.append(s)
        c += len(v)
    return tuple(np.concatenate(x) for x in (V, F, U, N, S))


def flow_part(sc, px, back=0.35, fwd=0.0):  # combed away from a parting line at x=px
    def f(p):
        q = (p - sc.c) / sc.k
        sg = np.where(q[:, 0] > px, 1.0, -1.0) * np.clip((2.3 - sc.ang(p)) / 0.9, 0.0, 1.0)
        d = np.c_[sg * 1.0, np.full(len(p), back) - fwd * (q[:, 1] < -0.02), -np.clip(np.abs(q[:, 0] - px) * 9, 0, 1.6)]
        _, n = sc.sd(p)
        return unit(d - (d * n).sum(1, keepdims=True) * n)

    return f


STYLES = ["crop", "messy", "sidepart", "curly", "afro", "bob", "long", "wavy", "ponytail", "pigtails", "bun", "spiky"]


def spikes(v, seed=4):
    "big swept-up spikes in the manner of action cartoons: solid cones, no strands"
    rng = np.random.default_rng(seed)
    sc = Scalp(v)
    k = sc.k
    P = sc.roots(58, rng)
    L = []
    for p in P:
        _, n = sc.sd(p[None])
        n = n[0]
        h = np.clip((p[2] - sc.S["ez"]) / sc.S["h"], 0, 1)
        front = np.clip(-(p[1] - sc.c[1]) / (0.09 * k), -1, 1)
        fringe = front > 0.62 and h < 0.85
        d = unit(
            n * 1.0
            + np.array([np.sign(p[0]) * 0.22, 0.45 * (1 - max(front, 0)), 0.16 + 0.12 * h])
            + rng.normal(0, 0.10, 3)
        )
        ln = (0.070 + 0.045 * h + 0.040 * rng.random()) * k
        if fringe:
            d, ln = unit(n * 0.75 + np.array([0.25 * np.sign(p[0] + 0.01), -0.25, 0.10])), 0.070 * k
        if h < 0.2:
            d, ln = unit(n * 0.45 + np.array([0, 0.45, -0.35])), 0.060 * k
        m, a = 7, np.arange(7) / 7 * 2 * np.pi
        e1 = unit(np.cross(d, [0.3, 0.1, 1.0]))
        e2 = np.cross(d, e1)
        bend = np.array([0, 0.012, -0.020 if fringe else (0.022 if h > 0.2 else -0.010)]) * k * (3.0 if fringe else 1.0)
        rows = []
        T = np.array([0, 0.25, 0.5, 0.75, 1.0])
        for t in T:
            r = 0.041 * k * (1 - t) ** 0.75 * (0.72 + 0.28 * np.cos(a * 2)) + 0.0004
            rows.append(
                p
                - n * 0.006 * k
                + d * ln * t
                + bend * t * t
                + (np.cos(a) * r)[:, None] * e1
                + (np.sin(a) * r)[:, None] * e2
            )
        V = np.concatenate(rows)
        f = acc.grid(m, 5)
        if (
            (V[f[:, 1]] - V[f[:, 0]]) * 0
            + np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]) * (V[f].mean(1) - (p + d * ln / 2))
        ).sum() < 0:
            f = f[:, ::-1]
        uv = np.c_[np.full(len(V), 0.125), np.full(len(V), 0.93)]
        nn = G.normals(V, f)
        L.append((V, f, uv, unit(nn * 0.7 + n * 0.5), np.repeat(0.62 + 0.38 * T, m)))
    return merge(L)


def style(v, name, seed=1, dens=1.0):
    if name == "spiky":
        return spikes(v)
    sc = Scalp(v)
    k = sc.k
    rng = np.random.default_rng(seed)
    R = lambda n: sc.roots(int(n * dens), rng)
    w = 1 / np.sqrt(dens)
    S = sc.S
    z = lambda p: (p[:, 2] - S["ez"]) / k
    y = lambda p: (p[:, 1] - sc.c[1]) / k
    L = []
    tan = lambda p, d: (lambda n: unit(d - (d * n).sum(1, keepdims=True) * n))(sc.sd(p)[1])
    jit = lambda n, a: rng.normal(0, a, (n, 3))
    if name == "crop":
        P = R(420)
        n = len(P)
        D = tan(
            P,
            np.array([0, -1.0, -0.12])
            + np.c_[P[:, 0] * 2, 0 * P[:, 0], -np.clip(0.07 - z(P), 0, 1) * 9]
            + jit(n, 0.28),
        )
        tp = np.clip((z(P) - 0.03) / 0.05, 0, 1)
        a, b = grow(sc, P, D + sc.sd(P)[1] * 0.4, (0.020 + 0.016 * tp) * k, 4, (0.004 + 0.007 * tp) * k)
        L.append(cards(a, b, 0.015 * k * w, rng))
    elif name == "messy":
        P = R(460)
        n = len(P)
        tp = np.clip((z(P) - 0.035) / 0.05, 0, 1)
        D = (
            tan(P, np.c_[np.sin(P[:, 0] * 60) * 0.6, -0.9 + 0 * P[:, 0], -(1 - tp) * 1.3] + jit(n, 0.45))
            + sc.sd(P)[1] * (0.35 + 0.5 * tp)[:, None]
        )
        a, b = grow(sc, P, D, (0.028 + 0.034 * tp) * k, 5, (0.005 + 0.013 * tp) * k, grav=0.10)
        L.append(cards(a, b, 0.017 * k * w, rng, taper=(0.8, 1.0, 0.2)))
    elif name == "sidepart":
        P = R(430)
        f = flow_part(sc, 0.028, back=0.45)
        n = len(P)
        tp = np.clip((z(P) - 0.05) / 0.04, 0, 1)
        a, b = grow(
            sc,
            P,
            f(P) + jit(n, 0.12) + sc.sd(P)[1] * 0.45 * tp[:, None],
            (0.026 + 0.052 * tp) * k,
            6,
            (0.005 + 0.010 * tp) * k,
            field=f,
        )
        L.append(cards(a, b, 0.018 * k * w, rng))
    elif name == "curly":
        for lf, nn in ((0.010, 230), (0.024, 300)):
            P = R(nn)
            n = len(P)
            D = sc.sd(P)[1] * 0.9 + jit(n, 0.5)
            a, b = grow(
                sc,
                P,
                D,
                rng.uniform(0.045, 0.065, n) * k,
                9,
                lf * k,
                grav=0.22,
                curl=1.7,
                cr=0.0085 * k,
                ph=rng.random(n) * 6.28,
            )
            L.append(cards(a, b, 0.013 * k * w, rng, taper=(0.8, 1.0, 0.7)))
    elif name == "afro":
        for lf, nn in ((0.022, 230), (0.046, 430)):
            P = R(nn)
            n = len(P)
            _, nn_ = sc.sd(P)
            o = unit(P - sc.c) * 0.6 + nn_ * 0.4
            t = np.linspace(0, 1, 7)[None, :, None]
            a = P[:, None] + o[:, None] * t * (lf * k)
            T2 = unit(jit(n, 1.0))
            T2 = unit(T2 - (T2 * o).sum(1, keepdims=True) * o)
            B2 = np.cross(o, T2)
            ph = t * 2 * np.pi * 1.3 + rng.random(n)[:, None, None] * 6.28
            a = a + (T2[:, None] * np.cos(ph) + B2[:, None] * np.sin(ph)) * 0.011 * k * np.minimum(1, t * 2)
            L.append(cards(a, np.repeat(o[:, None], 7, 1), 0.020 * k * w, rng, bow=0.3, taper=(0.8, 1.1, 0.9)))
    elif name in ("bob", "long", "wavy"):
        f = flow_part(sc, 0.0 if name != "wavy" else 0.02, back=0.30)
        nz = sc.H[mh.IX["Neck"]][2]
        zend = {"bob": S["ez"] - 0.105 * k, "long": nz - 0.20 * k, "wavy": nz - 0.15 * k}[name]
        for lf, nn in ((0.007, 210), (0.015, 240)):
            P = R(nn)
            n = len(P)
            Ls = np.clip(
                (P[:, 2] - zend) * 1.02 + np.abs(np.abs(P[:, 0]) - 0.07 * k) * 0.75 + 0.0, 0.05 * k, 1
            ) * rng.uniform(0.93, 1.03, n)
            seg = 9 if name == "bob" else 13
            g = lambda p, f=f: np.where(
                (sc.sd(p)[0] < 0.03 * k)[:, None] & (z(p) > 0.02)[:, None], f(p), np.array([[0, 0.0, -1.0]])
            )
            a, b = grow(
                sc,
                P,
                f(P) + jit(n, 0.06),
                Ls,
                seg,
                (lf + (0.004 if name == "wavy" else 0)) * k,
                grav=0.30,
                field=g,
                curl=2.6 if name == "wavy" else 0,
                cr=0.011 * k,
                ph=P[:, 0] * 90 + rng.normal(0, 0.5, n),
            )
            a, b = drop_front(sc, a, b)
            L.append(cards(a, b, 0.023 * k * w, rng, taper=(0.8, 1.05, 0.7)))
        if name == "bob":
            P = R(900 / dens)
            P = P[(sc.ang(P) < 0.62) & (z(P) > 0.072) & (z(P) < 0.112)][: int(60 * dens) + 20]
            n = len(P)
            a, b = grow(
                sc,
                P,
                tan(P, np.array([0, -1.0, -0.5]) + jit(n, 0.05)),
                (z(P) - 0.020) * 1.12 * k,
                7,
                0.010 * k,
                grav=0.35,
            )
            L.append(cards(a, b, 0.018 * k * w, rng, taper=(0.8, 1.0, 0.8)))
    else:
        ties = {
            "ponytail": [np.array([0, 0.092, 0.062])],
            "bun": [np.array([0, 0.070, 0.098])],
            "pigtails": [np.array([0.074, 0.040, 0.012]), np.array([-0.074, 0.040, 0.012])],
        }[name]
        P0 = R(400)
        for t in ties:
            T = sc.c + t * k
            s, nn = sc.sd(T[None])
            T = T + nn[0] * (0.010 * k - s[0])
            P = P0 if len(ties) == 1 else P0[(P0[:, 0] * t[0]) >= -0.0004]
            n = len(P)
            d = np.linalg.norm(P - T, axis=1)
            a, b = grow(
                sc, P, tan(P, T - P), d * 1.22 + 0.004, 8, 0.0065 * k + 0.004 * k * rng.random(n), target=T, stop=T
            )
            L.append(cards(a, b, 0.020 * k * w, rng, taper=(0.95, 1.0, 0.45)))
            if name == "bun":
                m = 70
                th = rng.random(m) * 6.28
                o = nn[0]
                e1 = unit(np.cross(o, [1, 0, 0.01]))
                e2 = np.cross(o, e1)
                tt = np.linspace(0, 1, 9)
                r0 = 0.024 * k
                C = T + o * 0.016 * k
                pa = []
                Na = []
                for j in range(m):
                    ph = th[j] + tt * 2.6
                    q = rng.random() * 6.28 + tt * 2.0
                    ring = np.outer(np.cos(ph), e1) + np.outer(np.sin(ph), e2)
                    nrm = ring * np.cos(q)[:, None] + o * np.sin(q)[:, None]
                    pa.append(C + ring * r0 * 0.62 + nrm * r0 * 0.72)
                    Na.append(nrm)
                L.append(cards(np.array(pa), np.array(Na), 0.017 * k * w, rng, taper=(0.8, 1, 0.7)))
            else:
                m = int(110 * dens) if name == "ponytail" else int(60 * dens)
                o = nn[0]
                ln = (0.30 if name == "ponytail" else 0.19) * k
                th = rng.random(m) * 6.28
                rr = np.sqrt(rng.random(m))
                e1 = unit(np.cross(o, [0, 0, 1.0]))
                e2 = np.cross(o, e1)
                off = (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)) * rr[:, None]
                tt = np.linspace(0, 1, 11)
                cur = [T.copy()]
                d = unit(o * 1.0 + np.array([0, 0, 0.35]))
                for i in range(10):
                    d = unit(d + np.array([0, 0, -0.62]))
                    q = cur[-1] + d * ln / 10
                    s_, n_ = sc.sd(q[None])
                    q = q + n_[0] * max(0, 0.026 * k - s_[0])
                    cur.append(q)
                cur = np.array(cur)
                bell = np.interp(tt, [0, 0.12, 0.5, 1], [0.007, 0.018, 0.027, 0.013]) * k
                pa = cur[None] + off[:, None] * bell[None, :, None]
                ex = rng.uniform(0.88, 1.06, m)
                pa = cur[0] + (pa - cur[0]) * ex[:, None, None]
                L.append(
                    cards(pa, unit(np.repeat(off[:, None], 11, 1) + 1e-4), 0.017 * k * w, rng, taper=(0.8, 1.1, 0.45))
                )
                v_, f_ = acc.tube(
                    T
                    + o * 0.004 * k
                    + (
                        np.outer(np.cos(np.arange(12) / 12 * 6.283), e1)
                        + np.outer(np.sin(np.arange(12) / 12 * 6.283), e2)
                    )
                    * 0.010
                    * k,
                    0.0045 * k,
                    6,
                    True,
                )
                L.append((v_, f_, np.full((len(v_), 2), 0.5) + [[0, 0.45]], unit(v_ - T), np.full(len(v_), -1.0)))
    return merge(L)


def texture(n=512, strips=4, seed=0):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n))
    lum = np.zeros((n, n)) + 0.55
    w = n // strips
    for s in range(strips):
        for i in range(170):
            x0 = r.normal(0.5, 0.21) * w
            ln = r.uniform(0.72, 1.0) if abs(x0 / w - 0.5) < 0.32 else r.uniform(0.45, 0.9)
            am = r.uniform(0, 5)
            ph = r.random() * 6
            wd = r.uniform(0.8, 2.0)
            c = r.uniform(0.38, 1.0)
            h = int(ln * n)
            yy = np.arange(h)
            xs = x0 + am * np.sin(yy / n * 4 + ph)
            xs = np.where(yy > h * 0.7, w * 0.5 + (xs - w * 0.5) * (1 - 0.25 * (yy - h * 0.7) / (h * 0.3)), xs)
            for dx in range(-2, 3):
                xi = np.round(xs + dx).astype(int)
                ok = (xi >= 1) & (xi < w - 1)
                cv = np.clip(wd - abs(dx) + 0.2, 0, 1) * np.clip((h - yy) / (n * 0.06), 0, 1)
                yi = yy[ok]
                X = xi[ok] + s * w
                cv = cv[ok]
                lum[yi, X] = lum[yi, X] * (1 - cv) + c * cv
                a[yi, X] = np.maximum(a[yi, X], cv)
    from scipy import ndimage as nd

    return (np.clip(nd.gaussian_filter(lum, 0.5), 0, 1) * 255).astype("u1"), (np.clip(a, 0, 1) * 255).astype(
        "u1"
    )  # row 0 = root
