"""Garments cut from the MakeHuman tights/skirt helpers. Every vertex is a sparse combination of base vertices, so fit, weights and morphs transfer."""

import numpy as np, mh
from scipy.sparse import csr_matrix, coo_matrix, diags, vstack


def tris(q):
    t = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]


class M:
    "verts = B @ base, faces, uv, scalar fields"

    def __init__(s, B, f, uv, F):
        s.B = B.tocsr()
        s.f = f
        s.uv = uv
        s.F = F


def compact(m):
    u, i = np.unique(m.f, return_inverse=True)
    return M(m.B[u], i.reshape(-1, 3), m.uv[u], {k: v[u] for k, v in m.F.items()})


def from_group(g):
    q = mh.FQ[mh.FG == g]
    u, i = np.unique(q, return_inverse=True)
    i = i.reshape(-1, 4)
    uvq = mh.FU[mh.FG == g]
    uv = np.zeros((len(u), 2))
    uv[i.ravel()] = mh.UV[uvq.ravel()]
    B = csr_matrix((np.ones(len(u)), (np.arange(len(u)), u)), (len(u), mh.NV))
    return M(B, tris(i), uv, {})


def subdiv(m):
    e = np.sort(np.r_[m.f[:, [0, 1]], m.f[:, [1, 2]], m.f[:, [2, 0]]], 1)
    ue, inv = np.unique(e, axis=0, return_inverse=True)
    n = m.B.shape[0]
    k = len(m.f)
    a, b, c = (n + inv[:k], n + inv[k : 2 * k], n + inv[2 * k :])
    f = m.f
    B = vstack([m.B, (m.B[ue[:, 0]] + m.B[ue[:, 1]]) * 0.5])
    F = {q: np.r_[v, (v[ue[:, 0]] + v[ue[:, 1]]) / 2] for q, v in m.F.items()}
    uv = np.r_[m.uv, (m.uv[ue[:, 0]] + m.uv[ue[:, 1]]) / 2]
    return M(B, np.r_[np.c_[f[:, 0], a, c], np.c_[f[:, 1], b, a], np.c_[f[:, 2], c, b], np.c_[a, b, c]], uv, F)


def clip(m, g):
    "keep g<=0, cutting triangles exactly on the iso line; new cut verts are snapped, slivers avoided"
    g = np.where(np.abs(g) < 1e-6, -1e-6, g)
    n = len(g)
    rows = []
    cache = {}
    out = []

    def cut(i, j):
        k = (min(i, j), max(i, j))
        if k not in cache:
            a, b = k
            t = g[a] / (g[a] - g[b])
            cache[k] = n + len(rows)
            rows.append((a, b, min(max(t, 0.02), 0.98)))
        return cache[k]

    ins = g <= 0
    for t in m.f:
        s = ins[t].sum()
        if s == 3:
            out.append(t)
        elif s:
            p = []
            for q in range(3):
                i, j = t[q], t[(q + 1) % 3]
                if ins[i]:
                    p.append(i)
                if ins[i] != ins[j]:
                    p.append(cut(i, j))
            for q in range(1, len(p) - 1):
                out.append([p[0], p[q], p[q + 1]])
    if rows:
        r = np.array(rows)
        a, b, t = r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2]
        mix = lambda v: np.r_[
            v, v[a] * (1 - t).reshape(-1, *[1] * (v.ndim - 1)) + v[b] * t.reshape(-1, *[1] * (v.ndim - 1))
        ]
        m = M(
            vstack([m.B, diags(1 - t) @ m.B[a] + diags(t) @ m.B[b]]),
            np.array(out),
            mix(m.uv),
            {k: mix(v) for k, v in m.F.items()},
        )
    else:
        m = M(m.B, np.array(out), m.uv, m.F)
    return compact(m)


def split(m, g):
    "cut the mesh along g = 0 and keep both sides joined, so that two colours can meet in a clean line"
    a, b = clip(m, g), clip(m, -g)
    B = vstack([a.B, b.B])
    f = np.r_[a.f, b.f + a.B.shape[0]]
    _, i, inv = np.unique(np.round(B @ REF, 6), axis=0, return_index=True, return_inverse=True)
    F = {k: np.r_[a.F[k], b.F[k]][i] for k in m.F}
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return M(B[i], f, np.r_[a.uv, b.uv][i], F)


def trim(m):
    "below zero on the contrasting band of an open jacket: along the opening and at the sleeve ends"
    front = np.where(
        (m.F["y"] < J("Spine2")[1]) & (m.F["arm"] < 0.05), m.F["x"] - 0.33 - 0.10 * np.clip(m.F["z"] - 0.55, 0, 1), 1.0
    )
    return np.minimum(front, 1.50 - m.F["arm"])


def trimmed(m):
    return split(m, trim(m))


def adj(f, n):
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    e = np.r_[e, e[:, ::-1]]
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    A.data[:] = 1
    return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        for c in range(3):
            n[:, c] += np.bincount(f[:, k], fn[:, c], len(v))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def boundary(f):
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    k = np.sort(e, 1)
    _, i, c = np.unique(k, axis=0, return_index=True, return_counts=True)
    return e[i[c == 1]]


def loops(f):
    nx = {a: b for a, b in boundary(f)}
    L = []
    while nx:
        a, b = nx.popitem()
        l = [a]
        while b != l[0]:
            l.append(b)
            if b not in nx:
                break
            b = nx.pop(b)
        L.append(np.array(l))
    return L


_W = mh.prune(mh.weights())
# ---- reference fields, evaluated once on the man so every character gets the same topology
REF = mh.body("man")
RH = mh.heads(REF)
J = lambda n: RH[mh.IX[n]]


def fields(m):
    v = m.B @ REF
    W = m.B @ _W
    S = np.sign(v[:, 0])
    x = np.abs(v[:, 0])
    o = lambda a, b, c: np.clip(0, 0, 0)
    arm = W[
        :,
        [
            i
            for n, i in mh.IX.items()
            if any(k in n for k in ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Pinky"))
        ],
    ].sum(1)
    q = np.c_[x, v[:, 1:]]
    sh, el, wr = J("LeftArm"), J("LeftForeArm"), J("LeftHand")
    pr = lambda a, b: ((q - a) @ (b - a)) / ((b - a) @ (b - a))
    t1, t2 = pr(sh, el), pr(el, wr)
    at = np.where((t2 > 0) & (x > el[0] * 0.93), 1 + t2, t1)
    m.F["arm"] = np.where((x > sh[0] * 0.72) & (v[:, 2] > J("Hips")[2] + 0.02) & ((arm > 0.12) | (x > 0.30)), at, -1.0)
    hp, kn, an = J("LeftUpLeg")[2], J("LeftLeg")[2], J("LeftFoot")[2]
    z = v[:, 2]
    lt = np.where(z > kn, (hp - z) / (hp - kn), 1 + (kn - z) / (kn - an))
    m.F["leg"] = np.where(m.F["arm"] > 0.35, -9.0, lt)
    m.F["z"] = np.where(m.F["arm"] > 0.35, 0.5, (z - J("Hips")[2]) / (J("Neck")[2] - J("Hips")[2]))
    m.F["x"] = x / sh[0]
    m.F["y"] = v[:, 1]
    m.F["sx"] = v[:, 0] / sh[0]
    m.F["w_arm"] = arm
    return m


TI = fields(subdiv(from_group("helper-tights")))
SK = fields(subdiv(from_group("helper-skirt")))


def neck(m, front, back, width):
    "neckline: ellipse-like cut around the neck root"
    z, x, y = m.F["z"], m.F["x"], m.F["y"]
    ny = y - J("Neck")[1]
    k = np.clip(-ny / 0.09, -1, 1)
    lim = np.where(k > 0, 1.0 - front * k, 1.0 - back * (-k)) + 0.30 * np.clip(x / width, 0, 1.6) ** 2 * (
        front * 0.5 + 0.03
    )
    lim = np.minimum(lim, 0.985)
    return np.where(m.F["arm"] > 0.0, -1, z - lim)


def cut(base, **k):
    m = base
    if "neck" in k:
        m = clip(m, neck(m, *k["neck"]))
    if "sleeve" in k:
        m = clip(m, m.F["arm"] - k["sleeve"])
    if "hem" in k:
        m = clip(m, m.F["leg"] - k["hem"])  # torso garments, legs garments: lower edge
    if "top" in k:
        m = clip(m, m.F["z"] - k["top"])
        m = clip(m, np.where(m.F["arm"] > 0.3, 1.0, -1.0))
    if "tank" in k:
        m = clip(m, m.F["arm"] - 0.30)
        m = clip(m, np.where(m.F["z"] > 0.62, m.F["x"] - (k["tank"] + 0.35 * np.clip(0.80 - m.F["z"], 0, 1)), -1.0))
    if "open" in k:
        m = jacket_open(m)
    # biggest components only
    import trimesh

    c = trimesh.graph.connected_components(np.r_[m.f[:, [0, 1]], m.f[:, [1, 2]]], nodes=np.unique(m.f))
    big = max(len(x) for x in c)
    ok = np.zeros(m.B.shape[0], bool)
    for x in c:
        if len(x) > big * 0.2:
            ok[x] = True
    return compact(M(m.B, m.f[ok[m.f].all(1)], m.uv, m.F))


DEF = {  # name: (mesh, loose offset mm at torso/arms/legs, sim, slot, hides)
    "tee": (lambda: cut(TI, neck=(0.10, 0.03, 0.5), sleeve=0.62, hem=0.0), dict(o=10, arm=11, sim=1)),
    "longsleeve": (lambda: cut(TI, neck=(0.09, 0.02, 0.5), sleeve=1.93, hem=0.0), dict(o=10, arm=7, sim=1)),
    "hoodie": (lambda: cut(TI, neck=(0.08, 0.0, 0.5), sleeve=1.95, hem=0.01), dict(o=17, arm=13, sim=1, rib=1)),
    "shirt": (lambda: cut(TI, neck=(0.10, 0.02, 0.5), sleeve=1.93, hem=0.02), dict(o=11, arm=8, sim=1)),
    "tank": (lambda: cut(TI, neck=(0.24, 0.10, 0.62), tank=0.80, hem=-0.02), dict(o=9, arm=6, sim=1)),
    "jacket": (
        lambda: cut(TI, neck=(0.07, 0.0, 0.5), sleeve=1.95, hem=0.01, open=1),
        dict(o=34, arm=19, sim=0, open=1),
    ),
    "oversize": (lambda: cut(TI, neck=(0.10, 0.03, 0.5), sleeve=0.86, hem=0.09), dict(o=25, arm=27, sim=1)),
    "herosuit": (lambda: cut(TI, neck=(0.06, 0.0, 0.5), sleeve=1.95, hem=0.0), dict(o=2.4, arm=2.0, sim=0, tight=1)),
    "haori": (
        lambda: trimmed(cut(TI, neck=(0.12, 0.0, 0.5), sleeve=1.62, hem=0.13, open=1)),
        dict(o=34, arm=20, sim=0, open=1, wide=0.050),
    ),
    # uniforms, adults only (see ADULT_ONLY)
    "combat_shirt": (lambda: cut(TI, neck=(0.075, 0.015, 0.5), sleeve=1.93, hem=0.0), dict(o=10, arm=9, sim=1)),
    "field_jacket": (
        lambda: cut(TI, neck=(0.06, 0.0, 0.5), sleeve=1.95, hem=0.03, open=1),
        dict(o=30, arm=17, sim=0, open=1),
    ),
    "vest": (lambda: cut(TI, neck=(0.13, 0.05, 0.5), tank=0.90, hem=-0.07), dict(o=13, arm=6, sim=0)),
    "cargo": (lambda: cut(TI, top=0.10, hem=2.02), dict(o=9, leg=26, sim=1, pin=1)),
    "baggy": (lambda: cut(TI, top=0.10, hem=2.03), dict(o=7, leg=36, ramp=(0.22, 0.75), sim=1, pin=1)),
    "jeans": (lambda: cut(TI, top=0.10, hem=2.02), dict(o=7, leg=16, sim=1, pin=1)),
    "sweatpants": (lambda: cut(TI, top=0.13, hem=1.97), dict(o=11, leg=22, sim=1, pin=1)),
    "leggings": (lambda: cut(TI, top=0.14, hem=1.95), dict(o=3, leg=3, sim=0)),
    "shorts": (lambda: cut(TI, top=0.10, hem=0.72), dict(o=9, leg=21, sim=1, pin=1)),
    "skirt": (lambda: cut(SK, top=0.12, hem=0.80), dict(o=16, leg=18, sim=1, pin=1, flare=0.24)),
    "under_top": (lambda: cut(TI, neck=(0.20, 0.10, 0.62), tank=0.86, hem=-0.05), dict(o=1.6, arm=1.6, sim=0)),
    "under_bottom": (lambda: cut(TI, top=0.06, hem=0.42), dict(o=1.2, leg=1.2, sim=0)),
    "under_slip": (lambda: cut(TI, top=0.04, hem=0.70), dict(o=1.2, leg=2.5, sim=0)),
}


def _zt(q, H):
    return H[mh.IX["LeftUpLeg"]][2] - q[:, 2]


def skirt_out(q, v, H, scale, m):
    "keep the skirt outside the hull of both legs"
    import acc

    W = _W
    leg = (
        W[:, [mh.IX[n] for n in ("Hips", "Spine", "Spine1", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg")]].sum(1)
        > 0.6
    )
    b = np.unique(mh.FQ[mh.BODY])
    p = v[b][leg[b]]
    c = np.array([0, p[:, 1].mean(), 0])
    q = q.copy()
    zs = np.linspace(q[:, 2].min(), q[:, 2].max(), 14)
    n = 48
    R = []
    for z in zs:
        r, _ = acc.ring_r(np.r_[p, p], z, c, n, 0.02 * scale)
        R.append(r)
    R = np.array(R)
    d = q - c
    th = (np.arctan2(d[:, 0], -d[:, 1]) % (2 * np.pi)) / (2 * np.pi) * n
    i = th.astype(int) % n
    t = th - np.floor(th)
    fz = np.clip((q[:, 2] - zs[0]) / (zs[-1] - zs[0] + 1e-9) * 13, 0, 12.999)
    k = fz.astype(int)
    u = fz - k
    m = m * np.clip((0.02 + _zt(q, H)) / 0.05, 0, 1)
    rr = (
        (R[k, i] * (1 - t) + R[k, (i + 1) % n] * t) * (1 - u)
        + (R[k + 1, i] * (1 - t) + R[k + 1, (i + 1) % n] * t) * u
        + (m * scale if np.ndim(m) == 0 else m * scale)
    )
    rad = np.hypot(d[:, 0], d[:, 1])
    s = np.maximum(1, rr / rad)
    q[:, :2] = c[:2] + d[:, :2] * s[:, None]
    return q


def shape(name, v, H, scale):
    "place garment on character base verts v"
    m = TOPO[name]
    o = DEF[name][1]
    p = m.B @ v
    n = normals(p, m.f)
    A = adj(m.f, len(p))
    lg, ar = m.F["leg"], m.F["arm"]
    off = np.where(ar > 0.05, o.get("arm", o["o"]), np.where(lg > 0.15, o.get("leg", o["o"]), o["o"])) * 0.001 * scale
    if o.get("ramp"):
        a, b = o["ramp"]
        off = np.where(
            ar > 0.05, off, (o["o"] + (o["leg"] - o["o"]) * np.clip((lg - a) / (b - a), 0, 1)) * 0.001 * scale
        )
    if o.get("pin"):
        off = off * np.clip(0.35 + (0.12 - m.F["z"]) * 6, 0.35, 1)
    if name in TOPS:
        off = off + np.clip((0.24 - m.F["z"]) / 0.12, 0, 1) * 0.018 * scale * (ar < 0.05)
    if o.get("wide"):  # sleeves that open towards the hand
        off = off + np.clip((ar - 0.45) / 1.1, 0, 1) * o["wide"] * scale * (ar > 0.05)
    for _ in range(8):
        off = 0.5 * off + 0.5 * (A @ off)
    n0 = n
    for _ in range(4):
        n0 = n0 * 0.4 + 0.6 * (A @ n0)
    n0 /= np.linalg.norm(n0, axis=1, keepdims=True) + 1e-9
    q = p + n0 * off[:, None]
    if not name.startswith("under") and name != "leggings" and (o["sim"] or o.get("open")):
        b = np.unique(boundary(m.f))
        fr = np.ones(len(p))
        fr[b] = 0.0
        for _ in range(26 if o["o"] > 15 else 12 if o["o"] > 8 else 5):  # bridge concavities, never sink into the body
            q2 = q + 0.5 * (A @ q - q) * fr[:, None]
            d = ((q2 - p) * n0).sum(1)
            q = q2 + n0 * np.maximum(off * 0.75 - d, 0)[:, None]
    if o.get("flare"):
        k = np.clip(lg + 0.1, 0, 1)[:, None]
        c = np.array([0, H[mh.IX["Hips"]][1], 0])
        r = (q - c) * [1, 1, 0]
        q = q + r * k * o["flare"]
        th = np.arctan2(r[:, 0], r[:, 1])
        q += (
            r
            / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-6)
            * (np.sin(th * 11) * 0.010 * k[:, 0] * scale)[:, None]
        )
    if name == "skirt":
        q = skirt_out(q, v, H, scale, 0.014)
    return q


TOPS = (
    "tee",
    "longsleeve",
    "hoodie",
    "shirt",
    "tank",
    "jacket",
    "camisole",
    "oversize",
    "haori",
    "combat_shirt",
    "field_jacket",
)
ADULT_ONLY = ("combat_shirt", "field_jacket", "vest", "cargo")


def collider(v, bt, top, scale):
    if not top:
        z = v[:, 2] / v[:, 2].max()
        return v + normals(v, bt) * (np.clip((0.27 - z) / 0.06, 0, 1) * (z > 0.045) * 0.010 * scale)[:, None]
    z = v[:, 2] - J("Hips")[2] * v[:, 2].max() / REF[:, 2].max()
    zz = np.clip((0.24 * (J("Neck")[2] - J("Hips")[2]) * v[:, 2].max() / 1.8 - z) / 0.05, 0, 1)
    return v + normals(v, bt) * (zz * 0.015 * scale)[:, None]


def jacket_open(m):
    return clip(
        m,
        np.where(
            (m.F["y"] < J("Spine2")[1] - 0.02) & (m.F["arm"] < 0.0),
            0.20 + 0.10 * np.clip(m.F["z"] - 0.55, 0, 1) - np.abs(m.F["x"]),
            -1.0,
        ),
    )


def finish(name, q, f, uv, scale):
    "hems with thickness, plus collar / hood / buttons. returns v,f,uv,slot,src (src = vertex to copy binding from)"
    n = normals(q, f)
    V = [q]
    F = [f]
    U = [uv]
    S = [np.zeros(len(f), int)]
    src = [np.arange(len(q))]
    c = len(q)
    Ls = [l for l in loops(f) if len(l) > 12]
    name, own = (
        {"oversize": "tee", "combat_shirt": "shirt", "field_jacket": "jacket", "vest": "tank"}.get(name, name),
        name,
    )
    kind = own
    band = {"tee": 2, "longsleeve": 2, "hoodie": 3, "shirt": 1, "jacket": 2, "tank": 2}.get(name, 1)
    A = adj(f, len(q))
    t = 0.0035 * scale
    for l in Ls:
        P = q[l]
        inn = A[l] @ q - P
        inn /= np.linalg.norm(inn, axis=1, keepdims=True) + 1e-9
        for _ in range(2):
            inn = (inn + np.roll(inn, 1, 0) + np.roll(inn, -1, 0)) / 3
        w = 0.010 * scale
        rows = [P + n[l] * t * 0.5 + 0 * inn, P - n[l] * t * 0.8 - inn * 0, P - n[l] * t * 1.2 + inn * w]
        m = len(l)
        b = c
        V += rows
        U += [uv[l]] * 3
        src += [l] * 3
        c += 3 * m
        j = np.arange(m)
        k = (j + 1) % m
        ff = []
        for a in range(2):
            ff += [
                np.c_[b + a * m + k, b + a * m + j, b + (a + 1) * m + j],
                np.c_[b + a * m + k, b + (a + 1) * m + j, b + (a + 1) * m + k],
            ]
        ff = np.concatenate(ff)
        F.append(ff)
        S.append(np.zeros(len(ff), int))

    def part(v, ff, slot, u=None):
        nonlocal c
        from scipy.spatial import cKDTree

        F.append(ff + c)
        V.append(v)
        U.append(np.zeros((len(v), 2)) if u is None else u)
        S.append(np.full(len(ff), slot))
        src.append(cKDTree(q).query(v)[1])
        c += len(v)

    import acc

    nl = min(Ls, key=lambda l: -q[l][:, 2].mean())
    P = q[nl]
    if name == "jacket":
        z_ = TOPO[own].F["z"][nl]
        P = P[z_ > 0.86]
    th = np.arctan2(P[:, 0] - P[:, 0].mean(), -(P[:, 1] - P[:, 1].mean()))
    o = np.argsort(th)
    P = P[o]
    th = th[o]
    ts = np.linspace(-np.pi, np.pi, 36, endpoint=False)
    R = np.stack([np.interp(ts, np.r_[th - 2 * np.pi, th, th + 2 * np.pi], np.tile(P[:, a], 3)) for a in range(3)], 1)
    cen = R.mean(0)
    out = (R - cen) * [1, 1, 0]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    if name in ("tee", "longsleeve", "tank"):
        rr = [
            R + out * 0.003 * scale - [0, 0, 0.004 * scale],
            R + out * 0.002 * scale + [0, 0, 0.004 * scale],
            R - out * 0.004 * scale + [0, 0, 0.009 * scale],
            R - out * 0.006 * scale + [0, 0, 0.004 * scale],
        ]
        part(np.concatenate(rr), acc.grid(36, 4), 1)
    if name in ("shirt", "jacket"):
        op = np.abs(ts) > 0.16 if name == "shirt" else np.abs(ts) > 0.42
        i = np.where(op)[0]
        i = np.r_[i[ts[i] > 0], i[ts[i] < 0]]
        r = R[i]
        oo = out[i]
        e = np.clip((np.pi - np.abs(ts[i])) / np.pi, 0, 1)[:, None]
        u = np.array([0, 0, 1.0])
        rr = [
            r + oo * 0.001,
            r + oo * 0.002 * scale + u * 0.024 * scale,
            r + oo * 0.005 * scale + u * 0.030 * scale,
            r + oo * 0.012 * scale + u * 0.022 * scale,
            r + oo * (0.017 + 0.010 * e) * scale - u * (0.006 + 0.026 * e) * scale,
        ]
        part(np.concatenate(rr), acc.grid(len(i), 5, False), 0 if name == "shirt" else 0)
    if name == "hoodie":
        b = (1 - np.cos(ts)) / 2
        rad = (0.013 + 0.030 * b**2) * scale
        ctr = R + out * (rad * 0.75)[:, None] + np.c_[0 * b, 0 * b, (0.004 - 0.012 * b) * scale]
        rings = []
        for a in np.arange(9) / 9 * 2 * np.pi:
            rings.append(ctr + out * (np.cos(a) * rad * 1.15)[:, None] + np.c_[0 * b, 0 * b, np.sin(a) * rad * 0.85])
        g = np.concatenate(rings + [rings[0]])
        part(g, acc.grid(36, 10), 0)
        for s in (1, -1):
            a = R[np.argmin(np.abs(ts - s * 0.32))]
            i = np.argmin(np.linalg.norm(q - (a - [0, 0, 0.03 * scale]), axis=1))
            y = lambda z: q[(np.abs(q[:, 0] - a[0]) < 0.012) & (np.abs(q[:, 2] - z) < 0.012)][:, 1].min() - 0.004
            zs = a[2] - np.linspace(0.0, 0.15, 7) * scale
            part(
                *acc.tube(np.array([[a[0] + 0.004 * np.sin(j), y(z), z] for j, z in enumerate(zs)]), 0.0028 * scale, 5),
                1,
            )
    if name == "shirt":
        z1 = R[:, 2].min() - 0.02 * scale
        z0 = q[:, 2].min() + 0.05 * scale
        for z in np.linspace(z1, z0, 7):
            w = q[(np.abs(q[:, 0]) < 0.012) & (np.abs(q[:, 2] - z) < 0.014)]
            if len(w) < 1:
                continue
            y = w[:, 1].min() - 0.0022
            a = np.arange(10) / 10 * 2 * np.pi
            part(
                np.r_[
                    [[0, y - 0.0012, z]],
                    np.c_[np.cos(a) * 0.0052 * scale, np.full(10, y), z + np.sin(a) * 0.0052 * scale],
                ],
                np.array([[0, 1 + (j + 1) % 10, 1 + j] for j in range(10)])[:, ::-1],
                1,
            )

    def box(c, ax, half):
        "a flat box; ax = right, up, out (unit rows), half = half sizes; faces point away from the centre"
        cs = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float)
        v = c + (cs * half) @ ax
        tri = []
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            for sgn in (-1, 1):
                a = [x for x in range(8) if cs[x, i] == sgn]
                a.sort(key=lambda x: np.arctan2(cs[x, j], cs[x, k]))
                tri += [[a[0], a[1], a[2]], [a[0], a[2], a[3]]]
        tri = np.array(tri)
        nrm = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
        flip = ((v[tri].mean(1) - c) * nrm).sum(1) < 0
        tri[flip] = tri[flip][:, ::-1]
        part(v, tri, 1)

    def front(x0, z0, w=0.012):
        "front surface point of the garment at (x0, z0), y towards the front"
        s_ = q[(np.abs(q[:, 0] - x0) < w * scale) & (np.abs(q[:, 2] - z0) < w * scale) & (q[:, 1] < q[:, 1].mean())]
        return None if len(s_) == 0 else np.array([x0, s_[:, 1].min() - 0.0025 * scale, z0])

    ax_front = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    zc = cen[2]
    if kind in ("combat_shirt", "field_jacket") or own in ("combat_shirt", "field_jacket"):
        for s_ in (-1, 1):  # chest pockets with flaps
            p_ = front(s_ * 0.085 * scale, zc - 0.17 * scale)
            if p_ is not None:
                box(p_, ax_front, [0.030 * scale, 0.032 * scale, 0.0035 * scale])
                p2 = front(s_ * 0.085 * scale, zc - 0.140 * scale)
                if p2 is not None:
                    box(p2 + [0, -0.001 * scale, 0], ax_front, [0.032 * scale, 0.010 * scale, 0.0045 * scale])
    if own == "vest":  # pouches across the front
        for x_ in (-0.070, 0.0, 0.070):
            p_ = front(x_ * scale, zc - 0.29 * scale)
            if p_ is not None:
                box(p_, ax_front, [0.028 * scale, 0.036 * scale, 0.010 * scale])
    if own == "cargo":  # thigh pockets
        ztop = q[:, 2].max()
        zc2 = ztop - 0.26 * scale
        for s_ in (-1, 1):
            sl_ = q[(np.abs(q[:, 2] - zc2) < 0.012 * scale) & (q[:, 0] * s_ > 0.04 * scale)]
            if len(sl_) < 4:
                continue
            xo = (sl_[:, 0] * s_).max()
            side = sl_[sl_[:, 0] * s_ > xo - 0.03 * scale]
            c_ = np.array([s_ * (xo + 0.004 * scale), side[:, 1].mean(), zc2])
            ax = np.array([[0, 1.0, 0], [0, 0, 1.0], [s_ * 1.0, 0, 0]])
            box(c_, ax, [0.040 * scale, 0.050 * scale, 0.0075 * scale])
            box(c_ + [s_ * 0.001 * scale, 0, 0.040 * scale], ax, [0.042 * scale, 0.012 * scale, 0.0095 * scale])
    return np.concatenate(V), np.concatenate(F), np.concatenate(U), np.concatenate(S), np.concatenate(src)


TOPO = {k: d[0]() for k, d in DEF.items()}
if __name__ == "__main__":
    for k, m in TOPO.items():
        print(k, m.B.shape[0], len(m.f), "loops", [len(l) for l in loops(m.f)])
