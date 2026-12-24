"""Reshape the scanned adult male anatomy towards female and child form, in the scan's own rest pose (metres, Z up, front -Y).
Smooth displacement fields act on bones, muscles and tendons alike, so attachments stay together. A reconstruction from described traits, not a scan."""

import numpy as np, pickle, os, mh, garments as G
from scipy.spatial import cKDTree
from scipy.sparse import eye

R = pickle.load(open(os.environ.get("RIGGED", mh.work("rigged.pkl")), "rb"))
P = {p["name"]: p for p in R["parts"]}
V_ = lambda n: P[n]["v"].astype(float)
st = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
ga = lambda d, s: np.exp(-((d / s) ** 2))
HD = np.array(R["heads"])
J = {n: HD[i] for i, n in enumerate(R["names"])}
HIP = V_("left hip bone")
SAC = V_("sacrum")
FR = V_("frontal bone")
MA = V_("mandible")
TE = V_("left temporal bone")
ZH = J["LeftUpLeg"][2]
sym = HIP[HIP[:, 0] < 0.012]
sym = sym[sym[:, 1] < -0.10]
ZS = sym[:, 2].min()
ZI = HIP[:, 2].min()
f = FR[np.abs(FR[:, 0]) < 0.02]
GL = f[(f[:, 2] < 1.575)][:, 1].min()
GZ = f[f[:, 1] < GL + 0.001][:, 2].mean()
m = TE[TE[:, 1] > -0.085]
MT = m[m[:, 2].argmin()]
EYE = np.array([0.0279, -0.1589, 1.5409])
CH = MA[:, 2].min()
S0 = np.array([-0.121, 0.793])
RD = np.array([0.060, -0.019]) / np.hypot(0.060, 0.019)
RL = 0.063  # ischiopubic ramus: start under the symphysis, direction in (y,z), length


def subpubic(hipL):
    "true subpubic angle: medial edges of both rami, seen square to the plane they lie in"
    X = []
    T = []
    q = hipL[hipL[:, 2] < 0.835]
    for t in np.linspace(0.06, 0.95, 9):
        w = q[np.abs((q[:, 1:] - S0) @ RD - t * RL) < 0.004]
        w = w[w[:, 2] < S0[1] + t * RL * RD[1] + 0.022]
        if len(w):
            X.append(w[:, 0].min())
            T.append(t * RL)
    return 2 * np.degrees(np.arctan(np.polyfit(T, X, 1)[0]))


FEM = dict(
    isch=0.0185,
    ili=0.10,
    flare=0.045,
    sac=0.006,
    sacback=0.006,
    brow=0.0055,
    fore=0.0045,
    jaw=0.12,
    chin=0.24,
    mast=0.007,
    orb=0.13,
    zyg=0.0032,
    nose=0.0035,
    vault=0.0,
    arch=0.05,
    waist=0.13,
    thin=(0.36, 0.10),
)
KID = dict(
    isch=0.0,
    ili=0.03,
    flare=-0.03,
    sac=0.0,
    sacback=0.0,
    brow=0.0065,
    fore=0.0085,
    jaw=0.15,
    chin=0.12,
    mast=0.012,
    orb=0.24,
    zyg=0.0025,
    nose=0.0085,
    vault=0.045,
    arch=0.07,
    waist=0.0,
    thin=(0.26, 0.18),
)


def fields(v, W, p, face=1.0):
    ix = mh.IX
    v = v.copy()
    h = W[:, ix["Hips"]]
    tor = W[:, [ix[n] for n in ("Hips", "Spine", "Spine1")]].sum(1)
    hd = st((W[:, ix["Head"]] - 0.25) / 0.6)
    x, y, z = v.T
    s = np.sign(x)
    a = np.abs(x)
    D = np.zeros_like(v)
    # --- pelvis
    u = ((y - S0[0]) * RD[0] + (z - S0[1]) * RD[1]) / RL
    D[:, 0] += (
        s
        * h
        * p["isch"]
        * np.clip(u + 0.04, 0, 1)
        * st((0.832 - z) / 0.028)
        * (1 - 0.62 * st((a - 0.040) / 0.035))
        * (1 - st((u - 1.25) / 0.5))
        * st(a / 0.004)
    )
    D[:, 2] -= tor * p["ili"] * np.clip(z - ZH - 0.02, 0, 0.10) * (1 - st((z - 0.985) / 0.115))
    D[:, 0] += x * h * p["flare"] * st((z - 0.90) / 0.08) * st((a - 0.055) / 0.03)
    D[:, 0] += (
        s
        * h
        * p["sac"]
        * np.minimum(a / 0.058, 1)
        * (1 - st((a - 0.062) / 0.065))
        * st((z - 0.835) / 0.04)
        * st((y + 0.085) / 0.03)
    )
    D[:, 1] += h * p["sacback"] * st((0.885 - z) / 0.07) * (1 - st((a - 0.05) / 0.03)) * st((y + 0.075) / 0.03)
    D[:, 0] -= tor * x * p["waist"] * ga(z - 1.035, 0.055) * st((a - 0.045) / 0.04)
    # --- skull (lower-face height first, then local traits)
    fr = st((-0.070 - y) / 0.035)
    D[:, 2] += hd * fr * (1 - face) * np.clip(EYE[2] - 0.006 - z, 0, 0.12)
    D[:, 1] += hd * p["brow"] * ga(z - GZ - 0.002, 0.011) * ga(a, 0.042) * st((GL + 0.022 - y) / 0.012)
    D[:, 1] -= hd * p["fore"] * ga(z - 1.603, 0.022) * ga(a, 0.045) * st((-0.115 - y) / 0.03)
    j = st((1.502 - z) / 0.035) * st((-0.090 - y) / 0.02)
    D[:, 0] -= hd * x * p["jaw"] * j
    D[:, 0] -= hd * x * p["chin"] * ga(z - CH - 0.006, 0.014) * st((-0.145 - y) / 0.02)
    D[:, 2] += hd * ga(np.hypot(a - MT[0], np.hypot(y - MT[1], z - MT[2])), 0.014) * p["mast"]
    D[:, 0] -= hd * s * 0.4 * p["mast"] * ga(np.hypot(a - MT[0], np.hypot(y - MT[1], z - MT[2])), 0.014)
    dx, dz = a - 0.031, z - EYE[2]
    r = np.hypot(dx, dz)
    k = hd * p["orb"] * ga(r - 0.018, 0.012) * st((-0.130 - y) / 0.02) * np.minimum(r / 0.012, 1)
    D[:, 0] += s * k * dx
    D[:, 2] += k * dz
    D[:, 0] -= hd * s * p["zyg"] * st((a - 0.040) / 0.015) * ga(z - 1.525, 0.018) * st((-0.105 - y) / 0.02)
    D[:, 1] += hd * p["nose"] * st((-0.176 - y) / 0.022) * ga(z - 1.512, 0.020) * ga(a, 0.022)
    D[:, 0] -= hd * x * p["nose"] * 22 * st((-0.170 - y) / 0.015) * ga(z - 1.512, 0.018) * ga(a, 0.022)
    D[:, 0] += hd * x * p["vault"] * st((z - 1.565) / 0.03)
    D[:, 0] -= hd * x * p["arch"] * ga(z - 1.486, 0.020) * st((-0.130 - y) / 0.02) * (1 - j)
    return v + D


_B = np.concatenate([q["v"][::2] for q in R["parts"] if q["kind"] == "bone"])
_KB = cKDTree(_B)


def thin(v, f, W, mus, p):
    "lighter musculature: soft tissue moves part of the way towards the nearest bone"
    ix = mh.IX
    up = W[:, [i for n, i in ix.items() if any(k in n for k in ("Shoulder", "Arm", "Hand", "Spine2", "Neck"))]].sum(1)
    k = p["thin"][0] * up + p["thin"][1] * (1 - up)
    k *= 1 - W[:, ix["Head"]]
    d, i = _KB.query(v, k=4, workers=2)
    t = _B[i].mean(1) - v
    D = t * (k * mus)[:, None]
    n = np.linalg.norm(D, axis=1, keepdims=True)
    D *= np.minimum(1, p.get("cap", 0.0095) / np.maximum(n, 1e-9))
    u, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
    inv = inv.ravel()
    c = np.bincount(inv)
    Du = np.stack([np.bincount(inv, D[:, q]) / c for q in range(3)], 1)
    A = G.adj(inv[f], len(u))
    for _ in range(10):
        Du = 0.4 * Du + 0.6 * (A @ Du)
    return v + Du[inv] * np.maximum(mus, 0.0)[:, None]


_L = [q for q in R["parts"] if q["kind"] in ("bone", "tooth", "cartilage")]
_KL = cKDTree(np.concatenate([q["v"] for q in _L]))
_I = np.concatenate([np.full(len(q["v"]), k) for k, q in enumerate(_L)])


def labels(v, f):
    "name of the bone each face belongs to (per connected piece)"
    import trimesh

    u, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
    ff = inv.ravel()[f]
    cc = trimesh.graph.connected_components(np.r_[ff[:, [0, 1]], ff[:, [1, 2]]], nodes=np.arange(len(u)))
    lab = _I[_KL.query(u)[1]]
    out = np.zeros(len(u), int)
    for c in cc:
        out[c] = np.bincount(lab[c]).argmax()
    return np.array([q["name"] for q in _L])[out[ff[:, 0]]]


def plates():
    "(bone, end, distance of the growth plate from that end in m); end: +1 proximal, -1 distal"
    L = []
    for s in ("left", "right"):
        L += [
            (f"{s} femur", -1, 0.027),
            (f"{s} tibia", 1, 0.018),
            (f"{s} tibia", -1, 0.017),
            (f"{s} fibula", 1, 0.020),
            (f"{s} fibula", -1, 0.021),
            (f"{s} humerus", 1, 0.040),
            (f"{s} humerus", -1, 0.017),
            (f"{s} radius", 1, 0.009),
            (f"{s} radius", -1, 0.014),
            (f"{s} ulna", -1, 0.013),
        ]
        for i, o in enumerate(("first", "second", "third", "fourth", "fifth")):
            L += [
                (f"{s} {o} metacarpal bone", 1 if i == 0 else -1, 0.0085),
                (f"{s} {o} metatarsal bone", 1 if i == 0 else -1, 0.0095),
            ]
        for g in ("thumb", "index finger", "middle finger", "ring finger", "little finger"):
            L += [(f"{q} phalanx of {s} {g}", 1, 0.0042) for q in ("proximal", "middle", "distal")]
    return [q for q in L if q[0] in P]


def grow_plates(v, f, W, C, M):
    "cut two planes across every long bone end and colour the slab between them as cartilage"
    lab = labels(v, f)
    keep = ~np.array(
        ["second molar" in n or ("second" in n and "molar tooth" in n and "premolar" not in n) for n in lab]
    )
    todo = {}
    for n, e, d in plates():
        todo.setdefault(n, []).append((e, d))
    V = []
    F = []
    WW = []
    CC = []
    MM = []
    o = 0

    def emit(a, b, w, c, m):
        nonlocal o
        V.append(a)
        F.append(b + o)
        WW.append(w)
        CC.append(c)
        MM.append(m)
        o += len(a)

    rest = keep & ~np.isin(lab, list(todo))
    u, i = np.unique(f[rest], return_inverse=True)
    emit(v[u], i.reshape(-1, 3), W[u], C[u], M[rest])
    n_ = 0
    for name, cuts in todo.items():
        q = lab == name
        if not q.any():
            print("no mesh for", name)
            continue
        u, i = np.unique(f[q], return_inverse=True)
        p = v[u]
        c = p - p.mean(0)
        ax = np.linalg.svd(c, full_matrices=False)[2][0]
        ax = ax * np.sign(ax[2] or 1)
        t = c @ ax
        m = G.M(eye(len(u)).tocsr(), i.reshape(-1, 3), np.zeros((len(u), 2)), {"t": t})
        pieces = [(m, 0)]
        hw = 0.0025
        for e, d in cuts:
            pl = (t.max() - d) if e > 0 else (t.min() + d)
            w = hw * (0.75 if d < 0.012 else 1.15)
            new = []
            for g, k in pieces:
                if k:
                    new.append((g, k))
                    continue
                for lo, hi, kk in ((None, pl - w, 0), (pl - w, pl + w, 1), (pl + w, None, 0)):
                    r = g
                    if lo is not None and len(r.f):
                        r = G.clip(r, lo - r.F["t"]) if (r.F["t"] > lo).any() else None
                    if r is not None and hi is not None:
                        r = G.clip(r, r.F["t"] - hi) if (r.F["t"] < hi).any() else None
                    if r is not None and len(r.f):
                        new.append((r, kk))
            pieces = new
            n_ += 1
        for g, k in pieces:
            c_ = g.B @ C[u]
            if k:
                c_ = np.tile([0.30, 0.52, 0.66], (len(c_), 1))
            emit(g.B @ v[u], g.f, g.B @ W[u], c_, np.full(len(g.f), "Cartilage" if k else "Bone", object))
    print("  growth plates", n_, "second molars removed", int((~keep).sum()), "faces")
    return np.concatenate(V), np.concatenate(F), np.concatenate(WW), np.concatenate(CC), np.concatenate(MM).astype(str)


FACE_H = dict(
    man=1.0, woman=0.95, girl=0.84, boy=0.85
)  # lower-face height; kept close to the outer skin so the chin still fits inside it


def face_ratio(c):
    return FACE_H[c]


def reshape(c, kind, v, f, W, C, M):
    if c == "man":
        return v, f, W, C, M
    p = FEM if c == "woman" else KID
    fr = face_ratio(c)
    if c != "woman" and kind == "skeleton":
        v, f, W, C, M = grow_plates(v, f, W, C, M)
    v = fields(v, W, p, fr)
    if kind == "muscles":
        mus = np.zeros(len(v))
        mus[np.unique(f[np.isin(M, ["Muscle", "Tendon"])])] = 1
        v = thin(v, f, W, mus, p)
    return v, f, W, C, M


if __name__ == "__main__":
    print(
        "landmarks: symphysis bottom",
        ZS.round(3),
        "ischium",
        ZI.round(3),
        "hip",
        ZH.round(3),
        "glabella",
        GL.round(3),
        GZ.round(3),
        "mastoid",
        MT.round(3),
    )
    w = lambda n: P[n]["w"].astype(float)
    reo = [R["names"].index(n) for n in mh.ORDER]
    for nm, p in (("male", None), ("female", FEM), ("child", KID)):
        g = lambda n: V_(n) if p is None else fields(V_(n), w(n)[:, reo], p, 1.0)
        h, s, m = g("left hip bone"), g("sacrum"), g("mandible")
        print(
            nm,
            "subpubic",
            round(subpubic(h), 1),
            "pelvis height mm",
            round(np.ptp(h[:, 2]) * 1000),
            "iliac breadth",
            round(2000 * h[:, 0].max()),
            "intertuberous",
            round(2000 * h[h[:, 2] < h[:, 2].min() + 0.02][:, 0].min()),
            "sacrum w/h",
            round(np.ptp(s[:, 0]) / np.ptp(s[:, 2]), 2),
            "gonial width",
            round(2000 * np.abs(m[np.abs(m[:, 2] - 1.476) < 0.005][:, 0]).max()),
            "chin width",
            round(2000 * np.abs(m[np.abs(m[:, 2] - 1.454) < 0.004][:, 0]).max()),
            "mm; ischium-femur gap",
            round(1000 * cKDTree(V_("left femur")).query(h[h[:, 2] < 0.80])[0].min(), 1),
        )
    for c in mh.CHAR:
        print(c, "face ratio", round(face_ratio(c), 3))
