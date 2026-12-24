"""CMU BVH -> world-space delta rotations on the anatomical rig (numpy only)."""

import numpy as np, os
from scipy.spatial.transform import Rotation as R, Slerp

CM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # Y-up,+Z front -> Z-up,-Y front


def read_bvh(fn):
    L = open(fn).read().split("\n")
    names = []
    par = []
    off = []
    st = []
    i = 0
    end = False
    while not L[i].startswith("MOTION"):
        t = L[i].split()
        if t and t[0] in ("ROOT", "JOINT"):
            names.append(t[1])
            par.append(st[-1] if st else -1)
            cur = len(names) - 1
            off.append(None)
            st.append(cur)
        elif t and t[0] == "End":
            st.append(-2)
        elif t and t[0] == "OFFSET" and st[-1] != -2 and off[st[-1]] is None:
            off[st[-1]] = [float(x) for x in t[1:]]
        elif t and t[0] == "}":
            st.pop()
        i += 1
    n = int(L[i + 1].split()[1])
    D = np.array([[float(x) for x in l.split()] for l in L[i + 3 : i + 3 + n]])
    pos = D[:, :3]
    e = D[:, 3:].reshape(n, -1, 3)
    loc = [R.from_euler("ZYX", e[:, j], degrees=True) for j in range(len(names))]
    G = []
    P = []
    for j, p in enumerate(par):
        if p < 0:
            G.append(loc[j])
            P.append(pos + off[j])
        else:
            G.append(G[p] * loc[j])
            P.append(P[p] + G[p].apply(off[j]))
    return names, G, np.stack(P, 1)


def quatcont(q):
    q = q.copy()
    d = np.sign((q[1:] * q[:-1]).sum(-1))
    d[d == 0] = 1
    q[1:] *= np.cumprod(d, 0)[..., None]
    return q


def between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    return R.identity() if s < 1e-9 else R.from_rotvec(v / s * np.arctan2(s, a @ b))


MAP = {"Hips": "Hips", "Spine": "LowerBack", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Neck1", "Head": "Head"}
for s in ("Left", "Right"):
    for a, b in (
        ("Shoulder", "Shoulder"),
        ("Arm", "Arm"),
        ("ForeArm", "ForeArm"),
        ("Hand", "Hand"),
        ("UpLeg", "UpLeg"),
        ("Leg", "Leg"),
        ("Foot", "Foot"),
        ("ToeBase", "ToeBase"),
    ):
        MAP[s + a] = s + b


class Rig:
    def __init__(s, names, parents, heads):
        s.n = list(names)
        s.p = list(parents)
        s.h = np.array(heads, float)
        s.ix = {n: i for i, n in enumerate(s.n)}
        s.k = np.linalg.norm(s.h[s.ix["LeftLeg"]] - s.h[s.ix["LeftUpLeg"]]) / 0.393
        s.palm = {}
        for S, sg in (("Left", 1), ("Right", -1)):
            j = lambda a: s.h[s.ix[S + a]]
            n = np.cross(j("Index1") - j("Hand"), j("Pinky1") - j("Hand"))
            n /= np.linalg.norm(n)
            s.palm[S] = n * np.sign(n @ np.array([-sg * 0.3, 0, -1.0]))

    def fk(s, D, root):
        P = [None] * len(s.n)
        for j, p in enumerate(s.p):
            P[j] = root if p < 0 else P[p] + D[p].apply(s.h[j] - s.h[p])
        return np.stack(P, 1)


def twist_split(q, ax):
    "q = swing*twist, twist about ax (rest-space). returns twist angle"
    c = q.as_quat()
    v = c[:, :3] @ ax
    return 2 * np.arctan2(v, c[:, 3])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


CURL = {"relaxed": (0.22, 0.32, 0.2), "fist": (1.35, 1.65, 1.0), "open": (0.06, 0.10, 0.06)}


def retarget(rig, fn, t0, t1, fps=30, hands="relaxed", foot_lock=True, mirror=False):
    names, G, P = read_bvh(fn)
    I = {n: i for i, n in enumerate(names)}
    fr = np.clip(np.arange(t0 * 120, t1 * 120 + 0.5, 120 / fps).round().astype(int) + 1, 1, len(P) - 1)
    cv = R.from_matrix(CM)
    T0 = [g[0] for g in G]
    X = lambda n: cv * (G[I[n]][fr] * T0[I[n]].inv()) * cv.inv()
    PT = P[0] @ CM.T
    tdir = lambda a, b: PT[I[b]] - PT[I[a]]
    H = rig.h
    ix = rig.ix
    D = [None] * len(rig.n)
    A = {}
    for s, S in (("Left", 1), ("Right", -1)):
        for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot")):
            A[s + a] = between(H[ix[s + b]] - H[ix[s + a]], tdir(s + a, s + b))

        def frm(f, n):
            f = f / np.linalg.norm(f)
            n = n - (n @ f) * f
            n /= np.linalg.norm(n)
            return np.stack([f, n, np.cross(f, n)], 1)

        A[s + "Hand"] = R.from_matrix(
            frm(np.array([S, 0, 0.0]), np.array([0, 0.17, -1.0]))
            @ frm(H[ix[s + "Middle1"]] - H[ix[s + "Hand"]], rig.palm[s]).T
        )
        d = H[ix[s + "ToeBase"]] - H[ix[s + "Foot"]]
        A[s + "Foot"] = A[s + "ToeBase"] = R.from_rotvec([0, 0, -(np.arctan2(d[0], -d[1])) * 0.55])
    for n in rig.n:
        if n in MAP:
            D[ix[n]] = X(MAP[n]) * A[n] if n in A else X(MAP[n])
    hs = (H[ix["LeftUpLeg"]][2] - H[ix["LeftFoot"]][2]) / np.linalg.norm(
        P[0][I["LeftUpLeg"]] - P[0][I["LeftLeg"]]
    ).__add__(np.linalg.norm(P[0][I["LeftLeg"]] - P[0][I["LeftFoot"]]))
    root = P[fr, 0] @ CM.T * hs
    root[:, :2] -= root[0, :2]
    # shoulder girdle: add scapular elevation when the arm goes above ~45 deg
    for s, S in (("Left", 1), ("Right", -1)):
        u = H[ix[s + "ForeArm"]] - H[ix[s + "Arm"]]
        u /= np.linalg.norm(u)
        ch = D[ix["Spine2"]]
        rel = (ch.inv() * D[ix[s + "Arm"]]).apply(u)
        el = np.arccos(np.clip(-rel[:, 2], -1, 1))
        up = np.clip(el - np.deg2rad(40), 0, None) * 0.28
        ax = np.cross(np.array([S, 0, 0.0]), [0, 0, 1.0])
        base = ch.inv() * D[ix[s + "Shoulder"]]
        rv = base.as_rotvec() * 0.5
        D[ix[s + "Shoulder"]] = ch * R.from_rotvec(np.outer(up, ax) + rv)
        # elbow: hinge on ulna, pronation on radius
        f = H[ix[s + "Hand"]] - H[ix[s + "ForeArm"]]
        f /= np.linalg.norm(f)
        fr0 = D[ix[s + "Arm"]].inv() * D[ix[s + "ForeArm"]]
        tw = twist_split(fr0, f)
        D[ix[s + "ForeArm"]] = D[ix[s + "Arm"]] * fr0 * R.from_rotvec(np.outer(-tw, f))
        q = D[ix[s + "ForeArm"]].inv() * D[ix[s + "Hand"]]
        th = np.unwrap(wrap(twist_split(q, f)))
        c = np.median(th)
        lim = np.deg2rad(100)
        D[ix[s + "ForeArmRoll"]] = D[ix[s + "ForeArm"]] * R.from_rotvec(
            np.outer(np.clip(th - round(c / 2 / np.pi) * 2 * np.pi, -lim, lim), f)
        )
        h = D[ix[s + "Hand"]]
        nrm = rig.palm[s]
        tt = H[ix[s + "Pinky1"]] - H[ix[s + "Index1"]]
        tt = tt / np.linalg.norm(tt)
        for F in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            pr = h
            for k in (1, 2, 3):
                j = ix[f"{s}{F}{k}"]
                d = H[ix[f"{s}{F}{min(k + 1, 3)}"]] - H[ix[f"{s}{F}{min(k, 2)}"]]
                d /= np.linalg.norm(d)
                a = CURL[hands][k - 1] * (1 if F != "Thumb" else (0.35, 0.45, 0.6)[k - 1])
                if F == "Thumb":
                    ax = np.cross(d, tt * 0.8 + nrm * 0.6)
                else:
                    ax = np.cross(H[ix[f"{s}{F}2"]] - H[ix[f"{s}{F}1"]], nrm)
                if hands == "relaxed" and F != "Thumb":
                    a *= {"Index": 0.8, "Middle": 1, "Ring": 1.12, "Pinky": 1.2}[F]
                pr = pr * R.from_rotvec(ax / np.linalg.norm(ax) * a)
                D[j] = pr
    return D, root, hs


def ik_leg(rig, D, root, s, target, w=None):
    "analytic two-bone IK in the leg's current plane; target: ankle positions"
    ix = rig.ix
    h, k, a = (ix[s + x] for x in ("UpLeg", "Leg", "Foot"))
    P = rig.fk(D, root)
    l1 = np.linalg.norm(rig.h[k] - rig.h[h])
    l2 = np.linalg.norm(rig.h[a] - rig.h[k])
    hp, kp, ap = P[:, h], P[:, k], P[:, a]
    t = target - hp
    d = np.linalg.norm(t, axis=1)
    dm = np.minimum(d, (l1 + l2) * 0.9985)
    t = t / d[:, None] * dm[:, None]
    n = np.cross(kp - hp, ap - kp)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    lat = D[ix["Hips"]].apply(np.array([1.0, 0, 0]))
    n = np.where(nn > 0.012 * l1 * l2 / 0.16, n / np.maximum(nn, 1e-9), lat)
    n = np.where((n * lat).sum(1, keepdims=True) < 0, -n, n)
    n = n - (n * t).sum(1, keepdims=True) * t / dm[:, None] ** 2
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    c = np.clip((l1 * l1 + dm * dm - l2 * l2) / (2 * l1 * dm), -1, 1)
    al = np.arccos(c)
    td = t / dm[:, None]
    best = None
    for sg in (1, -1):
        u = R.from_rotvec(n * (sg * al)[:, None]).apply(td) * l1
        fw = (u * np.cross(n, td)).sum(1)  # knee bends towards local front
        front = D[ix["Hips"]].apply(np.array([0, -1.0, 0]))
        sc = (u * front).sum(1)
        best = (u, sc) if best is None else (np.where((sc > best[1])[:, None], u, best[0]), None)
    kn = hp + best[0]

    def rot(q, old, new):
        o = old / np.linalg.norm(old, axis=1, keepdims=True)
        m = new / np.linalg.norm(new, axis=1, keepdims=True)
        v = np.cross(o, m)
        si = np.linalg.norm(v, axis=1)
        an = np.arctan2(si, (o * m).sum(1))
        return R.from_rotvec(v / np.maximum(si, 1e-9)[:, None] * an[:, None]) * q

    D[h] = rot(D[h], kp - hp, kn - hp)
    D[k] = rot(D[k], ap - kp, hp + t - kn)
    return D


def feet_fix(rig, D, root, lock=True, fps=30):
    from scipy.ndimage import gaussian_filter1d

    ix = rig.ix
    P = rig.fk(D, root)
    sole = {}
    pts = {}
    for s in ("Left", "Right"):
        F, T = ix[s + "Foot"], ix[s + "ToeBase"]
        hf, ht = rig.h[F], rig.h[T]
        heel = np.array([hf[0], hf[1] + 0.045 * rig.k, 0]) - hf
        ball = np.array([ht[0], ht[1], 0]) - hf
        tip = np.array([ht[0], ht[1] - 0.055 * rig.k, 0.004]) - ht
        a = P[:, F] + D[F].apply(heel)
        b = P[:, F] + D[F].apply(ball)
        c = P[:, T] + D[T].apply(tip)
        pts[s] = np.stack([a, b, c], 1)
    low = np.minimum(pts["Left"][:, :2, 2].min(1), pts["Right"][:, :2, 2].min(1))
    g = np.percentile(low, 12)
    root = root.copy()
    root[:, 2] -= g
    for s in pts:
        pts[s][:, :, 2] -= g
    tar = {}
    for s in ("Left", "Right"):
        F = ix[s + "Foot"]
        an = P[:, F] - np.array([0, 0, g])
        p = pts[s]
        z = np.minimum(p[:, 0, 2], p[:, 1, 2])
        t = an.copy()
        if lock:
            ref = p[:, 1]
            v = np.linalg.norm(np.gradient(ref, axis=0), axis=1) * fps
            con = (ref[:, 2] < 0.045 * rig.k) & (v < 0.45 * rig.k)
            corr = np.zeros_like(an)
            ww = np.zeros(len(an))
            i = 0
            while i < len(con):
                if con[i]:
                    j = i
                    while j + 1 < len(con) and con[j + 1]:
                        j += 1
                    if j - i >= 2:
                        m = ref[i : j + 1].mean(0)
                        corr[i : j + 1, :2] = (m - ref[i : j + 1])[:, :2]
                        corr[i : j + 1, 2] = -np.clip(
                            np.minimum(p[i : j + 1, 0, 2], p[i : j + 1, 1, 2]), None, 0.03 * rig.k
                        )
                        for k in range(1, 5):
                            for q, src in ((i - k, i), (j + k, j)):
                                if 0 <= q < len(con) and not con[q]:
                                    w = (1 - k / 5) ** 1
                                    corr[q] += corr[src] * w
                    i = j + 1
                else:
                    i += 1
            t = t + gaussian_filter1d(corr, 0.7, axis=0)
        pen = np.maximum(0, -(z + (t - an)[:, 2]))
        t[:, 2] += pen
        tar[s] = t
    # lower the pelvis slightly when a leg would over-extend
    L = np.linalg.norm(rig.h[ix["LeftLeg"]] - rig.h[ix["LeftUpLeg"]]) + np.linalg.norm(
        rig.h[ix["LeftFoot"]] - rig.h[ix["LeftLeg"]]
    )
    dz = np.zeros(len(root))
    for s in tar:
        hp = rig.fk(D, root)[:, ix[s + "UpLeg"]]
        h = tar[s] - hp
        r = np.sqrt(np.maximum((L * 0.996) ** 2 - (h[:, :2] ** 2).sum(1), 0.01))
        dz = np.maximum(dz, -h[:, 2] - r)
    dz = np.clip(dz, 0, 0.05 * rig.k)
    root[:, 2] -= gaussian_filter1d(dz, 1.2)
    for s in tar:
        D = ik_leg(rig, D, root, s, tar[s])
        T = ix[s + "ToeBase"]
        F = ix[s + "Foot"]
        P2 = rig.fk(D, root)
        tip = np.array([0, -0.055 * rig.k, -rig.h[T][2] + 0.004])
        z = (P2[:, T] + D[T].apply(tip))[:, 2]
        an = np.arcsin(np.clip(np.maximum(-z, 0) / (0.055 * rig.k), 0, 0.9))
        D[T] = R.from_rotvec(D[F].apply(np.array([1.0, 0, 0])) * (-an)[:, None]) * D[T]
    return D, root
