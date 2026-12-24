"""Keyframed full-body IK for gestures and the car scenes. Frames: X = character's left, -Y = front, Z up."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import PchipInterpolator
from retarget import between, twist_split, wrap

FN = ("Thumb", "Index", "Middle", "Ring", "Pinky")
HANDS = dict(
    relaxed=(0.25, 0.25, 0.35, 0.42, 0.5),
    open=(0.05, 0.02, 0.02, 0.02, 0.04),
    fist=(0.75, 1.0, 1.0, 1.0, 1.0),
    point=(0.7, 0.0, 1.0, 1.0, 1.0),
    thumb=(-0.35, 1.0, 1.0, 1.0, 1.0),
    peace=(0.8, 0, 0, 1.0, 1.0),
    ok=(0.55, 0.52, 0.08, 0.04, 0.02),
    grab=(0.4, 0.62, 0.62, 0.62, 0.66),
    flat=(0.1, 0, 0, 0, 0),
    wheel=(0.55, 0.78, 0.78, 0.78, 0.8),
)


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def frame(a, b):
    a = unit(a)
    b = b - (b * a).sum(-1, keepdims=True) * a
    b = unit(b)
    return np.stack([a, b, np.cross(a, b)], -1)


def E(ypr):
    y, p, r = np.radians(np.asarray(ypr, float)).T
    return (
        R.from_rotvec(np.outer(y, [0, 0, 1.0]))
        * R.from_rotvec(np.outer(p, [1.0, 0, 0]))
        * R.from_rotvec(np.outer(r, [0, 1.0, 0]))
    )  # pitch + = lean forward


class Track:
    def __init__(s, T, fps=30):
        s.n = int(round(T * fps)) + 1
        s.t = np.arange(s.n) / fps
        s.K = {}

    def key(s, t, **k):
        for a, v in k.items():
            s.K.setdefault(a, {})[t] = np.asarray(HANDS[v] if isinstance(v, str) else v, float)
        return s

    def get(s, a, d=None):
        if a not in s.K:
            return None if d is None else np.tile(np.asarray(d, float), (s.n, 1))
        ts = sorted(s.K[a])
        V = np.array([s.K[a][t] for t in ts])
        if len(ts) == 1:
            return np.tile(V[0], (s.n, 1))
        return PchipInterpolator(ts, V, axis=0)(np.clip(s.t, ts[0], ts[-1]))


def two_bone(a, t, l1, l2, pole):
    d = t - a
    L = np.linalg.norm(d, axis=1)
    Lc = np.clip(L, abs(l1 - l2) * 1.02 + 0.01, (l1 + l2) * 0.9985)
    u = unit(d)
    c = np.clip((l1 * l1 + Lc**2 - l2 * l2) / (2 * l1 * Lc), -1, 1)
    p = pole - (pole * u).sum(1, keepdims=True) * u
    p = unit(p)
    j = a + u * (l1 * c)[:, None] + p * (l1 * np.sqrt(1 - c * c))[:, None]
    return j, a + u * Lc[:, None]


class Solver:
    def __init__(s, rig):
        s.r = rig
        H, ix = rig.h, rig.ix
        s.leg = H[ix["LeftUpLeg"]][2] - H[ix["LeftFoot"]][2]
        s.arm = np.linalg.norm(H[ix["LeftForeArm"]] - H[ix["LeftArm"]]) + np.linalg.norm(
            H[ix["LeftHand"]] - H[ix["LeftForeArm"]]
        )
        s.k = rig.k
        s.hip = H[ix["Hips"]][2]
        s.stand = dict(
            LFt=np.array([0.085 * s.k * 1.05, H[ix["LeftFoot"]][1] + 0.0, H[ix["LeftFoot"]][2]]),
            RFt=np.array([-0.085 * s.k * 1.05, H[ix["LeftFoot"]][1], H[ix["LeftFoot"]][2]]),
            pel=np.array([0, H[ix["LeftFoot"]][1] + 0.012 * s.k, s.hip - 0.012 * s.k]),
        )

    def solve(s, T, abs_=False):
        "abs_: pelvis, hands and feet in metres of the scene; otherwise hands are offsets from the shoulder in arm lengths"
        r = s.r
        H, ix = r.h, r.ix
        n = T.n
        D = [None] * len(r.n)
        J = lambda a: ix[a]
        one = np.ones((n, 1))
        pel = T.get("pel", s.stand["pel"] if abs_ else [0, 0, 0])
        pel = pel if abs_ else s.stand["pel"] + pel * s.leg
        Rp = E(T.get("prot", [0, 0, 0]))
        ch = T.get("chest", [0, 0, 0])
        D[0] = Rp
        c = E(ch / 3)
        D[J("Spine")] = Rp * c
        D[J("Spine1")] = D[J("Spine")] * c
        D[J("Spine2")] = D[J("Spine1")] * c
        S2 = D[J("Spine2")]
        hd = T.get("head", [0, 0, 0])
        h2 = E(hd / 2)
        look = T.get("look")

        def fk():
            P = [None] * len(r.n)
            for j, p in enumerate(r.p):
                if p < 0:
                    P[j] = pel
                elif P[p] is not None and D[p] is not None:
                    P[j] = P[p] + D[p].apply(H[j] - H[p])
            return P

        P = fk()
        if look is not None:
            w = np.clip(T.get("lookw", [1.0]), 0, 1)
            v = look - (P[J("Neck")] + [0, 0, 0.12 * s.k])
            v = S2.inv().apply(unit(v))
            yw = np.clip(np.arctan2(v[:, 0], -v[:, 1]), -1.25, 1.25)
            pt = np.clip(-np.arcsin(np.clip(v[:, 2], -1, 1)), -0.7, 0.8)
            h2 = E(np.degrees(np.c_[yw, pt, 0 * yw] * w) / 2 + hd / 2)
        D[J("Neck")] = S2 * h2
        D[J("Head")] = D[J("Neck")] * h2
        for S, sg, Q in (("Left", 1, "L"), ("Right", -1, "R")):
            # ---- arm
            u0 = H[J(S + "ForeArm")] - H[J(S + "Arm")]
            f0 = H[J(S + "Hand")] - H[J(S + "ForeArm")]
            l1, l2 = np.linalg.norm(u0), np.linalg.norm(f0)
            n0 = np.cross(u0, f0)
            sh = T.get(Q + "S", [0, 0])
            D[J(S + "Shoulder")] = S2 * E(np.c_[sh[:, 1] * 0 - sg * sh[:, 1], 0 * sh[:, 0], -sg * sh[:, 0]])
            P = fk()
            a = P[J(S + "Arm")]
            t = T.get(Q + "H", None if abs_ else [sg * 0.16, -0.10, -0.93])
            if t is None:
                t = a + S2.apply(np.tile([sg * 0.16, -0.10, -0.93], (n, 1))) * s.arm
            elif not abs_:
                t = (
                    a
                    + E(
                        np.c_[
                            T.get("prot", [0, 0, 0])[:, :1]
                            + T.get("chest", [0, 0, 0])[:, :1] * T.get(Q + "follow", [1.0]),
                            0 * one,
                            0 * one,
                        ]
                    ).apply(t)
                    * s.arm
                )
            # automatic scapula lift for high targets
            v = S2.inv().apply(t - a)
            el = np.arccos(np.clip(-unit(v)[:, 2], -1, 1))
            up = np.clip(el - np.radians(70), 0, None) * 0.30
            D[J(S + "Shoulder")] = D[J(S + "Shoulder")] * R.from_rotvec(
                np.outer(up, np.cross([sg, 0, 0.0], [0, 0, 1.0]))
            )
            P = fk()
            a = P[J(S + "Arm")]
            pole = T.get(Q + "E", [sg * 0.45, 0.75, -0.55])
            pole = S2.apply(pole) if not abs_ else S2.apply(pole)
            e, t = two_bone(a, t, l1, l2, pole)
            ud, fd = e - a, t - e
            nn = np.cross(ud, fd)
            bad = np.linalg.norm(nn, axis=1) < 1e-4
            nn[bad] = np.cross(ud[bad], -pole[bad])
            D[J(S + "Arm")] = R.from_matrix(frame(ud, nn) @ frame(u0, n0).T)
            D[J(S + "ForeArm")] = R.from_matrix(frame(fd, nn) @ frame(f0, n0).T)
            fh = H[J(S + "Middle1")] - H[J(S + "Hand")]
            pn = r.palm[S]
            fdir = T.get(Q + "f")
            pal = T.get(Q + "p")
            base = D[J(S + "ForeArm")]
            if fdir is None:
                hr = base * R.from_rotvec(unit(f0) * 0)
            else:
                yw = E(np.c_[T.get("prot", [0, 0, 0])[:, :1] * (0 if abs_ else 1), 0 * one, 0 * one])
                hr = R.from_matrix(frame(yw.apply(fdir), yw.apply(pal)) @ frame(fh, pn).T)
                w = T.get(Q + "w", [1.0])[:, 0]
                q = base.inv() * hr
                hr = base * R.from_rotvec(q.as_rotvec() * np.clip(w, 0, 1)[:, None])
            q = base.inv() * hr
            ax = unit(f0)
            tw = np.clip(wrap(twist_split(q, ax)), -1.9, 1.9)
            D[J(S + "ForeArmRoll")] = base * R.from_rotvec(np.outer(tw * 0.8, ax))
            q = D[J(S + "ForeArmRoll")].inv() * hr
            rv = q.as_rotvec()
            m = np.linalg.norm(rv, axis=1, keepdims=True)
            D[J(S + "Hand")] = D[J(S + "ForeArmRoll")] * R.from_rotvec(rv * np.minimum(1, 1.25 / np.maximum(m, 1e-6)))
            cu = T.get(Q + "F", HANDS["relaxed"])
            sp = T.get(Q + "spread", [0.0])
            tt = unit(H[J(S + "Pinky1")] - H[J(S + "Index1")])
            for fi, F in enumerate(FN):
                pr = D[J(S + "Hand")]
                for k in (1, 2, 3):
                    j = J(f"{S}{F}{k}")
                    d = unit(H[J(f"{S}{F}{min(k + 1, 3)}")] - H[J(f"{S}{F}{min(k, 2)}")])
                    c_ = cu[:, fi]
                    if F == "Thumb":
                        axx = np.cross(d, tt * 0.8 + pn * 0.6)
                        an = c_ * (0.45, 0.7, 0.9)[k - 1]
                    else:
                        axx = np.cross(H[J(f"{S}{F}2")] - H[J(f"{S}{F}1")], pn)
                        an = c_ * (1.35, 1.65, 1.0)[k - 1]
                    q = R.from_rotvec(np.outer(an, unit(axx)))
                    if k == 1 and F != "Thumb":
                        q = R.from_rotvec(np.outer(sp[:, 0] * (-1.5, -0.5, 0.5, 1.5)[fi - 1] * 0.14 * 1, pn) * sg) * q
                    pr = pr * q
                    D[j] = pr
            # ---- leg
            P = fk()
            a = P[J(S + "UpLeg")]
            t = (
                T.get(Q + "Ft", s.stand[Q + "Ft"])
                if abs_ or Q + "Ft" not in T.K
                else s.stand[Q + "Ft"] + T.get(Q + "Ft") * s.leg
            )
            u0 = H[J(S + "Leg")] - H[J(S + "UpLeg")]
            f0 = H[J(S + "Foot")] - H[J(S + "Leg")]
            fr = T.get(Q + "Fr", [sg * 8, 0, 0])
            Rf = E(fr * [1, 1, 1])
            if not abs_:
                Rf = E(np.c_[0 * one, 0 * one, 0 * one]) * Rf
            pole = T.get(Q + "K")
            fwd = unit(
                Rp.apply(np.array([sg * 0.08, -1.0, 0.0])) + 0.8 * E(fr * [1, 0, 0]).apply(np.array([0, -1.0, 0]))
            )
            pole = fwd if pole is None else pole
            kn, t = two_bone(a, t, np.linalg.norm(u0), np.linalg.norm(f0), pole)
            lat = np.cross(kn - a, pole) * 1.0
            lat = (
                np.where((lat * Rp.apply(np.array([1.0, 0, 0]))).sum(1, keepdims=True) < 0, -lat, lat)
                if T.get(Q + "K") is None
                else lat * np.sign((np.cross(kn - a, pole) * 1).sum(1, keepdims=True) * 0 + 1)
            )
            lat = np.cross(pole, kn - a)
            lat = np.where(np.linalg.norm(lat, axis=1, keepdims=True) < 1e-5, Rp.apply(np.array([1.0, 0, 0])), lat)
            X = np.array([1.0, 0, 0])
            x0 = np.cross(np.array([0, -1.0, 0]), u0)
            D[J(S + "UpLeg")] = R.from_matrix(frame(kn - a, lat) @ frame(u0, x0).T)
            x1 = np.cross(np.array([0, -1.0, 0]), f0)
            D[J(S + "Leg")] = R.from_matrix(frame(t - kn, lat) @ frame(f0, x1).T)
            restyaw = np.degrees(
                np.arctan2((H[J(S + "ToeBase")] - H[J(S + "Foot")])[0], -(H[J(S + "ToeBase")] - H[J(S + "Foot")])[1])
            )
            D[J(S + "Foot")] = Rf * E(np.array([[-restyaw, 0, 0]]))
            tb = T.get(Q + "T", [0.0])
            D[J(S + "ToeBase")] = D[J(S + "Foot")] * R.from_rotvec(np.outer(-np.radians(tb[:, 0]), X))
        return D, pel.copy()


def breathe(T, amp=1.0):
    t = T.t
    b = np.sin(2 * np.pi * t / 3.3)
    ch = T.get("chest", [0, 0, 0])
    T.K["chest"] = {float(x): c + np.array([0, -0.7 * amp * y, 0]) for x, c, y in zip(t, ch, b)}
    pl = T.get("pel", [0, 0, 0])
    T.K["pel"] = {
        float(x): c + np.array([0.006 * np.sin(2 * np.pi * x / 6.6) * amp, 0, -0.002 * (1 - y) * amp])
        for x, c, y in zip(t, pl, b)
    }
    return T


# ----------------------------------------------------------------- gestures (hands in arm lengths from the shoulder)
def gestures():
    G = {}
    RL = dict(RH=[-0.16, -0.10, -0.95], Rf=[-0.05, -0.15, -1], Rp=[1, 0.15, 0], RF="relaxed", Rw=[0.35])
    LL = dict(LH=[0.16, -0.10, -0.95], Lf=[0.05, -0.15, -1], Lp=[-1, 0.15, 0], LF="relaxed", Lw=[0.35])
    Z = dict(chest=[0, 0, 0], head=[0, 0, 0], pel=[0, 0, 0])

    def new(T):
        return Track(T).key(0, **RL, **LL, **Z).key(T, **RL, **LL, **Z)

    g = (
        new(2.6)
        .key(
            0.45,
            RH=[-0.10, -0.93, -0.02],
            Rf=[0.05, -1, 0],
            Rp=[0.2, 0, -1],
            RF="point",
            Rw=[1.0],
            chest=[-10, 2, 0],
            head=[8, 0, 0],
        )
        .key(
            1.9,
            RH=[-0.10, -0.95, 0.0],
            Rf=[0.05, -1, 0],
            Rp=[0.2, 0, -1],
            RF="point",
            Rw=[1.0],
            chest=[-10, 2, 0],
            head=[8, 0, 0],
        )
    )
    G["point"] = g
    g = new(2.4)
    [
        g.key(
            t,
            RH=[0.02, -0.62, -0.12 + dz],
            Rf=[0.75, -0.65, 0.05],
            Rp=[0.65, 0.75, 0],
            RF="thumb",
            Rw=[1.0],
            RE=[-0.9, 0.2, -0.5],
            head=[0, p, 4],
        )
        for t, dz, p in ((0.45, 0, 0), (0.7, 0.05, 8), (0.95, 0, -2), (1.8, 0, 0))
    ]
    G["thumbs_up"] = g
    g = new(2.4)
    [
        g.key(
            t,
            RH=[0.23 + x, -0.55, -0.18],
            LH=[-0.23 - x, -0.55, -0.18],
            Rf=[0.45, -0.5, 0.75],
            Lf=[-0.45, -0.5, 0.75],
            Rp=[1, 0.1, -0.2],
            Lp=[-1, 0.1, -0.2],
            RF="flat",
            LF="flat",
            Rw=[1.0],
            Lw=[1.0],
            RE=[-0.8, 0.4, -0.6],
            LE=[0.8, 0.4, -0.6],
            chest=[0, 3, 0],
        )
        for t, x in (
            (0.35, -0.14),
            (0.48, 0.045),
            (0.66, -0.12),
            (0.80, 0.045),
            (0.98, -0.12),
            (1.12, 0.045),
            (1.30, -0.12),
            (1.44, 0.045),
            (1.62, -0.12),
            (1.76, 0.045),
            (1.95, -0.1),
        )
    ]
    G["clap"] = g
    g = new(2.8)
    for i, t in enumerate((0.45, 0.75, 1.05, 1.35, 1.65, 1.95)):
        c = i % 2
        g.key(
            t,
            RH=[-0.05, -0.60 + 0.10 * c, 0.10 + 0.05 * c],
            Rf=[0.1, -0.55 + 1.1 * c, 0.85],
            Rp=[0, 1, 0.3],
            RF=(0.2, 0.15 + 0.6 * c, 0.15 + 0.6 * c, 0.2 + 0.6 * c, 0.25 + 0.6 * c),
            Rw=[1.0],
            RE=[-0.8, 0.2, -0.6],
            head=[0, -3 * c, 0],
            chest=[0, -3 * c, 0],
        )
    G["come_here"] = g
    g = new(2.2)
    [
        g.key(
            t,
            RH=[-0.02, -0.84, 0.08],
            Rf=[0, -0.12, 1],
            Rp=[0, -1, -0.1],
            RF="open",
            Rspread=[0.6],
            Rw=[1.0],
            chest=[-6, -2, 0],
            head=[4, 0, 0],
        )
        for t in (0.35, 1.6)
    ]
    G["stop"] = g
    g = new(1.9)
    [g.key(t, head=[0, p, 0]) for t, p in ((0.25, -4), (0.5, 16), (0.75, -3), (1.0, 14), (1.25, -2), (1.5, 6))]
    G["nod_yes"] = g
    g = new(2.0)
    [g.key(t, head=[y, 2, 0]) for t, y in ((0.3, 24), (0.65, -24), (1.0, 22), (1.35, -16), (1.65, 5))]
    G["shake_no"] = g
    g = new(2.2)
    [
        g.key(
            t,
            RS=[17, 0],
            LS=[17, 0],
            RH=[-0.38, -0.42, -0.36],
            LH=[0.38, -0.42, -0.36],
            Rf=[-0.75, -0.65, 0.1],
            Lf=[0.75, -0.65, 0.1],
            Rp=[-0.1, -0.1, 1],
            Lp=[0.1, -0.1, 1],
            RF="open",
            LF="open",
            Rw=[1.0],
            Lw=[1.0],
            RE=[-0.4, 0.6, -0.9],
            LE=[0.4, 0.6, -0.9],
            head=[0, -4, 12],
            chest=[0, -3, 0],
        )
        for t in (0.45, 1.35)
    ]
    g.key(0, RS=[0, 0], LS=[0, 0]).key(2.2, RS=[0, 0], LS=[0, 0])
    G["shrug"] = g
    g = new(2.2)
    [
        g.key(
            t,
            RH=[0.02, -0.27, 0.47],
            Rf=[0.72, -0.05, 0.62],
            Rp=[0.25, 0.75, -0.6],
            RF="flat",
            Rw=[1.0],
            RE=[-1, -0.15, 0.05],
            chest=[0, -4, 0],
            head=[0, -3, 0],
        )
        for t in (0.4, 1.6)
    ]
    G["salute"] = g
    g = new(2.8)
    [
        g.key(
            t,
            RH=[0.26, -0.36, 0.40],
            Rf=[0.45, 0.0, 1],
            Rp=[0.1, 1, 0.05],
            RF=(0.2, 0.12, 0.1, 0.1, 0.15),
            Rw=[1.0],
            RE=[-0.7, -0.5, -0.6],
            head=[y, 20, 0],
            chest=[0, 8, 0],
        )
        for t, y in ((0.5, 0), (1.1, 7), (1.5, -7), (1.9, 0))
    ]
    G["facepalm"] = g
    g = new(3.2)
    [
        g.key(
            t,
            RH=[0.22, -0.36, 0.25],
            Rf=[0.5, -0.1, 0.85],
            Rp=[0.2, 1, 0.1],
            RF=(0.1, 0.35, 0.75, 0.8, 0.85),
            Rw=[1.0],
            RE=[-0.3, -0.3, -1],
            LH=[-0.42, -0.36, -0.42],
            Lf=[-1, 0, 0.1],
            Lp=[0, 0.8, -0.4],
            LF="relaxed",
            Lw=[1.0],
            LE=[0.7, 0.2, -0.7],
            head=[8, -6, 7],
            chest=[4, 0, 0],
        )
        for t in (0.6, 2.5)
    ]
    G["think"] = g
    g = new(2.4)
    for i, t in enumerate((0.35, 0.7, 1.05, 1.4, 1.75)):
        u = i % 2
        g.key(
            t,
            RH=[-0.22, -0.18, 0.95 - 0.22 * u],
            LH=[0.22, -0.18, 0.95 - 0.22 * u],
            Rf=[0, -0.1, 1],
            Lf=[0, -0.1, 1],
            Rp=[1, 0, 0],
            Lp=[-1, 0, 0],
            RF="fist",
            LF="fist",
            Rw=[1.0],
            Lw=[1.0],
            RE=[-1, -0.1, -0.2],
            LE=[1, -0.1, -0.2],
            pel=[0, 0, 0.015 - 0.05 * u],
            chest=[0, -7, 0],
            head=[0, -9, 0],
        )
    G["cheer"] = g
    g = new(2.8)
    [
        g.key(
            t,
            chest=[0, 36, 0],
            prot=[0, 20, 0],
            pel=[0, 0.10, -0.03],
            head=[0, 12, 0],
            RH=[0.38, -0.22, -0.40],
            Rf=[1, 0.1, 0.0],
            Rp=[0, 1, 0],
            Rw=[1.0],
            RF="flat",
            LH=[0.22, -0.25, -0.92],
        )
        for t in (0.8, 1.6)
    ]
    g.key(0, prot=[0, 0, 0]).key(2.8, prot=[0, 0, 0])
    G["bow"] = g
    g = new(2.2)
    [
        g.key(
            t,
            RH=[-0.12, -0.52, 0.24],
            Rf=[0.05, -0.1, 1],
            Rp=[0.1, -1, 0],
            RF="peace",
            Rspread=[1.0],
            Rw=[1.0],
            RE=[-0.7, 0.2, -0.8],
            head=[0, -2, 10],
            chest=[0, 0, 3],
        )
        for t in (0.4, 1.6)
    ]
    G["peace"] = g
    g = new(4.0)
    for i, t in enumerate(np.arange(0.4, 3.7, 0.42)):
        s_ = np.sin(i * 2.1)
        c = np.cos(i * 1.7)
        g.key(
            float(t),
            RH=[-0.10 - 0.10 * s_, -0.56 - 0.08 * c, -0.26 + 0.13 * c],
            Rf=[0.15, -0.9, 0.35 + 0.3 * c],
            Rp=[0.7, 0.1, 0.6],
            RF=(0.15, 0.2 + 0.1 * s_, 0.3, 0.35, 0.4),
            Rw=[1.0],
            RE=[-0.6, 0.6, -0.8],
            LH=[0.12 + 0.08 * c, -0.50 + 0.07 * s_, -0.34 - 0.12 * s_],
            Lf=[-0.15, -0.9, 0.25 - 0.3 * s_],
            Lp=[-0.7, 0.1, 0.6],
            LF=(0.15, 0.25, 0.3, 0.35, 0.4),
            Lw=[1.0],
            LE=[0.6, 0.6, -0.8],
            head=[5 * s_, 2 * c, 4 * s_],
            chest=[4 * c, 2, 0],
        )
    G["talk"] = g
    # ---- defence
    gd = dict(
        RH=[0.12, -0.42, 0.16],
        LH=[-0.12, -0.52, 0.13],
        Rf=[0.25, -0.35, 0.9],
        Lf=[-0.25, -0.35, 0.9],
        Rp=[0.7, 0.7, 0],
        Lp=[-0.7, 0.7, 0],
        RF="fist",
        LF="fist",
        Rw=[1.0],
        Lw=[1.0],
        RE=[-0.45, -0.1, -1],
        LE=[0.45, -0.1, -1],
        chest=[-14, 10, 0],
        head=[10, 2, 0],
        pel=[0, 0.02, -0.07],
        LFt=[0.03, -0.17, 0],
        RFt=[-0.03, 0.14, 0.0],
        RFr=[-28, 0, 0],
        LFr=[-4, 0, 0],
    )
    g = Track(2.0)
    for i, t in enumerate((0, 0.5, 1.0, 1.5, 2.0)):
        g.key(t, **{**gd, "pel": [0.012 * (-1) ** i, 0.02, -0.07 - 0.012 * (i % 2)]})
    G["guard"] = g
    co = dict(
        gd,
        RH=[0.20, -0.34, 0.36],
        LH=[-0.20, -0.36, 0.34],
        Rf=[0.1, -0.1, 1],
        Lf=[-0.1, -0.1, 1],
        Rp=[0.3, 0.9, 0],
        Lp=[-0.3, 0.9, 0],
        chest=[-6, 20, 0],
        head=[4, 16, 0],
        pel=[0, 0.06, -0.13],
        RE=[-0.15, -0.4, -1],
        LE=[0.15, -0.4, -1],
    )
    g = (
        Track(1.0)
        .key(0, **gd)
        .key(0.14, **co)
        .key(0.24, **dict(co, pel=[0, 0.115, -0.15], chest=[-6, 25, 0]))
        .key(0.45, **co)
        .key(1.0, **gd)
    )
    G["block"] = g
    g = (
        Track(1.1)
        .key(0, **gd)
        .key(
            0.10,
            **dict(
                gd,
                head=[-42, -10, -14],
                chest=[-34, -8, -6],
                pel=[-0.03, 0.07, -0.08],
                RH=[-0.05, -0.35, -0.05],
                LH=[0.05, -0.45, -0.05],
            ),
        )
        .key(0.32, **dict(gd, head=[-24, 8, -6], chest=[-24, 14, -2], pel=[-0.04, 0.12, -0.12], RH=[0.0, -0.40, 0.05]))
        .key(1.1, **gd)
    )
    G["hit_head"] = g
    g = (
        Track(1.2)
        .key(0, **gd)
        .key(
            0.12,
            **dict(
                gd,
                head=[0, 24, 0],
                chest=[0, 40, 0],
                prot=[0, 14, 0],
                pel=[0, 0.15, -0.12],
                RH=[0.34, -0.26, -0.42],
                LH=[-0.34, -0.28, -0.42],
            ),
        )
        .key(
            0.45,
            **dict(
                gd,
                head=[0, 16, 0],
                chest=[0, 34, 0],
                prot=[0, 10, 0],
                pel=[0, 0.13, -0.14],
                RH=[0.34, -0.24, -0.44],
                LH=[-0.34, -0.26, -0.44],
            ),
        )
        .key(1.2, **gd, prot=[0, 0, 0])
    )
    g.key(0, prot=[0, 0, 0])
    G["hit_body"] = g
    # the "six seven" shrug: palms up, weighing one hand against the other
    g = new(3.4)
    for i, t in enumerate(np.linspace(0.45, 2.95, 9)):
        a = 0.11 * (1 if i % 2 else -1)
        g.key(
            float(t),
            RH=[-0.13, -0.62, -0.30 + a],
            LH=[0.13, -0.62, -0.30 - a],
            Rf=[-0.10, -1, 0.10],
            Lf=[0.10, -1, 0.10],
            Rp=[0, 0.1, 1],
            Lp=[0, 0.1, 1],
            RF="open",
            LF="open",
            Rw=[1.0],
            Lw=[1.0],
            head=[0, 0, 5 if i % 2 else -5],
            chest=[0, 0, 2 if i % 2 else -2],
        )
    G["six_seven"] = g
    loops = {"guard", "talk"}
    return G, loops


# ----------------------------------------------------------------- car (metres). Car faces -Y, driver door on +X, origin on the ground under the driver's seat reference
CAR = dict(
    seat=[0.36, 0.12, 0.50],
    wheel=[0.36, -0.34, 0.80],
    wheel_r=0.185,
    wheel_tilt=28,
    hinge=[0.90, -0.62],
    door_len=1.06,
    door_open=62,
    handle=[0.93, 0.32, 0.86],
    inner_handle=[0.80, 0.02, 0.70],
    sill=0.34,
    pedal=[0.30, -0.62, 0.20],
    roof=1.42,
)


def door_pt(p, ang):
    "point on the door (closed position) after opening by ang degrees; hinge axis vertical, opens outwards"
    h = np.array(CAR["hinge"])
    a = np.radians(ang)
    d = np.array(p[:2]) - h
    c, s = np.cos(a), np.sin(a)
    return [h[0] + c * d[0] + s * d[1], h[1] - s * d[0] + c * d[1], p[2]]


def wheel_pt(sg, dx=0, turn=0):
    r = CAR["wheel_r"]
    a = np.radians(12 + turn * sg)
    t = np.radians(CAR["wheel_tilt"])
    x = sg * r * np.cos(a)
    u = r * np.sin(a)
    return [CAR["wheel"][0] + x, CAR["wheel"][1] + u * np.sin(t) + 0.045, CAR["wheel"][2] + u * np.cos(t) + 0.01]


def seated(s, turn=0):
    q = np.array(CAR["seat"])
    k = s.k
    hz = q[2] + 0.035 * k
    return dict(
        pel=[q[0], q[1] - 0.0, hz],
        prot=[0, -16, 0],
        chest=[0, 12, 0],
        head=[0, 3, 0],
        LH=wheel_pt(1, turn=turn),
        RH=wheel_pt(-1, turn=turn),
        Lf=[-0.35, -0.55, 0.75],
        Rf=[0.35, -0.55, 0.75],
        Lp=[-0.75, -0.45, -0.2],
        Rp=[0.75, -0.45, -0.2],
        LF="wheel",
        RF="wheel",
        Lw=[1.0],
        Rw=[1.0],
        LE=[0.75, 0.1, -0.9],
        RE=[-0.75, 0.1, -0.9],
        LFt=[0.47, -0.56 * k**0.4 + 0.02, 0.17],
        RFt=[0.27, -0.60 * k**0.4 + 0.02, 0.18],
        LFr=[8, -18, 0],
        RFr=[-6, -22, 0],
        LK=[0.18, -0.55, 1.0],
        RK=[-0.10, -0.55, 1.0],
        LS=[0, 0],
        RS=[0, 0],
    )


def car_scenes(s):
    k = s.k
    st = s.hip - 0.02 * k
    fz = s.stand["LFt"][2]
    S = seated(s)
    O = {}
    A = np.array
    hc = lambda a: door_pt(CAR["handle"], a)
    ih = lambda a: door_pt(CAR["inner_handle"], a)

    def feet(x, y, yaw, w=0.10, stag=0.0):  # stance around (x,y) heading yaw (deg, 0 = -Y)
        a = np.radians(yaw)
        f = A([np.sin(a), -np.cos(a)])
        l = A([np.cos(a), np.sin(a)])
        L = A([x, y]) + l * w + f * stag
        R_ = A([x, y]) - l * w - f * stag
        return dict(LFt=[*L, fz], RFt=[*R_, fz], LFr=[yaw + 8, 0, 0], RFr=[yaw - 8, 0, 0])

    # drive loop
    T = Track(4.0)
    for i, t in enumerate((0, 1.0, 2.0, 3.0, 4.0)):
        a = (0, 10, 0, -9, 0)[i]
        T.key(
            t,
            **{
                **seated(s, a),
                "head": [(0, 7, 0, -8, 0)[i], 3, 0],
                "pel": [S["pel"][0], S["pel"][1], S["pel"][2] + 0.003 * (i % 2)],
            },
        )
    O["drive"] = (T, True)
    up = dict(LK=[0, -1, 0.15], RK=[0, -1, 0.15])
    side = dict(LK=[-1, 0, 0.2], RK=[-1, 0, 0.2])  # knees towards the car when facing -X (yaw -90)
    # ---- player
    P = Track(6.6)
    yaw = -90
    P.key(
        0,
        pel=[1.42, 0.42, st],
        prot=[yaw, 0, 0],
        chest=[0, 4, 0],
        head=[0, 0, 0],
        **feet(1.42, 0.42, yaw, 0.09, 0.05),
        LH=[1.38, 0.12, st - 0.10],
        RH=[1.36, 0.70, st - 0.06],
        RF="relaxed",
        LF="relaxed",
        Rw=[0.3],
        Lw=[0.3],
        Rf=[-1, 0, -0.1],
        Rp=[0, -0.6, 0.6],
        Lf=[-0.8, 0, -0.6],
        Lp=[0, 0.8, 0],
        RE=[-0.6, 0.5, -0.8],
        LE=[0.6, 0.5, -0.8],
        RS=[0, 0],
        LS=[0, 0],
        look=[0.95, 0.3, 0.9],
        lookw=[1.0],
        LT=[0.0],
        RT=[0.0],
        **side,
    )
    P.key(
        0.40,
        pel=[1.36, 0.42, st - 0.05],
        chest=[6, 14, 0],
        prot=[yaw, 3, 0],
        RH=hc(0),
        Rf=[-1, -0.15, 0.05],
        Rp=[0, -0.35, 0.9],
        RF="grab",
        Rw=[1.0],
        look=[0.93, 0.3, 0.85],
    )
    P.key(0.55, RH=hc(0), **{q: v for q, v in feet(1.42, 0.42, yaw, 0.09, 0.05).items()})
    # door opens .55 -> 1.10, the body swings back along it
    P.key(
        0.82,
        pel=[1.58, 0.52, st - 0.04],
        prot=[yaw - 4, -2, 0],
        chest=[-14, 2, 0],
        RH=hc(30),
        RFt=[1.72, 0.66, fz + 0.06],
        LFt=[1.47, 0.33, fz],
    )
    P.key(
        1.10,
        pel=[1.70, 0.50, st - 0.03],
        prot=[yaw + 2, 0, 0],
        chest=[-10, 2, 0],
        RH=hc(CAR["door_open"]),
        RF="grab",
        RFt=[1.90, 0.62, fz],
        LFt=[1.52, 0.33, fz + 0.05],
        look=[0.5, 0.1, 1.1],
    )
    # lunge in, both hands on the driver's shoulder and collar
    gr = lambda x, y, z: dict(
        LH=[x - 0.02, y - 0.13, z - 0.02],
        RH=[x + 0.02, y + 0.13, z + 0.03],
        LF="grab",
        RF="grab",
        Lf=[-1, 0.1, 0.0],
        Rf=[-1, -0.1, 0.0],
        Lp=[0.1, 0.75, -0.5],
        Rp=[0.1, -0.75, -0.5],
        Lw=[1.0],
        Rw=[1.0],
    )
    cz = CAR["seat"][2] + 0.46
    P.key(1.28, RH=[1.35, 0.30, 1.1], RF="open", LH=[1.15, 0.02, 1.05], LF="open")
    P.key(
        1.50,
        pel=[1.30, 0.20, st - 0.16],
        prot=[yaw, 24, 0],
        chest=[0, 26, 0],
        **gr(0.58, 0.08, cz),
        RFt=[1.66, 0.42, fz + 0.01],
        LFt=[1.08, 0.14, fz],
        LFr=[yaw + 6, 0, 0],
        RFr=[yaw - 14, 12, 0],
        RT=[14.0],
        look=[0.42, 0.05, 1.1],
    )
    P.key(1.66, **gr(0.59, 0.08, cz), pel=[1.31, 0.20, st - 0.18])
    # heave out: pelvis back, turn towards the rear, sling the driver past
    P.key(
        2.00,
        pel=[1.62, 0.30, st - 0.14],
        prot=[yaw + 6, 8, 0],
        chest=[4, 16, 0],
        **gr(1.02, 0.14, cz + 0.10),
        RFt=[1.90, 0.46, fz],
        LFt=[1.16, 0.14, fz + 0.02],
        RFr=[yaw - 16, 0, 0],
        RT=[0.0],
    )
    P.key(
        2.30,
        pel=[1.80, 0.22, st - 0.08],
        prot=[yaw + 34, 2, 0],
        chest=[26, 8, 0],
        **gr(1.48, 0.42, cz + 0.12),
        LFt=[1.52, -0.02, fz + 0.05],
        RFt=[1.96, 0.44, fz],
    )
    P.key(
        2.58,
        pel=[1.78, 0.10, st - 0.05],
        prot=[yaw - 150 + 100, 4, 0],
        chest=[-40, 8, 0],
        LH=[1.72, 0.72, 1.12],
        RH=[1.94, 0.82, 1.08],
        LF="open",
        RF="open",
        LFt=[1.55, -0.02, fz],
        RFt=[1.98, 0.24, fz + 0.03],
        LFr=[yaw + 6, 0, 0],
        look=[2.2, 1.2, 0.4],
    )
    P.key(
        2.95,
        pel=[1.52, 0.10, st - 0.03],
        prot=[yaw, 4, 0],
        chest=[0, 6, 0],
        LH=[1.25, -0.12, st + 0.10],
        RH=[1.44, 0.42, st - 0.02],
        RF="relaxed",
        LF="relaxed",
        Lw=[0.4],
        Rw=[0.4],
        RFt=[1.62, 0.26, fz],
        LFt=[1.38, 0.02, fz],
        RFr=[yaw - 8, 0, 0],
        LFr=[yaw + 8, 0, 0],
        look=[0.6, 0.1, 0.8],
        **side,
    )
    # get in: hold the roof edge, right leg over the sill, sit, left leg in
    P.key(
        3.30,
        pel=[1.10, 0.14, st - 0.06],
        prot=[yaw + 48, 8, 0],
        chest=[0, 16, 0],
        head=[0, 12, 0],
        LH=ih(CAR["door_open"]),
        LF="grab",
        Lw=[0.6],
        RH=[0.80, 0.32, 1.36],
        RF="grab",
        Rw=[0.6],
        Rf=[-0.6, -0.3, 0.6],
        Rp=[-0.5, 0, -0.8],
        RFt=[0.80, -0.10, fz + 0.40],
        LFt=[1.18, 0.06, fz],
        RFr=[yaw + 60, -14, 0],
        LFr=[yaw + 50, 0, 0],
        RK=[-0.4, -0.9, 0.6],
        LK=[-0.1, -1, 0.2],
    )
    P.key(
        3.70,
        pel=[0.68, 0.16, S["pel"][2] + 0.17],
        prot=[-20, 10, 0],
        chest=[0, 28, 0],
        head=[0, 16, 0],
        RFt=[0.32, -0.50 * k**0.4, 0.21],
        RFr=[-6, -16, 0],
        RK=[-0.10, -0.6, 1.0],
        LFt=[1.12, 0.00, fz],
        LFr=[-14, 4, 0],
        RH=[0.60, -0.30, 0.88],
        Rw=[1.0],
        LH=ih(CAR["door_open"]),
        look=[0.4, -1.0, 1.0],
    )
    P.key(
        4.05,
        pel=[S["pel"][0] + 0.03, S["pel"][1], S["pel"][2] + 0.02],
        prot=[-4, -8, 0],
        chest=[4, 16, 0],
        head=[0, 6, 0],
        LFt=[0.92, -0.22, fz + 0.34],
        LFr=[4, -8, 0],
        LK=[0.3, -0.6, 1.0],
        RH=S["RH"],
        Rf=S["Rf"],
        Rp=S["Rp"],
        RF="wheel",
        RE=S["RE"],
        LH=ih(CAR["door_open"]),
        LE=[0.9, -0.1, -0.6],
        Lf=[0.8, -0.6, 0.0],
        Lp=[-0.4, -0.8, 0],
    )
    P.key(
        4.35,
        LFt=S["LFt"],
        LFr=S["LFr"],
        LK=S["LK"],
        pel=S["pel"],
        prot=[4, -14, 0],
        chest=[22, 14, -6],
        LH=ih(CAR["door_open"]),
        look=[1.2, -0.2, 0.8],
        Lw=[0.8],
        RFt=S["RFt"],
        RFr=S["RFr"],
    )
    P.key(4.62, LH=ih(30), chest=[10, 13, -2])
    P.key(4.86, LH=ih(0), chest=[4, 12, 0], look=[0.9, -0.2, 0.8])
    P.key(5.0, LH=ih(0), look=[0.6, -1.6, 1.0], LF="grab")
    P.key(5.40, **{**S, "lookw": [1.0], "look": [0.36, -3, 1.0]}).key(
        6.6, **{**S, "lookw": [1.0], "look": [0.36, -3, 1.05]}
    )
    O["carjack_player"] = (P, False)
    # ---- driver, thrown out
    N = Track(3.55)
    N.key(0, **S, look=[0.36, -3, 1.0], lookw=[1.0], LT=[0.0], RT=[0.0])
    N.key(0.45, **S, look=[0.36, -3, 1.0])
    N.key(0.75, look=[1.5, 0.3, 1.2], prot=[0, -16, 0], chest=[6, 12, 0], LH=S["LH"])
    N.key(
        1.15,
        LH=[0.72, -0.16, 1.02],
        Lf=[0.6, -0.3, 0.7],
        Lp=[0.8, 0.1, -0.1],
        LF="open",
        chest=[24, 8, 4],
        look=[1.4, 0.3, 1.25],
        LS=[8, 0],
        RH=S["RH"],
        RF="wheel",
        prot=[2, -14, 0],
        pel=S["pel"],
    )
    N.key(
        1.50,
        pel=[0.34, 0.12, S["pel"][2]],
        LH=[0.80, -0.10, 1.00],
        LF="grab",
        chest=[14, -2, -8],
        prot=[4, -12, 0],
        RH=S["RH"],
        Rw=[1.0],
        LFt=S["LFt"],
        RFt=S["RFt"],
        LK=S["LK"],
        RK=S["RK"],
        LFr=S["LFr"],
        RFr=S["RFr"],
    )
    N.key(
        1.70,
        pel=[0.44, 0.12, S["pel"][2] + 0.02],
        prot=[14, -6, 8],
        chest=[20, 4, 14],
        RH=S["RH"],
        RF="wheel",
        LH=[0.92, 0.0, 0.98],
    )
    N.key(
        2.00,
        pel=[0.80, 0.10, S["pel"][2] + 0.08],
        prot=[56, 14, 6],
        chest=[14, 22, 8],
        head=[-14, -6, 0],
        RH=[0.72, -0.18, 0.92],
        RF="open",
        Rw=[0.5],
        LH=[1.12, -0.05, 1.02],
        LFt=[1.02, -0.18, fz + 0.16],
        LFr=[60, 0, 0],
        LK=[0.5, -0.7, 0.7],
        RFt=[0.50, -0.38, 0.34],
        RFr=[40, -6, 0],
        RK=[0.3, -0.6, 1.0],
        look=[1.7, 0.3, 1.2],
    )
    N.key(
        2.30,
        pel=[1.30, 0.30, st - 0.20],
        prot=[104, 24, -6],
        chest=[10, 20, 0],
        RH=[1.12, 0.08, 1.12],
        LH=[1.55, -0.02, 1.05],
        LFt=[1.46, 0.10, fz],
        LFr=[100, 0, 0],
        LK=[1, 0.1, 0.2],
        RFt=[1.02, -0.02, fz + 0.30],
        RFr=[96, 14, 0],
        RK=[1, 0.1, 0.3],
        lookw=[0.4],
    )
    N.key(
        2.58,
        pel=[1.90, 0.74, st - 0.20],
        prot=[188, 4, -10],
        chest=[10, 6, 0],
        RH=[1.52, 0.98, 1.12],
        LH=[2.22, 0.62, 1.22],
        LF="open",
        RF="open",
        LFt=[1.99, 0.56, fz + 0.03],
        LFr=[186, 0, 0],
        LK=[-0.1, 0.9, 0.2],
        RFt=[1.66, 0.60, fz + 0.06],
        RFr=[178, 10, 0],
        RK=[-0.1, 0.9, 0.25],
        lookw=[0.0],
    )
    # slung round, trips backwards and lands on the back, head away from the car
    fx, fy = 2.38, 1.42
    f = A([-0.5, -0.866])
    l = A([0.866, -0.5])
    at = lambda a, b, z: [fx + f[0] * a + l[0] * b, fy + f[1] * a + l[1] * b, z]
    N.key(
        2.74,
        pel=[2.10, 1.02, 0.70 * k],
        prot=[248, -10, -6],
        chest=[8, 14, 0],
        RH=[1.74, 1.36, 1.0],
        LH=[2.32, 0.62, 1.08],
        LFt=[2.02, 0.62, fz + 0.05],
        RFt=[1.72, 0.86, fz + 0.01],
        LFr=[240, 0, 0],
        RFr=[250, 0, 0],
        LK=[-0.8, 0.1, 0.5],
        RK=[-0.8, 0.1, 0.5],
    )
    N.key(
        2.90,
        pel=[fx - 0.10, fy - 0.14, 0.42 * k],
        prot=[306, -26, -3],
        chest=[0, 16, 0],
        head=[0, 24, 0],
        RH=at(-0.30, -0.40, 0.24),
        LH=at(-0.30, 0.42, 0.24),
        LFt=at(0.56 * k, 0.12, fz + 0.10),
        RFt=at(0.44 * k, -0.16, fz + 0.02),
        LFr=[318, -10, 0],
        RFr=[312, 0, 0],
        LK=[-0.5, -0.8, 1.0],
        RK=[-0.6, -0.7, 1.0],
        Rf=[*(-l * 0.6 - f * 0.5), -0.3],
        Lf=[*(l * 0.6 - f * 0.5), -0.3],
        Rp=[0, 0, -1],
        Lp=[0, 0, -1],
        Rw=[1.0],
        Lw=[1.0],
    )
    N.key(
        3.08,
        pel=at(0, 0, 0.135 * k),
        prot=[326, -52, 0],
        chest=[0, 22, 0],
        head=[0, 28, 0],
        RH=at(-0.34, -0.46, 0.07),
        LH=at(-0.34, 0.46, 0.07),
        LFt=at(0.66 * k, 0.14, fz + 0.26),
        RFt=at(0.60 * k, -0.16, fz + 0.20),
        LFr=[330, -34, 0],
        RFr=[326, -30, 0],
        LK=[-0.3, -0.5, 1.0],
        RK=[-0.3, -0.5, 1.0],
    )
    N.key(
        3.26,
        pel=at(-0.05, 0, 0.115 * k),
        prot=[330, -84, 0],
        chest=[0, 4, 0],
        head=[0, 18, 0],
        RH=at(-0.40, -0.56, 0.06),
        LH=at(-0.52, 0.50, 0.06),
        LFt=at(0.64 * k, 0.13, fz + 0.02),
        RFt=at(0.70 * k, -0.20, fz + 0.03),
        LFr=[334, -20, 0],
        RFr=[322, -30, 0],
    )
    N.key(
        3.55,
        pel=at(-0.05, 0, 0.115 * k),
        prot=[330, -88, 0],
        chest=[0, 2, 0],
        head=[10, 8, 0],
        RH=at(-0.42, -0.58, 0.06),
        LH=at(-0.54, 0.52, 0.06),
        LFt=at(0.62 * k, 0.13, fz),
        RFt=at(0.72 * k, -0.21, fz + 0.02),
        LFr=[334, -12, 0],
        RFr=[320, -32, 0],
    )
    O["carjack_npc"] = (N, False)
    # ---- calm enter / exit reuse the same contact points
    e = Track(4.2)
    src = sorted({t for c in P.K.values() for t in c if t <= 1.10 or t >= 2.95})
    mp = lambda t: t if t <= 1.10 else t - 2.95 + 1.62
    for c, v in P.K.items():
        for t, x in v.items():
            if t <= 1.10 or (t >= 2.95 and mp(t) <= 4.2):
                e.K.setdefault(c, {})[mp(t)] = x
    e.key(4.2, **{**S, "lookw": [1.0], "look": [0.36, -3, 1.0]})
    O["car_enter"] = (e, False)
    x = Track(4.2)
    for c, v in e.K.items():
        for t, q in v.items():
            x.K.setdefault(c, {})[4.2 - t] = q
    O["car_exit"] = (x, False)
    door = dict(
        carjack=[[0, 0], [0.55, 0], [1.10, CAR["door_open"]], [4.35, CAR["door_open"]], [4.86, 0], [6.6, 0]],
        car_enter=[[0, 0], [0.55, 0], [1.10, CAR["door_open"]], [mp(4.35), CAR["door_open"]], [mp(4.86), 0], [4.2, 0]],
    )
    door["car_exit"] = [[round(4.2 - t, 3), a] for t, a in reversed(door["car_enter"])]
    return O, door
