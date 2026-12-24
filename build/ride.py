"""Motorcycle, bicycle and electric scooter: shared contact points, clips and meshes.

All three are drawn for the man and scaled by `fit(solver)` for the others, so hands, feet and seat meet the vehicle on every
skeleton. The motorcycle and the bicycle have the same saddle and grips: one `mount` / `dismount` pair serves both.
Metres, Z up, travelling towards -Y, +X is the rider's left. The origin is on the ground below the rider.
"""

import numpy as np, json, os, sys
import author as A, glb, acc, mh, garments as G

SEAT = np.array([0, 0.10, 0.84])
GRIP = np.array([0.31, -0.47, 1.02])  # shared by motorcycle and bicycle
PEG = np.array([0.18, 0.10, 0.33])
BB, CRANK, PEDAL_X = np.array([0, -0.14, 0.30]), 0.165, 0.125
DECK = 0.155
SGRIP = np.array([0.25, -0.40, 1.03])
METRES_PER_TURN = 4.4
CLIPS = ("mount", "dismount", "ride_wait", "moto_ride", "bike_ride", "scooter_start", "scooter_stop", "scooter_ride")
MAN_LEG = None


def fit(s):
    global MAN_LEG
    if MAN_LEG is None:
        import retarget

        MAN_LEG = A.Solver(retarget.Rig(mh.ORDER, mh.PARI, mh.heads(mh.body("man")))).leg
    return round(float(s.leg / MAN_LEG), 4)


def scenes(s, child):
    "{clip: (Track, loops)} in absolute metres"
    k, f = s.k, fit(s)
    st = s.hip - 0.02 * k
    fz = s.stand["LFt"][2]
    P = lambda *p: np.array(p, float) * f
    wrist = lambda g, sg: np.array([sg * g[0], g[1], g[2]]) * f + np.array([0, 0.078, 0.036]) * k**0.7
    on = lambda p, pitch=0: (
        np.array(p, float) * f
        + np.array([0, 0.105 * np.cos(np.radians(pitch)), fz + 0.105 * np.sin(np.radians(pitch))]) * [1, k, 1]
    )
    pel = SEAT * f + [0, 0, 0.072 * k]
    hold = lambda g, sides="LR": {
        q: v
        for S, sg in (("L", 1), ("R", -1))
        if S in sides
        for q, v in {
            S + "H": wrist(g, sg),
            S + "f": [-sg * 0.10, -0.92, -0.22],
            S + "p": [0, 0.22, -1],
            S + "F": "wheel",
            S + "w": [1.0],
            S + "E": [sg * 0.75, 0.25, -0.6],
        }.items()
    }
    O = {}
    # ---------------- seated on either, left foot on the ground
    wait = dict(
        pel=pel + [0.012 * k, 0, 0],
        prot=[0, 6, -2],
        chest=[0, 17, 1],
        head=[0, -12, 0],
        **hold(GRIP),
        LFt=[0.235 * f, 0.0, fz + 0.004],
        RFt=on([-0.155, -0.02, 0.31]),
        LFr=[14, 0, 0],
        RFr=[-6, 0, 0],
        LK=[0.35, -1, 0.1],
        RK=[-0.30, -1, 0.3],
        LT=[0.0],
        RT=[0.0],
    )
    T = A.Track(4.0)
    for t, h in ((0, 0), (1.3, 9), (2.7, -8), (4.0, 0)):
        T.key(t, **{**wait, "head": [h, -12 + abs(h) * 0.2, 0]})
    O["ride_wait"] = (T, True)
    # ---------------- mount from the left: hand on the bar, right leg over the back
    x0 = 0.50 * f
    rel = dict(
        LF="relaxed",
        RF="relaxed",
        Lw=[0.3],
        Rw=[0.3],
        Lf=[0, -0.2, -1],
        Rf=[0, -0.2, -1],
        Lp=[-1, 0.2, 0],
        Rp=[1, 0.2, 0],
        LE=[0.45, 0.75, -0.55],
        RE=[-0.45, 0.75, -0.55],
    )
    arm = s.arm
    M = A.Track(3.0)
    M.key(
        0,
        pel=[x0, 0.14 * f, st],
        prot=[0, 0, 0],
        chest=[0, 0, 0],
        head=[-14, 8, 0],
        LH=[x0 + 0.25 * k, 0.04 * k, st - 0.10 * k],
        RH=[x0 - 0.25 * k, 0.04 * k, st - 0.10 * k],
        **rel,
        LFt=[x0 + 0.09 * k, 0.14 * f, fz],
        RFt=[x0 - 0.09 * k, 0.14 * f, fz],
        LFr=[8, 0, 0],
        RFr=[-8, 0, 0],
        LK=[0.1, -1, 0],
        RK=[-0.1, -1, 0],
        LT=[0.0],
        RT=[0.0],
    )
    M.key(0.30, LH=wrist(GRIP, 1) + [0.02, 0.10, 0.10], RH=[x0 - 0.22 * k, -0.10 * k, st + 0.04 * k])
    M.key(  # both hands on: left grip, right palm on the tank or the top tube
        0.62,
        pel=[0.36 * f, 0.02 * f, st - 0.035 * k],
        prot=[-12, 10, 0],
        chest=[-10, 16, 0],
        head=[4, 4, 0],
        **hold(GRIP, "L"),
        RH=np.array([0.02, -0.20, 0.885]) * f + [0, 0, 0.05 * k],
        Rf=[-0.35, -0.9, -0.15],
        Rp=[0, 0.1, -1],
        RF="flat",
        Rw=[1.0],
        RE=[-0.4, 0.8, -0.2],
        LFt=[0.36 * f, 0.02 * f, fz],
        RFt=[0.31 * f, 0.26 * f, fz],
        LFr=[4, 0, 0],
        RFr=[-10, 0, 0],
    )
    M.key(0.80, LFt=[0.35 * f, 0.02 * f, fz], RFt=[0.30 * f, 0.42 * f, fz + 0.05 * k], RFr=[-10, 30, 0], RT=[18.0])
    M.key(  # leg up behind
        1.12,
        pel=[0.29 * f, 0.02 * f, st - 0.02 * k],
        prot=[-16, 34, -12],
        chest=[-2, 10, 6],
        head=[8, -18, 0],
        RFt=[0.20 * f, 0.66 * f, fz + 0.62 * f],
        RFr=[-22, 62, 0],
        RK=[-0.9, -0.2, -0.25],
        RT=[0.0],
    )
    M.key(
        1.36,
        pel=[0.20 * f, 0.03 * f, st + 0.01 * k],
        prot=[-12, 36, -16],
        chest=[4, 6, 10],
        RFt=[-0.14 * f, 0.66 * f, fz + 0.86 * f],
        RFr=[-30, 58, 0],
        RK=[-1, -0.1, 0.1],
        LFt=[0.33 * f, 0.02 * f, fz],
    )
    M.key(
        1.62,
        pel=[0.10 * f, 0.07 * f, max(st - 0.01 * k, pel[2] + 0.03 * k)],
        prot=[-4, 24, -8],
        chest=[2, 10, 5],
        head=[2, -14, 0],
        RFt=[-0.34 * f, 0.38 * f, fz + 0.46 * f],
        RFr=[-22, 24, 0],
        RK=[-1, -0.7, 0.2],
        LFt=[0.32 * f, 0.02 * f, fz],
        RH=wrist(GRIP, -1) + [0.10, 0.14, 0.06],
        RF="open",
    )
    M.key(
        2.05,
        **{
            **wait,
            "pel": pel + [0.02 * k, 0, 0.012 * k],
            "RFt": [-0.21 * f, 0.10 * f, fz + 0.30 * f],
            "RFr": [-10, 8, 0],
            "LFt": [0.30 * f, 0.02 * f, fz],
            "RK": [-0.6, -1, 0.3],
        },
    )
    M.key(2.25, LFt=[0.27 * f, 0.01 * f, fz + 0.035 * k])
    M.key(2.45, **wait)
    M.key(3.0, **wait)
    O["mount"] = (M, False)
    # ---------------- motorcycle
    T = A.Track(4.0)
    for i, t in enumerate((0, 1.0, 2.0, 3.0, 4.0)):
        w = (0, 1, 0, -1, 0)[i]
        T.key(
            t,
            pel=pel + [0.006 * w * k, 0.01 * k, 0.002 * (i % 2)],
            prot=[0, 10, 1.5 * w],
            chest=[2 * w, 20, -1.0 * w],
            head=[5 * w, -18, 0],
            **hold(GRIP),
            LFt=on(PEG * [1, 1, 1]),
            RFt=on(PEG * [-1, 1, 1]),
            LFr=[7, 6, 0],
            RFr=[-7, 6, 0],
            LK=[0.10, -1, 0.25],
            RK=[-0.10, -1, 0.25],
        )
    if not child:
        O["moto_ride"] = (T, True)
    # ---------------- bicycle: one turn of the crank in one second, a key on every frame
    T = A.Track(1.0)
    for i in range(T.n):
        a = 2 * np.pi * i / (T.n - 1)
        K = {}
        for S, sg, b in (("L", 1, a), ("R", -1, a + np.pi)):
            ped = np.array([sg * PEDAL_X, BB[1] - CRANK * np.sin(b), BB[2] + CRANK * np.cos(b)])
            pitch = 13 - 11 * np.cos(b - 0.5)  # heel drops on the push, lifts on the way up
            K[S + "Ft"] = on(ped, pitch)
            K[S + "Fr"] = [sg * 5, pitch, 0]
            K[S + "K"] = [sg * 0.05, -1, 0.3]
        T.key(
            i / 30,
            pel=pel + [0.007 * np.sin(a) * k, 0, 0.002 * np.cos(2 * a) * k],
            prot=[2 * np.sin(a), 12, 2.2 * np.sin(a)],
            chest=[-2 * np.sin(a), 24, -2.0 * np.sin(a)],
            head=[0, -24, -0.5 * np.sin(a)],
            **hold(GRIP),
            **K,
        )
    O["bike_ride"] = (T, True)
    # ---------------- scooter: long narrow deck, left foot leads, right foot behind and turned out, soft knees
    top = DECK * f + fz
    stance = dict(
        pel=np.array([-0.005, 0.045, 0]) * f + [0, 0, s.hip + DECK * f - 0.045 * k],
        prot=[-24, 3, 0],
        chest=[14, 5, 0],
        head=[10, -4, 0],
        **hold(SGRIP),
        LFt=[0.018 * f, -0.10 * f, top],
        RFt=[-0.030 * f, 0.20 * f, top],
        LFr=[-6, 0, 0],
        RFr=[-52, 0, 0],
        LK=[0.10, -1, 0],
        RK=[-0.62, -0.8, 0],
        LT=[0.0],
        RT=[0.0],
    )
    T = A.Track(4.0)
    for t, w, d in (
        (0, 0, 0),
        (0.7, 0.6, 1),
        (1.4, 1, 0.2),
        (2.1, 0, 0.9),
        (2.8, -1, 0.1),
        (3.4, -0.6, 0.8),
        (4.0, 0, 0),
    ):
        T.key(
            t,
            **{
                **stance,
                "pel": stance["pel"] + np.array([0.010 * w, 0.004 * w, -0.012 * d]) * k,
                "prot": [-24 + 2 * w, 3 + d, 1.2 * w],
                "chest": [14 - 2 * w, 5 + d, -1.0 * w],
                "head": [10 + 4 * w, -5, 0],
            },
        )
    O["scooter_ride"] = (T, True)
    # step on and push off twice with the right foot
    x1 = -0.27 * f
    M = A.Track(3.1)
    M.key(
        0,
        pel=[x1, 0.10 * f, st],
        prot=[0, 0, 0],
        chest=[0, 0, 0],
        head=[12, 8, 0],
        LH=[x1 + 0.25 * k, 0.04 * k, st - 0.10 * k],
        RH=[x1 - 0.25 * k, 0.04 * k, st - 0.10 * k],
        **rel,
        LFt=[x1 + 0.09 * k, 0.10 * f, fz],
        RFt=[x1 - 0.09 * k, 0.10 * f, fz],
        LFr=[8, 0, 0],
        RFr=[-8, 0, 0],
        LK=[0.1, -1, 0],
        RK=[-0.1, -1, 0],
        LT=[0.0],
        RT=[0.0],
    )
    M.key(
        0.45,
        **{**hold(SGRIP)},
        pel=[x1 + 0.05, 0.06 * f, st - 0.02 * k],
        prot=[0, 4, 0],
        chest=[4, 8, 0],
        LFt=[-0.06 * f, -0.02 * f, fz + 0.24 * f],
    )
    M.key(
        0.70,
        pel=[x1 + 0.11, 0.03 * f, st + 0.02],
        LFt=[0.018 * f, -0.10 * f, top],
        LFr=[-4, 0, 0],
        LK=[0.05, -1, 0],
        head=[2, 0, 0],
    )

    def push(t):
        g = x1 + 0.02
        M.key(
            t,
            pel=[-0.055 * f, -0.02 * f, st + 0.030],
            prot=[0, 8, 0],
            chest=[0, 10, 0],
            head=[0, -10, 0],
            RFt=[g, -0.10 * f, fz + 0.005],
            RFr=[-6, -4, 0],
            RT=[0.0],
            RK=[-0.15, -1, 0],
            LFt=[0.018 * f, -0.10 * f, top],
        )
        M.key(t + 0.22, pel=[-0.050 * f, 0.0, st + 0.035], RFt=[g, 0.24 * f, fz + 0.015], RFr=[-6, 22, 0], RT=[20.0])
        M.key(
            t + 0.36,
            pel=[-0.035 * f, 0.0, st + 0.075],
            prot=[0, 13, 0],
            RFt=[g, 0.50 * f, fz + 0.20 * k],
            RFr=[-6, 58, 0],
            RT=[0.0],
        )

    push(1.0)
    push(1.68)
    M.key(
        2.42,
        pel=stance["pel"] + [-0.01, 0, 0.01],
        prot=[-12, 6, 0],
        chest=[8, 8, 0],
        RFt=[-0.10 * f, 0.30 * f, top + 0.07 * k],
        RFr=[-38, 14, 0],
        RK=[-0.5, -0.9, 0],
    )
    M.key(2.70, **stance)
    M.key(3.1, **stance)
    O["scooter_start"] = (M, False)
    return O


def reverse(c):
    return dict(c, q=c["q"][::-1].copy(), root=c["root"][::-1].copy())


# -------------------------------------------------------------------------------------------------- meshes
def flat(v, f):
    v, f = np.asarray(v, float), np.asarray(f, int)
    return v[f].reshape(-1, 3), np.arange(len(f) * 3).reshape(-1, 3)


class Build:
    def __init__(s, name):
        s.name, s.g, s.N, s.O, s.M = name, glb.GLB(), {}, {}, {}

    def mat(s, key, *a, **k):
        s.M[key] = s.g.material(f"{s.name}_{key}", *a, **k)

    def node(s, name, origin=(0, 0, 0), parent=None):
        s.N[name], s.O[name] = [], (np.array(origin, float), parent)

    def put(s, node, m, v, f):
        import gear

        v, f = np.asarray(v, float), np.asarray(f, int)
        s.N[node].append((m, v, f, G.normals(v, f)))

    def tube(s, node, m, pts, r, k=10, closed=False, smooth=0):
        pts = np.asarray(pts, float)
        if smooth:
            from scipy.interpolate import CubicSpline

            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            pts = CubicSpline(t, pts)(np.linspace(0, t[-1], smooth))
        v, f = acc.tube(pts, r, k, closed)
        n = len(v)
        if not closed:  # caps
            f = np.r_[
                f, [[n, (j + 1) % k, j] for j in range(k)], [[n + 1, n - k + j, n - k + (j + 1) % k] for j in range(k)]
            ]
            v = np.r_[v, pts[:1], pts[-1:]]
        s.put(node, m, v, f)

    def box(s, node, m, c, size, ex=(5, 5), rot=0, nu=24, nv=11, taper=0.0):
        import gear

        v, f = gear.rounded_box(np.zeros(3), np.array(size, float), ex, nu, nv, taper)
        a = np.radians(rot)  # about x: positive tips the front down
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        s.put(node, m, v @ R.T + c, f)

    def lathe(s, node, m, prof, c, n=40):
        "profile of (x, radius) turned round the x axis"
        a = np.arange(n) / n * 2 * np.pi
        v = np.concatenate([np.c_[np.full(n, x), np.cos(a) * r, np.sin(a) * r] for x, r in prof]) + c
        s.put(node, m, v, acc.grid(n, len(prof)))

    def save(s, out):
        gl = lambda a: np.c_[a[:, 0], a[:, 2], -a[:, 1]]
        ids = {}
        for name, parts in s.N.items():
            P, (o, par) = [], s.O[name]
            for m in s.M:
                q = [x[1:] for x in parts if x[0] == m]
                if not q:
                    continue
                n0 = np.cumsum([0] + [len(x[0]) for x in q])
                v, n = np.concatenate([x[0] for x in q]) - o, np.concatenate([x[2] for x in q])
                f = np.concatenate([x[1] + c for x, c in zip(q, n0)])
                P.append(
                    dict(
                        attributes=dict(
                            POSITION=s.g.acc(gl(v).astype("f4"), "VEC3", 34962, mm=True),
                            NORMAL=s.g.acc(gl(n).astype("f4"), "VEC3", 34962),
                        ),
                        indices=s.g.acc(f.reshape(-1).astype("u2"), "SCALAR", 34963),
                        material=s.M[m],
                    )
                )
            at = o - (s.O[par][0] if par else 0)
            nd = dict(name=name, translation=gl(at[None])[0].tolist())
            if P:
                s.g.g["meshes"].append(dict(name=name, primitives=P))
                nd["mesh"] = len(s.g.g["meshes"]) - 1
            s.g.g["nodes"].append(nd)
            ids[name] = len(s.g.g["nodes"]) - 1
        top = []
        for name, (_, par) in s.O.items():
            if par:
                s.g.g["nodes"][ids[par]].setdefault("children", []).append(ids[name])
            else:
                top.append(ids[name])
        s.g.g["nodes"].append(dict(name=s.name, children=top))
        s.g.g["scenes"][0]["nodes"] = [len(s.g.g["nodes"]) - 1]
        s.g.save(out)
        print(s.name, round(os.path.getsize(out) / 1e3), "kB")


def common(b, paint):
    b.mat("paint", paint, 0.3, 0.1, double=True)
    b.mat("dark", (0.03, 0.03, 0.035, 1), 0.75, double=True)
    b.mat("metal", (0.62, 0.62, 0.65, 1), 0.3, 0.4, double=True)
    b.mat("seat", (0.07, 0.05, 0.045, 1), 0.7, double=True)
    b.mat("lamp", (1.0, 0.95, 0.80, 1), 0.1)
    b.mat("tail", (0.65, 0.02, 0.02, 1), 0.2)


def bars(b, g, stem, rise=0.03):
    for sg in (1, -1):
        m = [sg, 1, 1]
        b.tube(
            "steer",
            "metal",
            np.array(
                [
                    stem,
                    stem + [0.05, 0, 0.004],
                    [g[0] * 0.55, g[1] - 0.012, g[2] - rise * 0.3],
                    [g[0] * 0.78, g[1], g[2]],
                    [g[0] * 1.02, g[1] + 0.006, g[2]],
                ]
            )
            * m,
            0.0115,
            9,
            smooth=16,
        )
        b.tube(
            "steer",
            "dark",
            np.array([[g[0] * 0.80, g[1] + 0.001, g[2]], [g[0] * 1.22, g[1] + 0.010, g[2]]]) * m,
            0.0165,
            10,
        )
        b.tube(
            "steer",
            "metal",
            np.array(
                [
                    [g[0] * 0.78, g[1] - 0.02, g[2] - 0.004],
                    [g[0] * 0.90, g[1] - 0.058, g[2] - 0.012],
                    [g[0] * 1.18, g[1] - 0.052, g[2] - 0.020],
                ]
            )
            * m,
            0.0045,
            6,
            smooth=8,
        )


def bicycle(out):
    b = Build("bicycle")
    common(b, (0.05, 0.32, 0.36, 1))
    r = 0.335
    fr, re = np.array([0, -0.78, r]), np.array([0, 0.32, r])
    head0, head1 = np.array([0, -0.575, 0.72]), np.array([0, -0.535, 0.86])
    b.node("body")
    b.node("steer", (head0 + head1) / 2)
    b.node("wheel_f", fr, "steer")
    b.node("wheel_r", re)
    b.node("crank", BB)
    seat0 = np.array([0, 0.055, 0.67])
    for a, c, q in (
        (head1 - [0, -0.002, 0.03], seat0, 0.016),
        (head0 + [0, 0.003, 0.02], BB, 0.019),
        (BB, seat0, 0.0165),
        (head0, head1, 0.021),
    ):
        b.tube("body", "paint", [a, c], q, 12)
    b.tube("body", "metal", [seat0, [0, 0.092, 0.800]], 0.0125, 10)
    for sg in (1, -1):
        m = [sg, 1, 1]
        b.tube(
            "body",
            "paint",
            np.array([BB + [0.022, 0.01, 0], [0.050, 0.16, r - 0.01], re + [0.058, 0, 0]]) * m,
            0.0095,
            8,
            smooth=10,
        )
        b.tube(
            "body",
            "paint",
            np.array([seat0 + [0.012, 0.01, -0.02], [0.046, 0.17, 0.53], re + [0.058, 0, 0]]) * m,
            0.0080,
            8,
            smooth=10,
        )
        b.tube(
            "steer",
            "paint",
            np.array([head0 + [0.028, -0.005, -0.03], [0.050, -0.655, 0.55], fr + [0.055, 0.0, 0]]) * m,
            0.0115,
            9,
            smooth=12,
        )
    b.box("steer", "paint", head0 + [0, -0.004, -0.03], [0.085, 0.045, 0.035])
    stem = np.array([0, GRIP[1] - 0.012, GRIP[2] - 0.02])
    b.tube("steer", "metal", [head1, [0, -0.515, 0.955], stem], 0.0125, 10, smooth=10)
    bars(b, GRIP, stem)
    # saddle
    n = 9
    t = np.linspace(0, 1, n)
    V = []
    for q in t:
        w = np.interp(q, [0, 0.35, 0.8, 1], [0.020, 0.030, 0.074, 0.060])
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        V.append(np.c_[np.cos(a) * w, np.full(16, -0.045 + 0.255 * q), SEAT[2] - 0.018 + np.sin(a) * 0.016 + 0.008 * q])
    v = np.r_[np.concatenate(V), [[0, -0.050, SEAT[2] - 0.018], [0, 0.216, SEAT[2] - 0.010]]]
    f = np.r_[
        acc.grid(16, n),
        [[n * 16, (j + 1) % 16, j] for j in range(16)],
        [[n * 16 + 1, (n - 1) * 16 + j, (n - 1) * 16 + (j + 1) % 16] for j in range(16)],
    ]
    b.put("body", "seat", v, f)
    for w, c in (("wheel_f", fr), ("wheel_r", re)):
        a = np.arange(48) / 48 * 2 * np.pi
        ring = lambda q: c + np.c_[0 * a, np.cos(a) * q, np.sin(a) * q]
        b.tube(w, "dark", ring(r - 0.020), 0.020, 8, True)
        b.tube(w, "metal", ring(r - 0.044), 0.0085, 6, True)
        b.lathe(
            w,
            "metal",
            [(-0.05, 0.001), (-0.05, 0.012), (-0.035, 0.022), (0.035, 0.022), (0.05, 0.012), (0.05, 0.001)],
            c,
            16,
        )
        for i in range(24):
            q, d = i / 24 * 2 * np.pi, (0.35 if i % 4 < 2 else -0.35)
            b.tube(
                w,
                "metal",
                [
                    c + [0.028 * (1 if i % 2 else -1), np.cos(q + d) * 0.02, np.sin(q + d) * 0.02],
                    c + [0, np.cos(q) * (r - 0.046), np.sin(q) * (r - 0.046)],
                ],
                0.0013,
                4,
            )
    # drive: chainring and chain on the right, cranks half a turn apart
    X = -0.045
    ring = [(X - 0.003, 0.001), (X - 0.003, 0.092), (X + 0.003, 0.092), (X + 0.003, 0.001)]
    b.lathe("crank", "metal", ring, BB, 36)
    b.lathe(
        "wheel_r", "metal", [(X - 0.003, 0.001), (X - 0.003, 0.042), (X + 0.003, 0.042), (X + 0.003, 0.001)], re, 24
    )
    b.tube("crank", "metal", [BB + [-0.075, 0, 0], BB + [0.075, 0, 0]], 0.016, 10)
    u = (re - BB) / np.linalg.norm(re - BB)
    w = np.array([0, -u[2], u[1]])
    a1, a2 = np.linspace(np.pi / 2, 3 * np.pi / 2, 14), np.linspace(-np.pi / 2, np.pi / 2, 10)
    ch = np.r_[
        [BB + u * np.cos(q) * 0.094 + w * np.sin(q) * 0.094 for q in a1],
        [re + u * np.cos(q) * 0.044 + w * np.sin(q) * 0.044 for q in a2],
    ]
    b.tube("body", "dark", ch + [X, 0, 0], 0.0045, 5, True)
    for sg, nm in ((1, "l"), (-1, "r")):
        e = BB + [sg * 0.075, 0, sg * CRANK]
        b.tube("crank", "metal", [BB + [sg * 0.068, 0, 0], e], 0.011, 8)
        b.node("pedal_" + nm, e + [sg * 0.05, 0, 0], "crank")
        b.box("pedal_" + nm, "dark", e + [sg * 0.055, 0, 0], [0.085, 0.085, 0.020], (6, 6), 0, 20, 7)
    for c, q, m in ((np.array([0, -0.556, 0.935]), 0.024, "lamp"), (np.array([0, 0.115, 0.735]), 0.017, "tail")):
        b.box("steer" if m == "lamp" else "body", m, c, [q * 2, q * 1.6, q * 2], (2.5, 2.5), 0, 16, 7)
    # mudguard over the rear wheel, side stand
    a = np.linspace(0.15, 2.5, 18)
    path = re + np.c_[0 * a, np.cos(a) * (r + 0.022), np.sin(a) * (r + 0.022)]
    nr = np.c_[0 * a, np.cos(a), np.sin(a)]
    import gear

    v, f = gear.ribbon(path, np.tile([1.0, 0, 0], (18, 1)), 0.055, nr, 0.004)
    b.put("body", "paint", v, f)
    b.save(out)


def motorcycle(out):
    b = Build("motorcycle")
    common(b, (0.62, 0.05, 0.04, 1))
    r = 0.315
    fr, re = np.array([0, -0.80, r]), np.array([0, 0.66, r])
    head = np.array([0, -0.50, 0.86])
    b.node("body")
    b.node("steer", head)
    b.node("wheel_f", fr, "steer")
    b.node("wheel_r", re)
    for w, c, tw in (("wheel_f", fr, 0.050), ("wheel_r", re, 0.070)):
        b.lathe(
            w,
            "dark",
            [
                (-tw * 0.7, r * 0.70),
                (-tw, r * 0.80),
                (-tw * 0.85, r * 0.94),
                (0, r),
                (tw * 0.85, r * 0.94),
                (tw, r * 0.80),
                (tw * 0.7, r * 0.70),
            ],
            c,
            44,
        )
        b.lathe(
            w,
            "metal",
            [(-tw * 0.7, r * 0.72), (-tw * 0.5, r * 0.66), (tw * 0.5, r * 0.66), (tw * 0.7, r * 0.72)],
            c,
            44,
        )
        b.lathe(w, "metal", [(-0.07, 0.001), (-0.07, 0.030), (0.07, 0.030), (0.07, 0.001)], c, 18)
        for i in range(6):
            q = i / 6 * 2 * np.pi
            b.tube(
                w,
                "metal",
                [c + [0, np.cos(q) * 0.025, np.sin(q) * 0.025], c + [0, np.cos(q) * r * 0.68, np.sin(q) * r * 0.68]],
                [0.020, 0.014],
                7,
            )
        for sg in (1, -1):
            b.lathe(
                w,
                "metal",
                [
                    (sg * tw * 1.02, 0.045),
                    (sg * tw * 1.02, 0.115),
                    (sg * (tw * 1.02 + 0.004), 0.115),
                    (sg * (tw * 1.02 + 0.004), 0.045),
                ],
                c,
                30,
            )
    # tank, seat, tail
    b.box("body", "paint", [0, -0.235, 0.800], [0.25, 0.46, 0.21], (2.8, 3.0), 7, 32, 15)
    b.tube("body", "metal", [[0, -0.30, 0.895], [0, -0.30, 0.915]], 0.028, 14)
    b.box("body", "seat", [0, 0.20, SEAT[2] - 0.045], [0.235, 0.52, 0.095], (3.2, 3.5), 0, 28, 11)
    b.box("body", "seat", [0, 0.42, SEAT[2] - 0.005], [0.20, 0.24, 0.090], (3, 3), -8, 24, 9)
    b.box("body", "paint", [0, 0.50, 0.755], [0.19, 0.42, 0.10], (3, 3), -14, 26, 9)
    b.box("body", "tail", [0, 0.725, 0.800], [0.11, 0.030, 0.045], (4, 4), 0, 16, 7)
    # engine: crankcase, two leaning cylinders with fins, covers
    b.box("body", "dark", [0, 0.00, 0.375], [0.27, 0.44, 0.24], (3.5, 4), 0, 28, 11)
    for a, y in ((-24, -0.10), (30, 0.08)):
        t = np.radians(a)
        ax = np.array([0, np.sin(t), np.cos(t)])
        c = np.array([0, y, 0.47])
        b.tube("body", "dark", [c, c + ax * 0.20], 0.060, 18)
        for i in range(6):
            p = c + ax * (0.045 + i * 0.026)
            b.tube("body", "metal", [p, p + ax * 0.009], 0.083, 20)
        b.box("body", "metal", c + ax * 0.215, [0.15, 0.13, 0.055], (4, 4), -a, 20, 7)
    for sg in (1, -1):
        b.lathe(
            "body",
            "metal",
            [(sg * 0.125, 0.10), (sg * 0.155, 0.095), (sg * 0.168, 0.060), (sg * 0.170, 0.001)],
            [0, 0.02, 0.37],
            26,
        )
        m = np.array([sg, 1, 1])
        b.tube(
            "body",
            "dark",
            np.array(
                [
                    [0.075, -0.47, 0.80],
                    [0.115, -0.36, 0.52],
                    [0.115, -0.22, 0.27],
                    [0.105, 0.24, 0.27],
                    [0.10, 0.26, 0.52],
                    [0.085, 0.50, 0.70],
                ]
            )
            * m,
            0.017,
            9,
            smooth=26,
        )
        b.tube(
            "body",
            "dark",
            np.array([[0.105, 0.22, 0.38], [0.115, 0.45, 0.33], [0.110, 0.66, r]]) * m,
            0.022,
            9,
            smooth=10,
        )
        b.tube("body", "metal", np.array([[0.115, 0.46, 0.35], [0.108, 0.40, 0.70]]) * m, 0.014, 9)
        for i in range(9):  # spring
            q = np.array([0.1145 - 0.0006 * i, 0.452 - 0.0045 * i, 0.40 + 0.028 * i])
            a = np.arange(12) / 12 * 2 * np.pi
            b.tube("body", "paint", (q + np.c_[np.cos(a) * 0.028, np.sin(a) * 0.028, 0 * a]) * m, 0.0055, 5, True)
        # foot pegs
        b.tube(
            "body", "metal", np.array([[0.11, PEG[1], PEG[2] - 0.022], [0.135, PEG[1], PEG[2] - 0.022]]) * m, 0.013, 8
        )
        b.tube(
            "body",
            "dark",
            np.array([[0.135, PEG[1] - 0.002, PEG[2] - 0.020], [0.245, PEG[1], PEG[2] - 0.020]]) * m,
            0.017,
            9,
        )
        # fork
        b.tube("steer", "metal", np.array([[0.095, -0.495, 0.93], [0.095, -0.655, 0.58]]) * m, 0.019, 10)
        b.tube("steer", "dark", np.array([[0.095, -0.645, 0.60], [0.095, -0.80, r - 0.01]]) * m, 0.027, 11)
    # exhaust on the right
    b.tube(
        "body",
        "metal",
        [[-0.06, -0.19, 0.60], [-0.10, -0.32, 0.50], [-0.13, -0.29, 0.28], [-0.15, 0.10, 0.245], [-0.165, 0.42, 0.30]],
        0.021,
        10,
        smooth=26,
    )
    b.tube(
        "body",
        "metal",
        [[-0.165, 0.38, 0.293], [-0.175, 0.55, 0.335], [-0.185, 0.86, 0.415]],
        [0.030, 0.046, 0.043],
        16,
    )
    b.tube("body", "dark", [[-0.185, 0.858, 0.4145], [-0.1855, 0.868, 0.417]], 0.028, 14)
    # clamps, headlamp, mudguards, clock
    for z, y in ((0.935, -0.497), (0.80, -0.558)):
        b.box("steer", "dark", [0, y, z], [0.245, 0.070, 0.028], (4, 4), 0, 20, 7)
    b.box("steer", "dark", [0, -0.640, 0.845], [0.185, 0.145, 0.185], (2.2, 2.2), 0, 24, 11)
    b.box("steer", "lamp", [0, -0.690, 0.845], [0.158, 0.070, 0.158], (2, 2), 0, 24, 11)
    b.box("steer", "dark", [0, -0.565, 0.985], [0.10, 0.055, 0.075], (2.4, 2.4), 30, 20, 9)
    import gear

    for node, c, a, m in (
        ("steer", fr, np.linspace(0.9, 2.5, 18), "paint"),
        ("body", re, np.linspace(0.35, 2.1, 18), "paint"),
    ):
        nr = np.c_[0 * a, np.cos(a), np.sin(a)]
        v, f = gear.ribbon(
            c + nr * (r + 0.024), np.tile([1.0, 0, 0], (18, 1)), 0.125 if node == "steer" else 0.165, nr, 0.006
        )
        b.put(node, m, v, f)
    for sg in (1, -1):
        b.tube("steer", "dark", np.array([[0.062, -0.79, r * 2 + 0.01], [0.095, -0.715, 0.50]]) * [sg, 1, 1], 0.007, 6)
    stem = np.array([0, GRIP[1] - 0.020, GRIP[2] - 0.045])
    b.tube("steer", "metal", [[0, -0.497, 0.94], stem], 0.018, 10)
    bars(b, GRIP, stem, 0.05)
    for sg in (1, -1):  # mirrors
        b.tube(
            "steer",
            "dark",
            np.array([[0.255, -0.485, 1.025], [0.275, -0.52, 1.12], [0.315, -0.505, 1.165]]) * [sg, 1, 1],
            0.0055,
            6,
            smooth=8,
        )
        b.box(
            "steer", "metal", np.array([0.335, -0.498, 1.185]) * [sg, 1, 1], [0.115, 0.022, 0.072], (2.6, 2.6), 0, 20, 7
        )
    b.save(out)


def scooter(out):
    b = Build("scooter")
    common(b, (0.10, 0.55, 0.42, 1))
    r = 0.112
    fr, re = np.array([0, -0.545, r]), np.array([0, 0.465, r])
    foot, neck = np.array([0, -0.480, 0.215]), np.array([0, SGRIP[1] - 0.008, SGRIP[2] - 0.01])
    b.node("body")
    b.node("steer", foot)
    b.node("wheel_f", fr, "steer")
    b.node("wheel_r", re)
    b.box("body", "dark", [0, 0.015, DECK - 0.034], [0.178, 0.68, 0.066], (6, 6), 0, 36, 9)
    b.box("body", "paint", [0, 0.015, DECK - 0.050], [0.186, 0.70, 0.030], (6, 6), 0, 36, 7)
    for i in range(9):  # grip tape ribs
        b.box("body", "seat", [0, -0.24 + i * 0.064, DECK - 0.0045], [0.135, 0.030, 0.005], (6, 4), 0, 16, 5)
    b.tube(
        "body", "paint", [[0, -0.30, DECK - 0.042], [0, -0.40, DECK - 0.020], foot], [0.034, 0.030, 0.028], 12, smooth=0
    )
    b.tube("steer", "dark", [foot - (neck - foot) * 0.03, foot + (neck - foot) * 0.09], 0.034, 14)
    b.tube("steer", "paint", [foot, neck], 0.0215, 14)
    b.box("steer", "dark", foot + (neck - foot) * 0.14, [0.060, 0.070, 0.050], (4, 4), 0, 18, 7)  # folding hinge
    for sg in (1, -1):
        m = np.array([sg, 1, 1])
        b.tube(
            "steer",
            "paint",
            np.array([foot + [0.020, -0.004, -0.02], [0.045, -0.525, 0.20], fr + [0.045, 0, 0]]) * m,
            0.013,
            8,
            smooth=8,
        )
        b.tube(
            "body",
            "paint",
            np.array([[0.060, 0.33, DECK - 0.042], [0.052, 0.41, r + 0.012], re + [0.046, 0, 0]]) * m,
            0.013,
            8,
            smooth=8,
        )
    for w, c in (("wheel_f", fr), ("wheel_r", re)):
        b.lathe(
            w,
            "dark",
            [
                (-0.016, r * 0.62),
                (-0.026, r * 0.74),
                (-0.020, r * 0.93),
                (0, r),
                (0.020, r * 0.93),
                (0.026, r * 0.74),
                (0.016, r * 0.62),
            ],
            c,
            36,
        )
        b.lathe(
            w,
            "metal",
            [
                (-0.020, 0.001),
                (-0.028, r * 0.35),
                (-0.016, r * 0.64),
                (0.016, r * 0.64),
                (0.028, r * 0.35),
                (0.020, 0.001),
            ],
            c,
            30,
        )
        for i in range(5):
            q = i / 5 * 2 * np.pi
            for sg in (1, -1):
                b.box(
                    w,
                    "dark",
                    c + np.array([sg * 0.0235, np.cos(q) * r * 0.42, np.sin(q) * r * 0.42]),
                    [0.006, 0.018, 0.018],
                    (2, 2),
                    0,
                    10,
                    5,
                )
    import gear

    for node, c, a in (("steer", fr, np.linspace(0.7, 2.6, 14)), ("body", re, np.linspace(0.25, 2.3, 14))):
        nr = np.c_[0 * a, np.cos(a), np.sin(a)]
        v, f = gear.ribbon(c + nr * (r + 0.016), np.tile([1.0, 0, 0], (14, 1)), 0.068, nr, 0.005)
        b.put(node, "dark", v, f)
    bars(b, SGRIP, neck, 0.0)
    b.box("steer", "dark", neck + [0, 0.004, 0.018], [0.058, 0.090, 0.030], (4, 4), 14, 20, 7)
    b.box("steer", "lamp", neck + [0, -0.045, -0.055], [0.042, 0.034, 0.042], (2.4, 2.4), 0, 16, 7)
    b.box("body", "tail", re + [0, 0.105, 0.085], [0.045, 0.014, 0.024], (4, 4), 0, 14, 5)
    b.save(out)


def meshes(folder):
    import retarget

    for n, fn in (("bicycle", bicycle), ("motorcycle", motorcycle), ("scooter", scooter)):
        fn(f"{folder}/{n}.glb")
    fits = {c: fit(A.Solver(retarget.Rig(mh.ORDER, mh.PARI, mh.heads(mh.body(c))))) for c in mh.CHAR}
    json.dump(
        dict(
            fit=fits,
            metres_per_crank_turn=METRES_PER_TURN,
            wheel_radius=dict(bicycle=0.335, motorcycle=0.315, scooter=0.112),
            wheelbase=dict(bicycle=1.10, motorcycle=1.46, scooter=1.01),
        ),
        open(f"{folder}/vehicles.json", "w"),
    )
    print(fits)


if __name__ == "__main__":
    meshes(sys.argv[1] if len(sys.argv) > 1 else mh.ROOT + "/models")
