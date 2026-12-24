"""Stylised sedan with a working driver door, matched to the contact points used by the car animations."""

import numpy as np, json, glb, acc, mh, garments as G, author as A, os, sys

C = A.CAR
W = 0.90


def build(out):
    g = glb.GLB()
    mats = dict(
        paint=g.material("car_paint", (0.62, 0.05, 0.04, 1), 0.28, 0.25, double=True),
        dark=g.material("car_dark", (0.03, 0.03, 0.035, 1), 0.8, double=True),
        glass=g.material("car_glass", (0.25, 0.32, 0.36, 0.32), 0.05, alpha="BLEND", double=True),
        seat=g.material("car_seat", (0.16, 0.12, 0.10, 1), 0.75),
        rim=g.material("car_rim", (0.7, 0.7, 0.72, 1), 0.3, 0.9),
        lamp=g.material("car_lamp", (1.0, 0.95, 0.82, 1), 0.1),
        tail=g.material("car_tail", (0.6, 0.02, 0.02, 1), 0.2),
        chrome=g.material("car_chrome", (0.8, 0.8, 0.8, 1), 0.2, 1.0),
    )
    N = {}

    def put(node, m, v, f, smooth=True):
        v = np.asarray(v, float)
        f = np.asarray(f, int)
        v, f = (v, f) if smooth else (v[f].reshape(-1, 3), np.arange(len(f) * 3).reshape(-1, 3))
        n = G.normals(v, f)
        N.setdefault(node, []).append((m, v, f, n))

    y0, y1, zs = C["hinge"][1], C["hinge"][1] + C["door_len"], C["sill"]
    ys = np.r_[
        np.array([-2.12, -2.05, -1.9, -1.6, -1.3, -0.95]),
        y0,
        np.linspace(y0, y1, 6)[1:-1],
        y1,
        np.array([0.85, 1.25, 1.6, 1.9, 2.06, 2.12]),
    ]
    top = lambda y: np.interp(
        y, [-2.12, -2.05, -1.9, -1.0, y0, y1, 1.5, 2.0, 2.12], [0.62, 0.72, 0.80, 0.93, 0.96, 0.97, 0.97, 0.93, 0.80]
    )
    hw = lambda y: np.interp(
        y, [-2.12, -2.05, -1.8, -1.2, 1.4, 1.95, 2.06, 2.12], [0.62, 0.74, 0.84, W, W, 0.85, 0.76, 0.64]
    )
    bot = lambda y: np.interp(y, [-2.12, -1.9, 1.9, 2.12], [0.36, 0.24, 0.24, 0.38])
    prof = [(1.0, -1), (0.985, 0), (1.0, 0.35), (1.0, 0.62), (0.985, 0.80), (0.955, 0.93), (0.92, 1.0)]
    rows = []
    for y in ys:
        t, b, w = top(y), bot(y), hw(y)
        zz = [b, zs if b < zs - 0.02 else b + 0.05] + [zs + (t - zs) * q for _, q in prof[2:]]
        rows.append([[w * (a if i else 0.93), y, z] for i, ((a, _), z) in enumerate(zip(prof, zz))])
    S = np.array(rows)
    nr, nc = S.shape[:2]
    for sd in (1, -1):
        for i in range(nr - 1):
            for j in range(nc - 1):
                door = ys[i] >= y0 - 1e-6 and ys[i + 1] <= y1 + 1e-6 and j >= 1
                wc = [-1.42, 1.36]
                yc = (ys[i] + ys[i + 1]) / 2
                q = np.array([S[i, j], S[i + 1, j], S[i + 1, j + 1], S[i, j + 1]]) * [sd, 1, 1]
                N.setdefault(("door_l" if door and sd > 0 else "body"), [])
                side[("door_l" if door and sd > 0 else "body")].append(q if sd > 0 else q[::-1])
    for k, Lq in side.items():
        v = np.concatenate(Lq)
        u, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
        i = inv.reshape(-1, 4)
        put(k, "paint", u, np.r_[i[:, [0, 1, 2]], i[:, [0, 2, 3]]])
    side["body"].clear()
    side["door_l"].clear()

    # hood, trunk, bumpers
    def deck(a, b, node="body", m="paint", n=9, rise=0.03):
        yy = [y for y in ys if a - 1e-6 <= y <= b + 1e-6]
        x = np.linspace(-1, 1, n)
        v = np.array([[xx * hw(y) * 0.92, y, top(y) + rise * (1 - xx * xx)] for y in yy for xx in x])
        put(node, m, v, acc.grid(n, len(yy), False)[:, ::-1])

    deck(-2.12, y0 + 0.0)
    deck(1.25, 2.12)

    def cap(y, s):
        i = 0 if s < 0 else nr - 1
        e = S[i]
        v = np.r_[e, e[::-1] * [-1, 1, 1]]
        v = np.r_[v, [v.mean(0)]]
        n = len(v) - 1
        put("body", "paint", v, [[n, j, (j + 1) % n][:: (1 if s < 0 else -1)] for j in range(n)])

    cap(ys[0], -1)
    cap(ys[-1], 1)
    box = lambda x0, x1, y0_, y1_, z0, z1: (
        np.array([[x, y, z] for x in (x0, x1) for y in (y0_, y1_) for z in (z0, z1)]),
        np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
        ),
    )

    def rbox(node, m, x0, x1, ya, yb, z0, z1, tilt=0, r=0.35, piv=None):
        th = np.linspace(0, np.pi, 9)[:, None]
        ph = np.linspace(0, 2 * np.pi, 20, endpoint=False)[None]
        e = lambda a: np.sign(a) * np.abs(a) ** r
        v = np.stack(
            [
                e(np.sin(th)) * e(np.cos(ph)) * (x1 - x0) / 2,
                e(np.sin(th)) * e(np.sin(ph)) * (yb - ya) / 2,
                np.broadcast_to(e(np.cos(th)), (9, 20)) * (z1 - z0) / 2,
            ],
            -1,
        ).reshape(-1, 3)
        c = np.array([(x0 + x1) / 2, (ya + yb) / 2, (z0 + z1) / 2])
        a = np.radians(tilt)
        M = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        p = np.array(piv) - c if piv is not None else 0
        v = (v - p) @ M.T + p
        put(node, m, v + c, acc.grid(20, 9)[:, ::-1])

    # greenhouse
    zb = 0.96
    zr = C["roof"]
    R_ = [(-0.62, 1.0), (-0.02, 0)]
    A0, A1 = np.array([0.80, -0.78, 0.95]), np.array([0.60, -0.12, zr - 0.03])
    B0, B1 = np.array([0.84, y1 + 0.02, 0.97]), np.array([0.63, y1 - 0.02, zr - 0.02])
    D0, D1 = np.array([0.78, 1.42, 0.97]), np.array([0.58, 0.98, zr - 0.04])
    for sd in (1, -1):
        m = np.array([sd, 1, 1])
        fl = lambda f: f if sd > 0 else f[:, ::-1]
        for a, b, r in ((A0, A1, 0.030), (B0, B1, 0.034), (D0, D1, 0.05)):
            v, f = acc.tube(np.array([a, (a + b) / 2 + [0.018, 0, 0], b]), r, 8)
            put("body", "paint", v * m, fl(f))
        v, f = acc.tube(np.array([A1, [0.625, 0.15, zr + 0.0], B1, D1]), 0.028, 8)
        put("body", "paint", v * m, fl(f))
        dg = "door_l" if sd > 0 else "body"
        w0, w1 = np.array([0.835, y0 - 0.02, 0.965]), np.array([0.62, -0.13, zr - 0.045])
        q = np.array([w0, [0.845, y1 - 0.02, 0.975], [0.635, y1 - 0.04, zr - 0.05], w1]) * m
        put(dg, "glass", q, [[0, 1, 2], [0, 2, 3]])
        q = (
            np.array(
                [[0.845, y1 + 0.05, 0.975], [0.79, 1.38, 0.975], [0.59, 0.97, zr - 0.06], [0.635, y1 + 0.03, zr - 0.05]]
            )
            * m
        )
        put("body", "glass", q, [[0, 1, 2], [0, 2, 3]])
    x = np.linspace(-1, 1, 9)
    roof = np.array(
        [
            [xx * w, y, z + 0.035 * (1 - xx * xx)]
            for y, z, w in (
                (-0.13, zr - 0.03, 0.61),
                (0.15, zr + 0.0, 0.635),
                (0.45, zr, 0.635),
                (0.98, zr - 0.035, 0.59),
            )
            for xx in x
        ]
    )
    put("body", "paint", roof, acc.grid(9, 4, False)[:, ::-1])
    ws = lambda a, b: np.array(
        [
            [xx * p[0], p[1] + q_ * (1 - xx * xx), p[2] + 0.02 * (1 - xx * xx)]
            for p, q_ in ((a, -0.07), (b, -0.02))
            for xx in x
        ]
    )
    put("body", "glass", ws(A0, A1), acc.grid(9, 2, False)[:, ::-1])
    put(
        "body",
        "glass",
        np.array([[xx * p[0], p[1] + 0.05 * (1 - xx * xx), p[2] + 0.02 * (1 - xx * xx)] for p in (D0, D1) for xx in x]),
        acc.grid(9, 2, False),
    )
    # interior
    put("body", "dark", *box(-0.80, 0.80, y0 - 0.35, 1.35, 0.27, 0.31), smooth=False)
    put("body", "dark", *box(-0.80, 0.80, y0 - 0.36, y0 - 0.30, 0.27, 0.93), smooth=False)
    put("body", "dark", *box(-0.84, 0.84, -0.86, -0.66, 0.70, 0.96), smooth=False)
    rbox("body", "dark", -0.82, 0.82, -0.80, -0.50, 0.72, 0.92)
    put("body", "dark", *box(-0.085, 0.085, -0.55, 0.5, 0.30, 0.52), smooth=False)
    put("body", "dark", *box(-0.84, 0.84, 1.28, 1.34, 0.3, 0.97), smooth=False)
    for sx in (C["seat"][0], -C["seat"][0]):
        rbox("body", "seat", sx - 0.24, sx + 0.24, -0.16, 0.34, 0.33, C["seat"][2] - 0.055, 4)
        rbox("body", "seat", sx - 0.235, sx + 0.235, 0.30, 0.44, 0.42, 1.03, -14, piv=[sx, 0.36, 0.42])
        rbox("body", "seat", sx - 0.12, sx + 0.12, 0.47, 0.55, 1.03, 1.22, -12)
    rbox("body", "seat", -0.72, 0.72, 0.72, 1.18, 0.32, 0.50, 4)
    rbox("body", "seat", -0.72, 0.72, 1.10, 1.24, 0.42, 1.0, -14)
    # steering wheel, separate node so it can turn
    wc = np.array(C["wheel"])
    a = np.arange(28) / 28 * 2 * np.pi
    t = np.radians(C["wheel_tilt"])
    ex = np.array([1, 0, 0])
    eu = np.array([0, np.sin(t), np.cos(t)])
    ring = np.outer(np.cos(a), ex) * C["wheel_r"] + np.outer(np.sin(a), eu) * C["wheel_r"]
    v, f = acc.tube(ring, 0.013, 8, True)
    put("steering_wheel", "dark", v, f)
    nrm = np.cross(ex, eu)
    for an in (0, np.pi, -np.pi / 2):
        put(
            "steering_wheel",
            "dark",
            *acc.tube(np.array([[0, 0, 0] - nrm * 0, (np.cos(an) * ex + np.sin(an) * eu) * C["wheel_r"]]), 0.012, 6),
        )
    put("steering_wheel", "dark", *acc.tube(np.array([-nrm * 0.02, nrm * 0.02]), 0.05, 12))
    put("body", "dark", *acc.tube(np.array([wc, wc + [0, -0.26, -0.10]]), 0.03, 8))
    # door inner skin, handles, mirror
    put("door_l", "dark", *box(0.80, 0.835, y0 + 0.03, y1 - 0.03, zs + 0.02, 0.94), smooth=False)
    h = np.array(C["handle"])
    put(
        "door_l",
        "chrome",
        *acc.tube(
            np.array([h + [-0.03, 0.07, 0], h + [0, 0.05, 0], h + [0, -0.05, 0], h + [-0.03, -0.07, 0]]), 0.010, 6
        ),
    )
    ih = np.array(C["inner_handle"])
    put(
        "door_l",
        "dark",
        *acc.tube(
            np.array([ih + [0.03, 0.09, 0], ih + [0, 0.06, 0], ih + [0, -0.06, 0], ih + [0.03, -0.09, 0]]), 0.014, 6
        ),
    )
    put(
        "body",
        "chrome",
        *acc.tube(
            np.array([h + [-0.03, 0.07, 0], h + [0, 0.05, 0], h + [0, -0.05, 0], h + [-0.03, -0.07, 0]]) * [-1, 1, 1],
            0.010,
            6,
        ),
    )
    rbox("door_l", "paint", 0.90, 1.08, y0 - 0.02, y0 + 0.08, 0.96, 1.08)
    rbox("body", "paint", -1.08, -0.90, y0 - 0.02, y0 + 0.08, 0.96, 1.08)
    for sd in (1, -1):
        rbox("body", "lamp", sd * 0.62 - 0.13, sd * 0.62 + 0.13, -2.13, -1.98, 0.60, 0.72)
        rbox("body", "tail", sd * 0.62 - 0.14, sd * 0.62 + 0.14, 2.0, 2.13, 0.72, 0.84)
        for y in (-1.42, 1.36):
            a = np.linspace(0, np.pi, 15)
            q = np.array(
                [
                    [sd * x_, y + np.cos(t_) * r, 0.33 + np.sin(t_) * r]
                    for x_, r in ((0.905, 0.41), (0.915, 0.385), (0.70, 0.375))
                    for t_ in a
                ]
            )
            f = acc.grid(15, 3, False)
            put("body", "dark", q, f if sd > 0 else f[:, ::-1])
            q = np.r_[
                [[sd * 0.904, y, 0.33]], [[sd * 0.904, y + np.cos(t_) * 0.40, 0.33 + np.sin(t_) * 0.40] for t_ in a]
            ]
            put("body", "dark", q, [[0, j + 1, j + 2] for j in range(14)])
    rbox("body", "dark", -0.66, 0.66, -2.10, -1.86, 0.30, 0.66)
    rbox("body", "dark", -0.55, 0.55, -2.14, -2.02, 0.42, 0.56)
    rbox("body", "dark", -0.80, 0.80, -2.17, -1.98, 0.27, 0.40)
    rbox("body", "dark", -0.80, 0.80, 1.98, 2.17, 0.28, 0.42)
    put("body", "chrome", *box(-0.22, 0.22, 2.125, 2.14, 0.52, 0.62), smooth=False)

    def wheel():
        n = 28
        a = np.arange(n) / n * 2 * np.pi
        pr = [(-0.10, 0.20), (-0.11, 0.29), (-0.085, 0.325), (0, 0.33), (0.085, 0.325), (0.11, 0.29), (0.10, 0.20)]
        v = np.concatenate([np.c_[np.full(n, x_), np.cos(a) * r, np.sin(a) * r] for x_, r in pr])
        put("W", "dark", v, acc.grid(n, 7))
        pr = [(0.085, 0.205), (0.06, 0.19), (0.075, 0.07), (0.09, 0.0001)]
        v = np.concatenate([np.c_[np.full(n, x_), np.cos(a) * r, np.sin(a) * r] for x_, r in pr])
        put("W", "rim", v, acc.grid(n, 4))
        for k in range(5):
            b = k / 5 * 2 * np.pi
            put("W", "rim", *acc.tube(np.array([[0.085, 0, 0], [0.092, np.cos(b) * 0.2, np.sin(b) * 0.2]]), 0.022, 6))

    wheel()
    W_ = N.pop("W")
    gl = lambda a: np.c_[a[:, 0], a[:, 2], -a[:, 1]]
    nodes = []

    def emit(name, parts, origin, mirror=False):
        P = []
        for m in mats:
            q = [(v, f, n) for k, v, f, n in parts if k == m]
            if not q:
                continue
            o = 0
            V = []
            F = []
            NN = []
            for v, f, n in q:
                V.append(v)
                F.append(f + o)
                NN.append(n)
                o += len(v)
            v, f, n = np.concatenate(V) - origin, np.concatenate(F), np.concatenate(NN)
            if mirror:
                v = v * [-1, 1, 1]
                n = n * [-1, 1, 1]
                f = f[:, ::-1]
            P.append(
                dict(
                    attributes=dict(
                        POSITION=g.acc(gl(v).astype("f4"), "VEC3", 34962, mm=True),
                        NORMAL=g.acc(gl(n).astype("f4"), "VEC3", 34962),
                    ),
                    indices=g.acc(f.reshape(-1).astype("u2"), "SCALAR", 34963),
                    material=mats[m],
                )
            )
        g.g["meshes"].append(dict(name=name, primitives=P))
        g.g["nodes"].append(
            dict(name=name, mesh=len(g.g["meshes"]) - 1, translation=gl(np.array([origin], float))[0].tolist())
        )
        nodes.append(len(g.g["nodes"]) - 1)

    N["body"] = [x for x in N["body"] if len(x) == 4]
    N["door_l"] = [x for x in N["door_l"] if len(x) == 4]
    emit("body", N["body"], np.zeros(3))
    emit("door_l", N["door_l"], np.array([*C["hinge"], 0.0]))
    emit("steering_wheel", N["steering_wheel"], np.zeros(3))
    g.g["nodes"][nodes[-1]]["translation"] = gl(wc[None])[0].tolist()
    for n_, x_, y_ in (
        ("wheel_fl", 0.79, -1.42),
        ("wheel_fr", -0.79, -1.42),
        ("wheel_rl", 0.79, 1.36),
        ("wheel_rr", -0.79, 1.36),
    ):
        emit(n_, W_, np.zeros(3), x_ < 0)
        g.g["nodes"][nodes[-1]]["translation"] = gl(np.array([[x_, y_, 0.33]]))[0].tolist()
    g.g["nodes"].append(dict(name="car", children=nodes))
    g.g["scenes"][0]["nodes"] = [len(g.g["nodes"]) - 1]
    g.save(out)
    json.dump(json.load(open(mh.work("car.json"))), open(out.replace(".glb", ".json"), "w"))
    print("car", os.path.getsize(out))


from collections import defaultdict

side = defaultdict(list)
if __name__ == "__main__":
    build(sys.argv[1])
