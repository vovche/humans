"""Swimwear and light tops for the two adults only. Outlines are drawn in metres on the adult woman and carried to the man by vertex correspondence."""

import numpy as np, mh, garments as G

_V = mh.body("woman")


def coords(m):
    p = m.B @ _V
    m.F["wx"], m.F["wy"], m.F["wz"] = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    return m


def tri(x, z, P, r):
    "signed distance to a rounded triangle"
    p = np.c_[x, z]
    P = np.array(P, float)
    d = np.full(len(p), 9.0)
    s = np.ones(len(p), bool)
    u, w_ = P[1] - P[0], P[2] - P[0]
    o = np.sign(u[0] * w_[1] - u[1] * w_[0])
    for k in range(3):
        a, b = P[k], P[(k + 1) % 3]
        e = b - a
        w = p - a
        t = np.clip((w @ e) / (e @ e), 0, 1)
        d = np.minimum(d, np.linalg.norm(w - t[:, None] * e, axis=1))
        s &= o * (e[0] * w[:, 1] - e[1] * w[:, 0]) > 0
    return np.where(s, -d, d) - r


YM = -0.045


def cup(F):
    return np.where(F["wy"] < YM, tri(F["wx"], F["wz"], [(0.080, 1.272), (0.026, 1.158), (0.122, 1.160)], 0.008), 0.05)


def strap(F, w=0.0055, zf=1.262, zb=1.158, x0=0.080):
    x = x0 - 0.012 * np.clip((F["wz"] - 1.27) / 0.06, 0, 1)
    return np.maximum(np.abs(F["wx"] - x) - w, np.where(F["wy"] < YM, zf, zb) - F["wz"])


def legs(F, front, back):
    "height of the leg opening: (crotch half width, side height, curve) in front and behind"
    x = F["wx"]
    k = np.clip((F["wy"] + 0.045) / 0.05, 0, 1)
    k = k * k * (3 - 2 * k)
    h = lambda c, s, p: 0.771 + (s - 0.771) * np.clip((x - c) / (0.172 - c), 0, 1.1) ** p
    return h(*front) * (1 - k) + h(*back) * k - F["wz"]


def body_side(F):
    return F["wx"] - np.where(F["wz"] > 1.10, 0.150, 0.40)


def brief(F, top, front, back):
    return np.maximum(F["wz"] - top, legs(F, front, back))


def bikini_bottom(F):
    return brief(F, 0.884 + 0.10 * np.clip(F["wx"], 0, 0.17) ** 1.0 * 1.2, (0.022, 0.886, 0.85), (0.022, 0.880, 1.7))


def scoop(F, front, back, w):
    x = F["wx"]
    z0 = np.where(F["wy"] < -0.012, front, back)
    return F["wz"] - (z0 + 0.30 * np.clip(x / w, 0, 1.3) ** 5)


def arm_hole(F, xs):
    return F["wx"] - (xs + (0.158 - xs) * np.clip((1.275 - F["wz"]) / 0.065, 0, 1) ** 1.6)


SHAPES = {  # signed: keep where negative
    "bikini_top": lambda F: np.maximum(
        np.minimum(np.minimum(cup(F), np.abs(F["wz"] - 1.156) - 0.006), strap(F)), body_side(F)
    ),
    "bandeau": lambda F: np.maximum(
        np.maximum(1.138 - F["wz"], F["wz"] - np.where(F["wy"] < YM, 1.262, 1.215)), body_side(F)
    ),
    "croptop": lambda F: np.maximum.reduce([1.095 - F["wz"], scoop(F, 1.238, 1.275, 0.088), arm_hole(F, 0.122)]),
    "camisole": lambda F: np.maximum(
        np.minimum(
            np.maximum(
                F["wz"]
                - np.where(
                    F["wy"] < YM,
                    1.212 + 0.062 * np.clip(F["wx"] / 0.080, 0, 1) ** 1.5 - 0.5 * np.clip(F["wx"] - 0.088, 0, 1),
                    1.215,
                ),
                body_side(F),
            ),
            strap(F, 0.005, 1.255, 1.20),
        ),
        F["leg"] - 0.0,
    ),
    "swimsuit": lambda F: np.maximum.reduce(
        [
            np.minimum(
                np.maximum(scoop(F, 1.232, 1.105, 0.082), arm_hole(F, 0.100)), strap(F, 0.010, 1.25, 1.12, 0.085)
            ),
            legs(F, (0.022, 0.890, 0.8), (0.022, 0.884, 1.7)),
            body_side(F),
        ]
    ),
    "bikini_bottom": bikini_bottom,
    "swimbriefs": lambda F: brief(F, 0.925, (0.036, 0.868, 0.9), (0.036, 0.862, 1.8)),
}
DEF = {
    "bikini_top": dict(o=2.2, sim=0),
    "bandeau": dict(o=2.2, sim=0),
    "croptop": dict(o=2.6, sim=0),
    "camisole": dict(o=5, sim=0),
    "swimsuit": dict(o=1.9, sim=0),
    "bikini_bottom": dict(o=1.4, sim=0),
    "swimbriefs": dict(o=1.9, sim=0),
    "trunks": dict(o=6, leg=14, sim=1, pin=1),
}
SLOT = {
    k: ("bottom", "bikini")
    if k == "bikini_bottom"
    else ("top", "bikini")
    if k == "bikini_top"
    else ("bottom" if k in ("swimbriefs", "trunks") else "top", k)
    for k in DEF
}
FOR = {
    "woman": ["bikini_top", "bandeau", "croptop", "camisole", "swimsuit", "bikini_bottom", "swimbriefs"],
    "man": ["swimbriefs", "trunks"],
}  # adults only
HIDES = {"camisole": ["belly"], "trunks": ["hips"]}
EXTRA = {k: {"short": 1} for k in ("bikini_top", "bandeau", "croptop", "swimsuit")}
EXTRA["swimsuit"]["onepiece"] = 1


def make():
    fine = coords(G.fields(G.subdiv(G.TI)))
    T = {}
    fine = G.clip(fine, np.where((fine.F["arm"] > 0.0) & (fine.F["wx"] > 0.13), 1.0, -1.0))
    # thin straps need a denser mesh
    dense = G.subdiv(fine)
    for k, f in SHAPES.items():
        T[k] = G.clip(dense if k == "bikini_top" else fine, f((dense if k == "bikini_top" else fine).F))
    T["trunks"] = G.cut(G.TI, top=0.075, hem=0.46)
    return T


def torso(c, faces):
    "torso skin without the areas every swimsuit covers: these faces are cut out of the file for good"
    import scipy.sparse as sp

    m = coords(G.fields(G.M(sp.eye(mh.NV).tocsr(), faces, np.zeros((mh.NV, 2)), {})))
    m = G.subdiv(m)
    hole = bikini_bottom(m.F) + 0.011
    if c == "woman":
        hole = np.minimum(hole, np.maximum(cup(m.F) + 0.012, m.F["wz"] - 1.25))
    return G.clip(m, -hole)
