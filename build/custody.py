"""Waiting in custody: sitting on a bench, eating there from a bowl, lying on a bunk, rubbing wrists.

Positions are in metres of an adult (scaled by the rig), the character faces -Y and the origin is on
the floor under the pelvis - for `lie_bunk` on the lying surface, with the head towards +Y.
"""

import numpy as np

import author as A

SEAT_M = 0.54  # height of the pelvis on a seat of 0.45 m
LIE_M = 0.11  # height of the pelvis over the surface one lies on
BENCH_S = 6.6
LIE_S = 6.6
EAT_S = 4.4
RUB_S = 3.2


def seated(s, lean=6.0):
    "Keys of somebody on a seat, hands on the thighs."
    k = s.k
    fz = s.stand["LFt"][2]
    return dict(
        pel=[0, 0.02 * k, SEAT_M * k],
        prot=[0, -4, 0],
        chest=[0, lean, 0],
        head=[0, 0, 0],
        LH=[0.13 * k, -0.27 * k, 0.62 * k],
        RH=[-0.13 * k, -0.27 * k, 0.62 * k],
        Lf=[-0.15, -1, -0.25],
        Rf=[0.15, -1, -0.25],
        Lp=[0, 0, -1],
        Rp=[0, 0, -1],
        LF="relaxed",
        RF="relaxed",
        Lw=[0.8],
        Rw=[0.8],
        LE=[0.7, 0.5, -0.5],
        RE=[-0.7, 0.5, -0.5],
        LFt=[0.14 * k, -0.42 * k, fz],
        RFt=[-0.14 * k, -0.42 * k, fz],
        LFr=[9, 0, 0],
        RFr=[-9, 0, 0],
        LK=[0.12, -0.5, 1.0],
        RK=[-0.12, -0.5, 1.0],
        LS=[0, 0],
        RS=[0, 0],
    )


def sit_bench(s):
    T = A.Track(BENCH_S)
    for i, t in enumerate(np.linspace(0, BENCH_S, 7)):
        w = np.sin(i / 6 * 2 * np.pi)
        base = seated(s, 6 + 3 * w)
        base["head"] = [18 * np.sin(i / 6 * 2 * np.pi + 1), 4 + 3 * w, 0]
        T.key(float(t), **base)
    return A.breathe(T)


def sit_eat(s):
    "A bowl held in the left hand over the knees, a spoon in the right: two mouthfuls."
    k = s.k
    grip = (0.2, 0.45, 0.55, 0.6, 0.65)
    bowl = dict(
        LH=[0.06 * k, -0.30 * k, 0.78 * k], Lf=[-0.6, -0.8, 0], Lp=[0, 0.05, 1], LF="open",
        Lw=[1.0], LE=[0.8, 0.3, -0.5], RF=grip, Rw=[1.0], RE=[-0.8, 0.2, -0.5],
    )  # fmt: skip

    def at(hand, fingers, palm, head, lean):
        keys = seated(s, lean)
        keys.update(bowl)
        keys.update(RH=[h * k for h in hand], Rf=fingers, Rp=palm, head=[0, head, 0])
        return keys

    over = at([-0.02, -0.34, 0.86], [0.55, -0.6, -0.4], [0, 0.1, -1], 16, 14)
    dip = at([0.0, -0.32, 0.81], [0.55, -0.55, -0.55], [0.2, 0.1, -1], 19, 16)
    mouth = at([-0.04, -0.20, 1.05], [0.6, 0.25, 0.7], [0, 0.6, -0.6], 8, 15)
    T = A.Track(EAT_S)
    for i in range(2):
        t = i * 2.2
        for when, keys in ((0, over), (0.35, dip), (0.7, over), (1.15, mouth), (1.55, mouth)):
            T.key(t + when, **keys)
    T.key(EAT_S, **over)
    return T


def lie_bunk(s):
    "On the back, the left hand under the head, the right on the belly, one knee up."
    k = s.k
    hip = LIE_M * k
    head = 0.66 * k
    T = A.Track(LIE_S)
    for i, t in enumerate(np.linspace(0, LIE_S, 7)):
        w = np.sin(i / 6 * 2 * np.pi)
        T.key(
            float(t),
            pel=[0, 0, hip],
            prot=[0, -90, 0],
            chest=[0, 1.5 * w, 0],
            head=[7 * w, 22, 0],
            LH=[0.07 * k, head + 0.02 * k, 0.05 * k],
            RH=[-0.02 * k, 0.14 * k, hip + 0.17 * k + 0.008 * w],
            Lf=[-1, 0.3, 0],
            Rf=[1, 0.1, 0],
            Lp=[0, 0, 1],
            Rp=[0, 0, -1],
            LF="relaxed",
            RF="relaxed",
            Lw=[0.7],
            Rw=[0.9],
            LE=[1, 0.2, -0.15],
            RE=[-1, 0, -0.3],
            LFt=[0.13 * k, -0.84 * k, 0.09 * k],
            RFt=[-0.13 * k, -0.52 * k, 0.09 * k],
            LFr=[12, -70, 0],
            RFr=[-8, -10, 0],
            LK=[0.2, 0, 1],
            RK=[-0.1, 0, 1],
            LS=[0, 0],
            RS=[0, 0],
        )
    return T


def rub_wrists(s):
    "Standing: the handcuffs are off, each hand rubs the other wrist."
    k = s.k
    fz = s.stand["LFt"][2]
    T = A.Track(RUB_S)
    for i, t in enumerate(np.linspace(0, RUB_S, 9)):
        turn = np.sin(i * np.pi / 2)
        left = i < 4
        T.key(
            float(t),
            pel=[0, 0, s.hip - 0.02 * k],
            prot=[0, 0, 0],
            chest=[0, 6, 0],
            head=[0, 16, 0],
            LH=[0.05 * k, -0.27 * k, (1.04 if left else 1.0) * k + 0.02 * turn],
            RH=[-0.05 * k, -0.27 * k, (1.0 if left else 1.04) * k - 0.02 * turn],
            Lf=[-1, -0.4, 0.1],
            Rf=[1, -0.4, 0.1],
            Lp=[0, 0.3 * turn, -1 if left else 1],
            Rp=[0, -0.3 * turn, 1 if left else -1],
            LF="relaxed" if left else "grab",
            RF="grab" if left else "relaxed",
            Lw=[1.0],
            Rw=[1.0],
            LE=[0.9, 0.3, -0.5],
            RE=[-0.9, 0.3, -0.5],
            LFt=[0.11 * k, 0.04 * k, fz],
            RFt=[-0.11 * k, 0.04 * k, fz],
            LFr=[7, 0, 0],
            RFr=[-7, 0, 0],
            LK=[0, -1, 0.1],
            RK=[0, -1, 0.1],
            LS=[0, 0],
            RS=[0, 0],
        )
    return T


def scenes(s):
    "Name -> (track, loops)"
    return {
        "sit_bench": (sit_bench(s), True),
        "sit_eat": (sit_eat(s), False),
        "lie_bunk": (lie_bunk(s), True),
        "rub_wrists": (rub_wrists(s), False),
    }
