"""Climbing a fire ladder: an in-place loop, the game moves the body up (or plays it backwards).

The climber faces -Y. One cycle takes the body two rungs up: a hand and the opposite foot hold
while the other two reach, so what holds sinks at exactly the speed the body rises.
"""

import numpy as np

import author as A

RUNG_M = 0.32  # between rungs; a game must use the same
CYCLE_M = 2 * RUNG_M  # the body rises this far in one loop
CYCLE_S = 0.9
RAIL_M = 0.22  # rungs ahead of the climber's middle
HAND_M = 1.50  # middle height of a hand's travel above the feet: on a rung when a foot is


def limb(p):
    "Height within [-RUNG_M / 2, RUNG_M / 2] and how far off the rung (0..1) at phase p."
    p %= 1.0
    if p < 0.5:  # reaching up to the next rung but one
        u = p * 2
        u = u * u * (3 - 2 * u)
        return RUNG_M * (u - 0.5), np.sin(np.pi * u)
    return RUNG_M * (0.5 - (p - 0.5) * 2), 0.0


def scenes(s):
    "{clip: (Track, loops)} in metres, the origin below the climber's middle"
    k = s.k
    fz = s.stand["LFt"][2]
    T = A.Track(CYCLE_S)
    for i in range(T.n):
        a = i / (T.n - 1)
        K = {}
        for S, sg, offset in (("L", 1, 0.0), ("R", -1, 0.5)):
            z, off = limb(a + offset)
            K[S + "H"] = [sg * 0.19 * k, -RAIL_M * k + 0.05 + 0.07 * off, HAND_M * k + z]
            K[S + "f"] = [0, -0.55, 0.85]
            K[S + "p"] = [0, -1, -0.3]
            K[S + "F"] = "wheel" if off < 0.3 else "open"
            K[S + "w"] = [1.0]
            K[S + "E"] = [sg * 0.9, 0.5, -0.6]
            # The other diagonal: the left foot goes with the right hand.
            zf, up = limb(a + offset + 0.5)
            K[S + "Ft"] = [sg * 0.13 * k, -(RAIL_M - 0.09) * k + 0.08 * up, fz + 0.22 * k + zf]
            K[S + "Fr"] = [sg * 6, -8, 0]
            K[S + "K"] = [sg * 0.45, -1, 0.3]
        sway = np.sin(2 * np.pi * a)
        T.key(
            i / 30,
            pel=[0.035 * sway * k, 0.03 * k, s.hip + 0.04 * k + 0.012 * np.cos(4 * np.pi * a) * k],
            prot=[5 * sway, 6, 4 * sway],
            chest=[-4 * sway, 4, -3 * sway],
            head=[0, -16, 0],
            **K,
        )
    return {"ladder_climb": (T, True)}
