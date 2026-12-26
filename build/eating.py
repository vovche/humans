"""Eating and drinking while standing: a bite, a bowl with a spoon or fork, a drink.

Hands are offsets from their own shoulder in arm lengths, as in the gestures (the character faces -Y).
The game puts the food into the hands: the right one takes the bite, the spoon or the cup, the left
one holds the bowl.
"""

import numpy as np
import author as A

LENGTH_S = 4.4
REST = dict(
    RH=[-0.16, -0.10, -0.95], Rf=[-0.05, -0.15, -1], Rp=[1, 0.15, 0], RF="relaxed", Rw=[0.35],
    LH=[0.16, -0.10, -0.95], Lf=[0.05, -0.15, -1], Lp=[-1, 0.15, 0], LF="relaxed", Lw=[0.35],
    head=[0, 0, 0], chest=[0, 0, 0], pel=[0, 0, 0], RE=[-0.45, 0.75, -0.55], LE=[0.45, 0.75, -0.55],
)  # fmt: skip
GRIP = (0.2, 0.45, 0.55, 0.6, 0.65)


def right(at, fingers, palm, **more):
    return dict(RH=at, Rf=fingers, Rp=palm, RF=GRIP, Rw=[1.0], RE=[-0.8, 0.1, -0.7], **more)


def track(keys):
    "Keys over the resting pose: (time, changes); what a key leaves out stays as at rest."
    # The prop is already held on the first frame and remains held until it disappears.
    T = A.Track(LENGTH_S)
    for t, changes in keys:
        T.key(t, **{**REST, **changes})
    return T


def glass(angle, centre, pitch):
    # Fingers point forward, palm inward. Roll about the palm normal to tip the rim.
    a = np.radians(angle)
    f = np.array([0, -np.cos(a), np.sin(a)])
    p = np.array([1, 0, 0])
    return right(centre - 0.15 * f - 0.085 * p, f, p, head=[0, pitch, 0])


def bite():
    hold = glass(0, [0.19, -0.62, -0.22], 8)
    mouth = glass(34, [0.395, -0.30, 0.14], 6)
    took = glass(22, [0.32, -0.45, 0.09], -3)
    chew = lambda p: {**hold, "head": [0, p, 0]}
    return track(
        [
            (0.45, hold),
            (0.95, mouth),
            (1.20, {**mouth, "head": [0, 13, 0]}),
            (1.45, took),
            (1.85, chew(-2)),
            (2.05, chew(7)),
            (2.25, chew(-1)),
            (2.75, mouth),
            (3.00, {**mouth, "head": [0, 13, 0]}),
            (3.25, took),
            (3.60, chew(6)),
            (3.80, chew(-2)),
            (4.00, chew(5)),
        ]
    )


def bowl():
    holds = dict(
        LH=[-0.18, -0.48, -0.36], Lf=[-0.8, -0.6, 0], Lp=[0, 0, 1], LF="open", Lw=[1.0],
        LE=[0.8, 0.2, -0.6],
    )  # fmt: skip

    def spoon(tip, direction):
        f = A.unit(np.array(direction))
        p = A.frame(f, np.array([0, 0, -1]))[:, 1]
        return dict(holds, **right(tip - 0.40 * f - 0.045 * p, f, p))

    over = spoon([0.49, -0.57, -0.03], [1, 0, -0.24])
    dip = spoon([0.49, -0.57, -0.24], [1, -0.1, -0.64])
    mouth = spoon([0.39, -0.24, 0.23], [0.78, 0.59, 0.21])
    keys = []
    for i in range(3):
        t = 0.4 + i * 1.3
        keys += [
            (t, {**over, "head": [0, 16, 0]}),
            (t + 0.22, {**dip, "head": [0, 18, 0]}),
            (t + 0.45, {**over, "head": [0, 12, 0]}),
            (t + 0.80, {**mouth, "head": [0, 9, 0]}),
            (t + 1.00, {**mouth, "head": [0, 3, 0]}),
        ]
    return track(keys)


def drink():
    hold = glass(0, [0.21, -0.61, -0.22], 6)
    sip = glass(24, [0.395, -0.35, 0.105], -3)
    deep = glass(60, [0.395, -0.38, 0.22], -14)
    return track(
        [
            (0.45, hold),
            (1.00, sip),
            (1.45, deep),
            (2.00, deep),
            (2.40, hold),
            (2.80, hold),
            (3.20, sip),
            (3.55, deep),
            (3.90, sip),
        ]
    )


def scenes():
    "Name -> (track, loops)"
    return {"eat_bite": (bite(), False), "eat_bowl": (bowl(), False), "drink": (drink(), False)}
