"""Swimming: treading water, breaststroke and crawl, in-place loops.

The origin is below the swimmer; the water surface is WATER hip heights above it, so that the pelvis
of somebody treading water stays at its standing height. A game puts the origin that far under the
surface and moves it; the swimmer faces -Y.
"""

import numpy as np

import author as A

WATER = 1.45  # water surface above the origin, hip heights; a game must use the same
TREAD_S = 1.6
STROKE_S = 1.6
CRAWL_S = 1.2
TWO_PI = 2 * np.pi


def tread(s):
    "Upright: hands scull at the surface, the legs make alternating circles (eggbeater)."
    k = s.k
    water = WATER * s.hip
    T = A.Track(TREAD_S)
    for i in range(T.n):
        t = i / (T.n - 1)
        K = {}
        for S, sg, offset in (("L", 1, 0.0), ("R", -1, 0.5)):
            a = TWO_PI * t
            out = np.sin(a)
            # Sculling: out with the palms turned a little out, back in with them turned in.
            K[S + "H"] = [sg * (0.36 + 0.15 * out) * k, -(0.34 - 0.06 * out) * k, water - 0.14 * k]
            K[S + "f"] = [sg * (0.25 + 0.3 * out), -1, 0]
            K[S + "p"] = [sg * 0.5 * np.cos(a), 0, -1]
            K[S + "F"] = "flat"
            K[S + "w"] = [1.0]
            K[S + "E"] = [sg * 1.0, 0.2, -0.3]
            b = TWO_PI * (t + offset)
            K[S + "Ft"] = [
                sg * (0.2 + 0.11 * np.cos(b)) * k,
                -(0.16 + 0.17 * np.sin(b)) * k,
                (0.3 + 0.08 * np.sin(b + 1.2)) * k,
            ]
            K[S + "Fr"] = [sg * 25, 25 + 15 * np.sin(b), 0]
            K[S + "K"] = [sg * 0.75, -1, 0.1]
        bob = np.sin(2 * TWO_PI * t)
        T.key(
            i / 30,
            pel=[0.015 * np.sin(TWO_PI * t) * k, 0.02 * k, s.hip - 0.03 * k + 0.025 * bob * k],
            prot=[3 * np.sin(TWO_PI * t), 9, 0],
            chest=[-3 * np.sin(TWO_PI * t), 5, 0],
            head=[0, -12, 0],
            **K,
        )
    return T


def hands(x, forward, height, finger, palm, elbow, water, k):
    "Both hands of a symmetric stroke."
    K = {}
    for S, sg in (("L", 1), ("R", -1)):
        K[S + "H"] = [sg * x * k, -forward * k, water + height * k]
        K[S + "f"] = [sg * finger[0], finger[1], finger[2]]
        K[S + "p"] = [sg * palm[0], palm[1], palm[2]]
        K[S + "F"] = "flat"
        K[S + "w"] = [1.0]
        K[S + "E"] = [sg * elbow[0], elbow[1], elbow[2]]
    return K


def feet(x, back, height, turn, point, knee, water, k):
    "Both feet of a frog kick."
    K = {}
    for S, sg in (("L", 1), ("R", -1)):
        K[S + "Ft"] = [sg * x * k, back * k, water + height * k]
        K[S + "Fr"] = [sg * turn, point, 0]
        K[S + "K"] = [sg * knee[0], knee[1], knee[2]]
    return K


def breaststroke(s):
    "Glide with the arms forward, pull and breathe, draw the heels up, kick and shoot forward."
    k = s.k
    water = WATER * s.hip
    T = A.Track(STROKE_S)

    def body(t, pitch, rise, neck, arm, leg):
        T.key(
            t,
            pel=[0, 0.12 * k, water + rise * k],
            prot=[0, pitch, 0],
            chest=[0, -8, 0],
            head=[0, neck, 0],
            **arm,
            **leg,
        )

    straight = feet(0.09, 0.93, -0.2, 8, 150, (0.3, 0.1, -1), water, k)
    reach = hands(0.07, 1.04, -0.08, (-0.05, -1, 0), (0, 0, -1), (0.9, 0.2, -0.4), water, k)
    for t in (0.0, STROKE_S):
        body(t, 80, -0.12, -55, reach, straight)
    body(
        0.4,
        68,
        -0.14,
        -62,
        hands(0.46, 0.62, -0.24, (0.35, -1, -0.3), (0.5, 0.4, -0.7), (1.0, 0.1, 0.2), water, k),
        straight,
    )
    body(
        0.7,
        55,
        -0.18,
        -52,
        hands(0.11, 0.42, -0.14, (-0.4, -1, 0.3), (-0.8, 0, -0.5), (0.8, 0.3, -0.9), water, k),
        feet(0.19, 0.6, -0.26, 35, 110, (1.0, -0.4, -0.6), water, k),
    )
    body(
        0.95,
        70,
        -0.14,
        -52,
        hands(0.08, 0.78, -0.08, (-0.1, -1, 0.05), (-0.3, 0, -1), (0.9, 0.2, -0.5), water, k),
        feet(0.4, 0.62, -0.3, 45, 90, (1.0, -0.2, -0.4), water, k),
    )
    body(1.2, 80, -0.11, -54, reach, feet(0.27, 0.9, -0.24, 25, 140, (0.6, 0, -0.8), water, k))
    return T


def crawl(s):
    "Front crawl: the arms take turns round, the body rolls, the legs flutter."
    k = s.k
    water = WATER * s.hip
    T = A.Track(CRAWL_S)
    for i in range(T.n):
        t = i / (T.n - 1)
        K = {}
        for S, sg, offset in (("L", 1, 0.0), ("R", -1, 0.5)):
            u = (t + offset) % 1.0
            if u < 0.55:  # pull under water, from far ahead to the hip
                v = u / 0.55
                forward = 0.98 - 1.08 * v
                height = -0.1 - 0.42 * np.sin(np.pi * v)
                x = 0.15 - 0.04 * np.sin(np.pi * v)
                finger = [0, -1 + v, -0.25 - 0.7 * v]
                palm = [0, 0.4 + 0.6 * np.sin(np.pi * v), -1 + v]
            else:  # recovery over the water, elbow high
                v = (u - 0.55) / 0.45
                w = v * v * (3 - 2 * v)
                forward = -0.1 + 1.08 * w
                height = -0.1 + 0.27 * np.sin(np.pi * v)
                x = 0.15 + 0.3 * np.sin(np.pi * v)
                finger = [0, -w, -1 + w * 0.75]
                palm = [0, 1 - w, -w]
            K[S + "H"] = [sg * x * k, -forward * k, water + height * k]
            K[S + "f"] = finger
            K[S + "p"] = palm
            K[S + "F"] = "flat"
            K[S + "w"] = [0.8]
            K[S + "E"] = [sg * 1.0, 0.1, 0.45]
            beat = np.sin(TWO_PI * (3 * t + offset))
            K[S + "Ft"] = [sg * 0.11 * k, 0.94 * k, water - (0.2 - 0.14 * beat) * k]
            K[S + "Fr"] = [sg * 4, 148 + 14 * beat, 0]
            K[S + "K"] = [sg * 0.15, 0, -1]
        roll = np.sin(TWO_PI * (t + 0.2))
        T.key(
            i / 30,
            pel=[0, 0.12 * k, water - 0.12 * k + 0.012 * np.cos(2 * TWO_PI * t) * k],
            prot=[0, 82, 12 * roll],
            chest=[0, -6, 14 * roll],
            head=[0, -55, -18 * roll],
            **K,
        )
    return T


def scenes(s):
    "{clip: (Track, loops)} in metres"
    return {"swim_idle": (tread(s), True), "swim": (breaststroke(s), True), "swim_fast": (crawl(s), True)}
