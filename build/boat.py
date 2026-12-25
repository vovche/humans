"""Rowing boat scenes: climbing in from the side, sitting down, rowing, and the way out.

The frame is the boat amidships, floor at the standing height. The rower faces the stern, which is
this frame's front (-Y); +X is the rower's left. Oar handles follow ROW, which a game must use too.
"""

import numpy as np

import author as A

# Phase of the stroke, s: handle of one oar as (half spread, forward of the hips, height), metres.
ROW_S = 2.0
ROW = {
    0.0: (0.24, 0.56, 0.74),  # catch
    0.25: (0.23, 0.52, 0.80),
    0.85: (0.18, 0.20, 0.82),  # finish
    1.05: (0.19, 0.20, 0.66),  # blades out
    1.6: (0.23, 0.46, 0.64),
    2.0: (0.24, 0.56, 0.74),
}
SEAT_M = 0.42  # height of the pelvis on the thwart
SIDE_M = 1.15  # where somebody stands before climbing in


def seated(s, t):
    "The keys of the rowing pose at phase t of ROW."
    k = s.k
    x, forward, z = ROW[t]
    lean = {0.0: 24, 0.25: 16, 0.85: -10, 1.05: -10, 1.6: 10, 2.0: 24}[t]
    fz = s.stand["LFt"][2]
    return dict(
        pel=[0, 0.04, SEAT_M * k + (0.01 if t in (0.85, 1.05) else 0)],
        prot=[0, lean * 0.6, 0],
        chest=[0, lean * 0.6, 0],
        head=[0, -lean * 0.5, 0],
        LH=[x * k, -forward * k, z * k],
        RH=[-x * k, -forward * k, z * k],
        Lf=[-0.2, -1, -0.1],
        Rf=[0.2, -1, -0.1],
        Lp=[-0.3, 0, -1],
        Rp=[0.3, 0, -1],
        LF="wheel",
        RF="wheel",
        Lw=[1.0],
        Rw=[1.0],
        LE=[0.8, 0.5, -0.5],
        RE=[-0.8, 0.5, -0.5],
        LFt=[0.17 * k, -0.58 * k, fz + 0.04],
        RFt=[-0.17 * k, -0.58 * k, fz + 0.04],
        LFr=[10, -18, 0],
        RFr=[-10, -18, 0],
        LK=[0.15, -0.6, 1.0],
        RK=[-0.15, -0.6, 1.0],
        LS=[0, 0],
        RS=[0, 0],
    )


def standing(s, x, y, yaw, lift=0.0):
    "Upright at (x, y), facing yaw degrees (0 = the stern), hands loose, feet on the floor."
    k = s.k
    a = np.radians(yaw)
    front = np.array([np.sin(a), -np.cos(a)])
    left = np.array([np.cos(a), np.sin(a)])
    at = np.array([x, y])
    fz = s.stand["LFt"][2] + lift
    z = s.hip - 0.03 * k
    hand = lambda side, fwd: [*(at + left * side * 0.27 * k + front * fwd * k), z - 0.06 * k]
    return dict(
        pel=[x, y, z],
        prot=[yaw, 0, 0],
        chest=[0, 4, 0],
        head=[0, 6, 0],
        LH=hand(1, 0.02),
        RH=hand(-1, 0.02),
        LFt=[*(at + left * 0.11 * k), fz],
        RFt=[*(at - left * 0.11 * k), fz],
        LFr=[yaw + 8, 0, 0],
        RFr=[yaw - 8, 0, 0],
        LK=[*front, 0.15],
        RK=[*front, 0.15],
        LE=[*(left * 0.6 - front * 0.5), -0.8],
        RE=[*(-left * 0.6 - front * 0.5), -0.8],
        LF="relaxed",
        RF="relaxed",
        Lw=[0.3],
        Rw=[0.3],
        Lf=[*(front * 0.1), -1],
        Rf=[*(front * 0.1), -1],
        Lp=[*(-left), 0.1],
        Rp=[*left, 0.1],
        LS=[0, 0],
        RS=[0, 0],
    )


def scenes(s):
    "Name -> (track, loops); positions are absolute, in metres of the boat."
    k = s.k
    side = SIDE_M * k
    fz = s.stand["LFt"][2]

    row = A.Track(ROW_S)
    for t in ROW:
        row.key(t, **seated(s, t))

    over = 0.52 * k  # a foot clears the gunwale
    start = standing(s, side, 0.0, -90)
    board = A.Track(2.6)
    board.key(0.0, **start)
    # Weight onto the right foot, the leading one swings over the side.
    lead = standing(s, side * 0.62, 0.0, -90)
    lead.update(LFt=[side * 0.35, 0.14 * k, over], RFt=[side * 0.82, -0.12 * k, fz])
    lead.update(chest=[0, 18, 0], head=[0, 22, 0])
    board.key(0.55, **lead)
    half = standing(s, side * 0.36, 0.0, -90)
    half.update(LFt=[0.06 * k, 0.14 * k, fz], RFt=[side * 0.72, -0.12 * k, fz])
    half.update(chest=[0, 26, 0], head=[0, 20, 0])
    board.key(0.95, **half)
    follow = standing(s, 0.14 * k, 0.0, -80)
    follow.update(RFt=[side * 0.4, -0.12 * k, over], chest=[0, 24, 0])
    board.key(1.35, **follow)
    board.key(1.75, **standing(s, 0.0, 0.0, -10))
    crouch = standing(s, 0.0, 0.05, 0)
    crouch.update(pel=[0, 0.14, 0.62 * k], prot=[0, 20, 0], chest=[0, 26, 0], head=[0, -18, 0])
    board.key(2.15, **crouch)
    board.key(2.6, **seated(s, 0.0))

    leave = A.Track(2.6)
    for name, keys in board.K.items():
        for t, value in keys.items():
            leave.K.setdefault(name, {})[round(2.6 - t, 3)] = value
    return {"row": (row, True), "boat_board": (board, False), "boat_exit": (leave, False)}
