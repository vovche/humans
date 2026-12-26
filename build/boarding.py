"""Adapt the adult car scenes to different cabins before sampling for a reduced rig.

Input is the local joint rotations in GLB axes, pelvis travel in standing hip heights.
The front door uses the same latch-to-hinge direction as a side door turned a quarter
turn. Turn the sitter back to face the windscreen as the pelvis clears the sill.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# Seat lift, forward lean and knee lift in degrees (relative to the saloon).
CABINS = {
    "low": (-0.09, 17, 8),
    "high": (0.16, 6, 26),
    "truck": (0.24, 11, 33),
    "front": (0.03, 20, 14),
    "wing": (-0.04, 10, 8),
}


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def adapt(cabin, clip, names, times, turns, way, rest):
    lift, duck, knee = CABINS.get(cabin, (0.0, 0, 0))
    guest = clip == "carjack_npc"
    # The pull and climb share the seat and the threshold. A thrown driver
    # keeps the original fall and get-up once both feet have left the cabin.
    inside = smooth((1.32 - way[:, 0]) / 0.92)
    crossing = 4 * inside * (1 - inside)

    def rotate(joint, axis, degrees):
        i = names.index(joint)
        delta = Rotation.from_euler(axis, degrees[:, None], degrees=True)
        turns[:, i] = (delta * Rotation.from_quat(turns[:, i])).as_quat()

    # Tuck under the sloping windscreen pillar before crossing the sill.
    if cabin in ("saloon", "low", "wing") and not guest:
        clock = times - (1.33 if clip == "carjack_player" else 0)
        through = smooth((clock - 1.62) / 0.38) * smooth((2.64 - clock) / 0.40)
        way[:, 2] -= 0.15 * through
        way[:, 1] -= (0.085 if cabin == "saloon" else 0.035) * through
    way[:, 1] += lift * inside - 0.003 * duck * crossing
    rotate("Spine", "x", duck * crossing)
    rotate("Neck", "x", -0.45 * duck * crossing)
    leg = "Left" if guest else "Right"
    rotate(leg + "UpLeg", "x", -knee * crossing)
    rotate(leg + "Leg", "x", knee * crossing)
    if cabin == "front":
        rotate("Hips", "y", 90 * inside)
        way[:, 0] -= 0.52 * inside
        way[:, 2] += 0.07 * inside
    feet(cabin, clip, names, times, turns, way, rest)
    if guest:
        return
    # Reach the raised latch and then the inner pull. The wing rises from the roof.
    reach = smooth(times / 0.4) * smooth((1.3 - times) / 0.2)
    close = times - (4.35 if clip == "carjack_player" else 3.02)
    pull = smooth((close + 0.32) / 0.32) * smooth((0.75 - close) / 0.24)
    rise = smooth((times - 0.55) / 0.55)
    wing = cabin == "wing"
    rotate("RightArm", "x", -(95 * rise if wing else 100 * lift) * reach)
    rotate("LeftArm", "x", -(75 * smooth(1 - close / 0.51) if wing else 35 * lift) * pull)


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=1, keepdims=True))


def swing(before, after):
    """Shortest rotation, without introducing an extra thigh twist."""
    a, b = unit(before), unit(after)
    return Rotation.from_quat(np.c_[np.cross(a, b), 1 + (a * b).sum(axis=1)])


def feet(cabin, clip, names, times, turns, way, rest):
    """Step over the sill with each foot in turn. Solve before baking, in hip heights."""
    pelvis = names.index("Hips")
    rest = rest / rest[pelvis, 1]
    root = Rotation.from_quat(turns[:, pelvis])
    guest = clip == "carjack_npc"
    # On the way out the occupant clears the threshold between the grab and fall.
    t = 2.95 - (times - 1.55) * 1.65 if guest else times - (1.33 if clip == "carjack_player" else 0)
    for side, left in (("Left", True), ("Right", False)):
        a, b, c = (names.index(side + bone) for bone in ("UpLeg", "Leg", "Foot"))
        hip = way + rest[pelvis] + root.apply(rest[a] - rest[pelvis])
        thigh = root * Rotation.from_quat(turns[:, a])
        shin = thigh * Rotation.from_quat(turns[:, b])
        shoe = shin * Rotation.from_quat(turns[:, c])
        u, v = thigh.apply(rest[b] - rest[a]), shin.apply(rest[c] - rest[b])
        ankle = hip + u + v
        weight = smooth((t - 1.55) / 0.32)[:, None]
        if cabin == "front":
            # The pedals face across the source clip. Keep the feet between the
            # wheel housings as the sitter turns, instead of sweeping a side arc.
            start = 2.04 if left else 1.62
            lift = smooth((t - start) / 0.26)
            step = smooth((t - start - 0.12) / 0.45)
            lower = smooth((t - start - 0.44) / 0.33)
            path = np.c_[1.16 - 0.79 * step, 0.1 + 0.46 * lift - 0.25 * lower, np.full_like(t, -0.12 if left else 0.12)]
            target = ankle + weight * (path - ankle)
            pole = np.tile([1.0, 0.75, 0.0], (len(t), 1))
            yaw = Rotation.from_euler("y", np.full((len(t), 1), np.pi / 2))
            shoe = shoe * Rotation.from_rotvec((shoe.inv() * yaw).as_rotvec() * lift[:, None])
        else:
            # Raise the trailing heel early enough to clear a tall running board.
            target = ankle.copy()
            sill = {"high": 0.64, "truck": 0.71, "low": 0.54, "wing": 0.52, "saloon": 0.50}[cabin]
            centre = 2.69 if left else 1.92
            over = smooth((0.32 - abs(t - centre)) / 0.22)
            floor = 0.1 + (sill - 0.37) * smooth((t - centre) / 0.25)
            target[:, 1] += weight[:, 0] * np.maximum(0, floor + (sill - floor) * over - ankle[:, 1])
            pole = u
        axis = unit(target - hip)
        pole = unit(pole - axis * (axis * pole).sum(axis=1, keepdims=True))
        l, r = np.linalg.norm(u[0]), np.linalg.norm(v[0])
        d = np.clip(np.linalg.norm(target - hip, axis=1, keepdims=True), abs(l - r) + 1e-5, l + r - 1e-5)
        along = (l * l - r * r + d * d) / (2 * d)
        top = along * axis + np.sqrt(np.maximum(0, l * l - along * along)) * pole
        mix = weight if cabin == "front" else np.ones_like(weight)
        thigh = Rotation.from_rotvec(swing(u, top).as_rotvec() * mix) * thigh
        shin = Rotation.from_rotvec(swing(v, d * axis - top).as_rotvec() * mix) * shin
        turns[:, a] = (root.inv() * thigh).as_quat()
        turns[:, b] = (thigh.inv() * shin).as_quat()
        turns[:, c] = (shin.inv() * shoe).as_quat()
