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


def adapt(cabin, clip, names, times, turns, way):
    lift, duck, knee = CABINS[cabin]
    guest = clip == "carjack_npc"
    # The pull and climb share the seat and the threshold. A thrown driver
    # keeps the original fall and get-up once both feet have left the cabin.
    inside = smooth((1.32 - way[:, 0]) / 0.92)
    crossing = 4 * inside * (1 - inside)

    def rotate(joint, axis, degrees):
        i = names.index(joint)
        delta = Rotation.from_euler(axis, degrees[:, None], degrees=True)
        turns[:, i] = (delta * Rotation.from_quat(turns[:, i])).as_quat()

    way[:, 1] += lift * inside - 0.003 * duck * crossing
    rotate("Spine", "x", duck * crossing)
    rotate("Neck", "x", -0.45 * duck * crossing)
    leg = "Left" if guest else "Right"
    rotate(leg + "UpLeg", "x", -knee * crossing)
    rotate(leg + "Leg", "x", knee * crossing)
    if cabin == "front":
        rotate("Hips", "y", 90 * inside)
        way[:, 0] -= 0.28 * inside
        way[:, 2] += 0.07 * inside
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
