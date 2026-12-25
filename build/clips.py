"""All animations for one character: mocap retargeted to its own skeleton, authored gestures, car scenes, per-character movement style."""

import numpy as np, mh, author as A, boat, custody, eating, ladder, swimming, os, pickle, sys
from retarget import *
from scipy.ndimage import gaussian_filter1d

MC = os.environ.get("CMU", mh.src("cmu-mocap/data"))
F = 30
# name: file,t0,t1,loop period range,hands,mode  (mode: walk = travels, stay, floor = no foot IK, back = travels backwards)
MO = {
    "walk": ("07_01", 0.1, 2.6, (0.9, 1.35), "relaxed", "walk"),
    "run": ("09_01", 0.05, 1.2, (0.55, 0.85), "relaxed", "walk"),
    "sneak": ("77_14", 1.2, 4.0, (1.0, 2.2), "relaxed", "walk"),
    "crawl": ("111_03", 4.4, 10.2, (1.2, 3.2), "open", "crawl"),
    "jump": ("16_01", 0, 2.6, None, "relaxed", "stay"),
    "duck": ("77_09", 1.3, 4.1, None, "relaxed", "stay"),
    "squat": ("13_29", 34.3, 37.9, (1.8, 3.4), "relaxed", "stay"),
    "jumping_jacks": ("13_29", 0.4, 4.6, (0.8, 2.4), "open", "stay"),
    "sit_stand": ("14_28", 0.9, 7.6, None, "relaxed", "stay"),
    "kick_ball": ("10_02", 0, 4.9, None, "relaxed", "stay"),
    "get_up": ("77_18", 0.35, 4.5, None, "open", "floor"),
    # Run over: thrown on the back or on the face, and the way up from each.
    "fall_back": ("90_18", 0.42, 1.75, None, "open", "floor"),
    "fall_front": ("90_16", 3.45, 4.6, None, "open", "floor"),
    "get_up_back": ("140_08", 0.9, 5.6, None, "open", "floor"),
    "get_up_front": ("140_02", 0.7, 4.4, None, "open", "floor"),
    "wave": ("111_37", 0.1, 2.3, (0.7, 1.9), "open", "stay"),
    "wave_both": ("13_26", 0.4, 2.2, (0.6, 1.7), "open", "stay"),
    "dance_salsa": ("60_01", 8.4, 18.6, (3.5, 8.0), "relaxed", "stay"),
    "dance_lambada": ("55_02", 1.0, 14.0, (2.5, 6.0), "relaxed", "stay"),
    "dance_charleston": ("93_03", 0.45, 3.15, (1.2, 2.6), "open", "stay"),
    "dance_chicken": ("18_15", 0.0, 12.6, (5.0, 10.0), "relaxed", "stay"),
    "dance_moonwalk": ("90_32", 2.5, 5.95, (1.0, 2.6), "relaxed", "back"),
}
FIGHT = {
    "boxing": ("14_01", 1.2, 8.2, (3, 6.8), "fist", "stay"),
    "punch": ("113_13", 1.15, 3.0, None, "fist", "stay"),
    "kick": ("113_13", 7.35, 9.1, None, "fist", "stay"),
    "knockdown": ("90_18", 0.42, 1.75, None, "open", "floor"),
}


def Q(D):
    return np.stack([quatcont(d.as_quat()) for d in D], 1)


def Rs(q):
    return [R.from_quat(q[:, j]) for j in range(q.shape[1])]


def yaw(d):
    v = d.apply(np.array([0, -1.0, 0]))
    return np.arctan2(v[:, 0], -v[:, 1])


class Maker:
    def __init__(s, c):
        s.c = c
        v = mh.body(c)
        s.rig = Rig(mh.ORDER, mh.PARI, mh.heads(v))
        s.ix = s.rig.ix
        s.sol = A.Solver(s.rig)
        s.KEY = [s.ix[n] for n in mh.ORDER if not any(f in n for f in A.FN)]
        s.child = c in ("girl", "boy")
        m = mh.heads(mh.body("man"))
        s.lr = s.sol.leg / (m[mh.IX["LeftUpLeg"]][2] - m[mh.IX["LeftFoot"]][2])
        s.rad = {n: 0.045 for n in mh.ORDER}
        s.rad.update({n: 0.09 for n in ("Hips", "Spine", "Spine1", "Spine2")})
        s.rad.update({"Neck": 0.06, "Head": 0.075})
        for S in ("Left", "Right"):
            s.rad.update(
                {
                    S + "Foot": 0.05,
                    S + "ToeBase": 0.012,
                    S + "Leg": 0.055,
                    S + "Hand": 0.022,
                    S + "Arm": 0.05,
                    S + "ForeArm": 0.04,
                }
            )

    def ground(s, D, root):
        P = s.rig.fk(D, root)
        z = np.min(
            [P[:, j, 2] - s.rad.get(n, 0.012) * s.rig.k for n, j in s.ix.items() if not any(f in n for f in A.FN)], 0
        )
        low = gaussian_filter1d(np.minimum(z, z * 0 + np.percentile(z, 60)), 2.0)
        root = root.copy()
        root[:, 2] -= low
        return root

    def style(s, n, D, root, loco):
        ix = s.ix
        P = s.rig.fk(D, root)
        tar = {S: P[:, ix[S + "Foot"]].copy() for S in ("Left", "Right")}
        h = yaw(D[0])
        h0 = R.from_rotvec(np.outer(gaussian_filter1d(np.unwrap(h), 3, mode="nearest"), [0, 0, 1.0]))
        rel = (h0.inv() * D[0]).as_rotvec()
        mid = rel.mean(0)
        g = dict(woman=(1.2, 1.65, 1.35), girl=(1.05, 1.2, 1.2), boy=(1.05, 0.95, 1.1), man=(1.0, 1.0, 1.0))[s.c]
        osc = (rel - mid) * (np.array(g) - 1)
        ex = h0 * R.from_rotvec(osc) * h0.inv()
        D = list(D)
        D[0] = ex * D[0]
        half = h0 * R.from_rotvec(osc * 0.35) * h0.inv()
        D[ix["Spine"]] = half * D[ix["Spine"]]
        if loco:
            root = root.copy()
            zb = root[:, 2].mean()
            k = dict(man=1.0, woman=0.95, girl=1.35, boy=1.4)[s.c]
            root[:, 2] = zb + (root[:, 2] - zb) * k
            nar = dict(man=1.0, woman=0.55, girl=0.85, boy=1.0)[s.c]
            for S in tar:
                tar[S][:, 0] = root[:, 0].mean() + (tar[S][:, 0] - root[:, 0].mean()) * nar
            sw = dict(man=1.0, woman=1.08, girl=1.25, boy=1.3)[s.c]
            for S, sg in (("Left", 1), ("Right", -1)):
                ch = D[ix["Spine2"]]
                a = ch.inv() * D[ix[S + "Arm"]]
                rv = a.as_rotvec()
                new = ch * R.from_rotvec(rv.mean(0) + (rv - rv.mean(0)) * sw)
                add = new * D[ix[S + "Arm"]].inv()
                ad = (
                    ch
                    * R.from_rotvec([0, np.radians(dict(woman=4.0, man=-3.0, girl=-3.0, boy=-7.0)[s.c]) * sg, 0])
                    * ch.inv()
                )
                for q in mh.ORDER:
                    if q.startswith(S) and not any(z in q for z in ("Shoulder", "Leg", "Foot", "Toe")):
                        D[ix[q]] = ad * add * D[ix[q]]
        for S in tar:
            D = ik_leg(s.rig, D, root, S, tar[S])
        return D, root

    def mocap(s, n, spec):
        f, t0, t1, per, hd, mode = spec
        rig = s.rig
        D, root, _ = retarget(rig, f"{MC}/{int(f.split('_')[0]):03d}/{f}.bvh", t0, t1, F, hd)
        loco = mode == "walk"
        trav = mode in ("walk", "crawl", "back")
        if mode in ("walk", "crawl"):
            d = root[-1] - root[0]
            a = np.arctan2(d[0], -d[1])
        else:
            a = np.median(np.unwrap(yaw(D[0]))[: max(5, len(root) // (1 if per else 6))])
        if mode == "floor":
            p = rig.fk(D, root)
            i = -1 if n.startswith("get_up") else 0
            a = yaw(D[0])[i]
        z = R.from_rotvec([0, 0, -a])
        D = [z * d for d in D]
        root = z.apply(root)
        if mode in ("floor", "crawl"):
            root = s.ground(D, root)
        else:
            D, root = feet_fix(rig, D, root)
            if n not in ("jump", "jumping_jacks"):
                D, root = s.style(n, D, root, loco)
            D, root = feet_fix(rig, D, root)
        q = Q(D)
        sp = 0.0
        if per:
            P = rig.fk(D, root)
            L = P[:, s.KEY] - np.c_[root[:, :2], 0 * root[:, 2]][:, None]
            V = np.gradient(L, axis=0) * 0.12 * F
            b = None
            lo, hi = int(per[0] * F), int(per[1] * F)
            for i in range(1, len(L) - lo - 1):
                j = np.arange(i + lo, min(i + hi, len(L) - 1))
                if len(j) == 0:
                    continue
                e = np.sqrt(((L[i] - L[j]) ** 2).sum(-1)).mean(1) + np.sqrt(((V[i] - V[j]) ** 2).sum(-1)).mean(1)
                if not trav:
                    e = e + 0.25 * np.linalg.norm(root[i, :2] - root[j, :2], axis=1)
                k = e.argmin()
                if b is None or e[k] < b[0]:
                    b = (e[k], i, int(j[k]))
            e, i, j = b
            q = q[i : j + 1]
            root = root[i : j + 1]
            T = j - i
            w = np.linspace(0, 1, T + 1)
            D = [R.from_rotvec(np.outer(w - 0.5, (d[0] * d[-1].inv()).as_rotvec())) * d for d in Rs(q)]
            dr = root[-1] - root[0]
            lin = dr * [0, 1, 0] if trav else np.zeros(3)
            root = root - np.outer(w - 0.5, dr - lin)
            sp = float(np.linalg.norm(lin) / T * F) * (-1 if mode == "back" else 1)
            if trav:
                root = root - np.outer(w, lin)
                root[:, :2] -= root[:, :2].mean(0)  # exported in place
            else:
                root[:, :2] -= root[:, :2].mean(0)
            if mode in ("stay",):
                D, root = feet_fix(rig, D, root, lock=False)
            q = Q(D)
            print(s.c, n, "loop", round(T / F, 2), "err", round(float(e), 3), "speed", round(sp, 2))
        else:
            root = root.copy()
            root[:, :2] -= root[-1 if n.startswith("get_up") else 0, :2]
        # smaller bodies move at a faster cadence (Froude similarity)
        r = s.lr**0.5
        if n == "crawl":
            r = 0.58 * min(r, 1.0)
        if s.lr < 0.97 or n == "crawl":
            m = max(3, int(round((len(q) - 1) * r)) + 1)
            q, root = s.resample(q, root, m)
            sp *= (len(Rs(q)[0]) and 1) / r * 1.0
        return dict(q=q, root=root, fps=F, loop=bool(per), root_speed_mps=round(sp, 3))

    def resample(s, q, root, m):
        T = len(q)
        x = np.linspace(0, T - 1, m)
        i = np.minimum(x.astype(int), T - 2)
        t = (x - i)[:, None, None]
        o = q[i] * (1 - t) + q[i + 1] * t
        return o / np.linalg.norm(o, axis=-1, keepdims=True), root[i] * (1 - t[:, 0]) + root[i + 1] * t[:, 0]

    def authored(s, T, abs_=False, loop=False):
        D, root = s.sol.solve(T, abs_)
        return dict(q=Q(D), root=root, fps=F, loop=loop, root_speed_mps=0.0)

    def idle(s):
        T = A.Track(6.6)
        for i, t in enumerate(np.linspace(0, 6.6, 7)):
            w = np.sin(i / 6 * 2 * np.pi)
            T.key(
                float(t),
                pel=[0.010 * w, 0, 0],
                prot=[2 * w, 0, 1.2 * w],
                chest=[-2 * w, 1, -1.4 * w],
                head=[5 * np.sin(i / 6 * 2 * np.pi + 1), 1 + 1.5 * np.sin(i / 3 * 2 * np.pi), 0],
                RH=[-0.17, -0.07, -0.955],
                LH=[0.17, -0.07, -0.955],
                Rf=[0.02, -0.2, -1],
                Lf=[-0.02, -0.2, -1],
                Rp=[1, 0.25, 0],
                Lp=[-1, 0.25, 0],
                Rw=[0.45],
                Lw=[0.45],
                LFt=[0.012, -0.015, 0],
                RFt=[-0.012, 0.03, 0],
                RFr=[-13, 0, 0],
                LFr=[7, 0, 0],
            )
        return s.authored(A.breathe(T), loop=True)

    def all(s):
        O = {"idle": s.idle()}
        G, lp = A.gestures()
        for n, sp in {**MO, **({} if s.child else FIGHT)}.items():
            O[n] = s.mocap(n, sp)
        for n, T in G.items():
            if s.child and n in ("guard", "block", "hit_head", "hit_body"):
                continue
            O[n] = s.authored(T, loop=n in lp)
        door = {}
        if not s.child:
            C, door = A.car_scenes(s.sol)
            for n, (T, l) in C.items():
                O[n] = s.authored(T, True, l)
            O["carjack_npc"] = s.npc(O["carjack_npc"], O["get_up"])
        O.update(s.rides())
        for n, (T, l) in {**boat.scenes(s.sol), **ladder.scenes(s.sol), **custody.scenes(s.sol), **swimming.scenes(s.sol)}.items():
            O[n] = s.authored(T, True, l)
        for n, (T, l) in eating.scenes().items():
            O[n] = s.authored(T, loop=l)
        for n in ("get_up", "get_up_back", "get_up_front", "carjack_npc", "car_exit", "dismount", "scooter_stop"):
            if n in O:
                O[n] = s.settle(O[n], O["idle"])
        for n, c in O.items():
            if not c["loop"]:
                y = yaw(R.from_quat(c["q"][[0, -1], 0]))
                c["start"] = [*np.round(c["root"][0, :2], 4).tolist(), round(float(y[0]), 4)]
                c["end"] = [*np.round(c["root"][-1, :2], 4).tolist(), round(float(y[1]), 4)]
            q = c["q"]
            g = np.sign((q[1:] * q[:-1]).sum(-1))
            g[g == 0] = 1
            c["q"][1:] *= np.cumprod(g, 0)[..., None]
        return O, door

    def rides(s):
        import ride

        O = {n: s.authored(T, True, l) for n, (T, l) in ride.scenes(s.sol, s.child).items()}
        O["dismount"], O["scooter_stop"] = ride.reverse(O["mount"]), ride.reverse(O["scooter_start"])
        O["bike_ride"]["root_speed_mps"] = round(ride.METRES_PER_TURN * ride.fit(s.sol), 3)
        return O

    def settle(s, a, idle, n=16):
        "end in the first idle pose, at the place where the clip finished"
        y = yaw(R.from_quat(a["q"][-1:, 0]))[0]
        z = R.from_rotvec([0, 0, y])
        q1 = (z * R.from_quat(idle["q"][0])).as_quat()
        r1 = z.apply(idle["root"][0] * [0, 0, 1.0]) + a["root"][-1] * [1, 1, 0]
        q0, r0 = a["q"][-1], a["root"][-1]
        q1 = q1 * np.where((q0 * q1).sum(-1, keepdims=True) < 0, -1, 1)
        w = np.linspace(0, 1, n + 1)[1:]
        w = w * w * (3 - 2 * w)
        q = q0[None] * (1 - w[:, None, None]) + q1[None] * w[:, None, None]
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        return dict(
            a,
            q=np.concatenate([a["q"], q]),
            root=np.concatenate([a["root"], r0[None] * (1 - w[:, None]) + r1[None] * w[:, None]]),
        )

    def npc(s, a, b):
        "authored fall, short pause, then the captured get-up aligned to where the body landed"
        ix = s.ix
        D1, D2 = Rs(a["q"]), Rs(b["q"])
        P1 = s.rig.fk(D1, a["root"])[-1]
        P2 = s.rig.fk(D2, b["root"])[0]
        h = lambda P: np.arctan2(*(P[ix["Head"]] - P[ix["Hips"]])[:2][::1])
        d = h(P2) - h(P1)
        z = R.from_rotvec([0, 0, d])
        q2 = np.stack([(z * x).as_quat() for x in D2], 1)
        r2 = z.apply(b["root"] - b["root"][0])
        r2[:, 2] += 0
        r2 = r2 + np.r_[a["root"][-1, :2], b["root"][0, 2]]
        hold = 12
        bl = 16
        n1 = len(a["q"])
        qa = np.concatenate([a["q"], np.repeat(a["q"][-1:], hold + bl, 0)])
        ra = np.concatenate([a["root"], np.repeat(a["root"][-1:], hold + bl, 0)])
        qb = np.concatenate([np.repeat(q2[:1], bl // 2, 0), q2])
        rb = np.concatenate([np.repeat(r2[:1], bl // 2, 0), r2])
        N = len(qa) - bl + len(qb)
        Oq = np.zeros((N, *q2.shape[1:]))
        Or = np.zeros((N, 3))
        st = len(qa) - bl
        for i in range(N):
            w = np.clip((i - st) / bl, 0, 1)
            w = w * w * (3 - 2 * w)
            x = qa[min(i, len(qa) - 1)]
            y = qb[np.clip(i - st, 0, len(qb) - 1)]
            y = y * np.where((x * y).sum(-1, keepdims=True) < 0, -1, 1)
            o = x * (1 - w) + y * w
            Oq[i] = o / np.linalg.norm(o, axis=-1, keepdims=True)
            Or[i] = ra[min(i, len(ra) - 1)] * (1 - w) + rb[np.clip(i - st, 0, len(rb) - 1)] * w
        return dict(a, q=Oq, root=Or)


if __name__ == "__main__":
    out = {}
    ck = mh.work("kitclips.pkl")
    doors = {}
    for c in mh.CHAR:
        O, d = Maker(c).all()
        out[c] = O
        if d:
            doors = d
        print(c, len(O), "clips", round(sum(len(x["q"]) for x in O.values()) / 30, 1), "s")
    pickle.dump(out, open(ck, "wb"))
    import json

    json.dump(dict(geometry=A.CAR, door=doors), open(mh.work("car.json"), "w"))
