"""MakeHuman (CC0) base mesh -> four parametric characters. Metres, Z up, facing -Y."""

import numpy as np, os, json, functools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def work(p):
    "intermediate files, never committed (override the folder with WORK)"
    d = os.environ.get("WORK", ROOT + "/.work")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, p)


def src(p):
    "source datasets cloned by build/fetch_sources.sh (override the folder with SRC)"
    return os.path.join(os.environ.get("SRC", ROOT + "/.src"), p)


D = os.environ.get("MH", src("makehuman/makehuman/data"))


def _load():
    V = []
    UV = []
    F = []
    FU = []
    G = {}
    g = None
    order = []
    for l in open(D + "/3dobjs/base.obj"):
        t = l.split()
        if not t:
            continue
        if t[0] == "v":
            V.append([float(x) for x in t[1:4]])
        elif t[0] == "vt":
            UV.append([float(x) for x in t[1:3]])
        elif t[0] == "g":
            g = t[1]
        elif t[0] == "f":
            p = [x.split("/") for x in t[1:]]
            q = [int(x[0]) - 1 for x in p]
            u = [int(x[1]) - 1 if len(x) > 1 and x[1] else 0 for x in p]
            if len(q) == 3:
                q.append(q[2])
                u.append(u[2])
            F.append(q)
            FU.append(u)
            order.append(g)
    return np.array(V), np.array(UV), np.array(F), np.array(FU), np.array(order)


V0, UV, FQ, FU, FG = _load()
NV = len(V0)


@functools.lru_cache(None)
def target(p):
    fn = f"{D}/targets/{p}.target"
    o = np.zeros((NV, 3))
    if not os.path.exists(fn):
        raise FileNotFoundError(fn)
    for l in open(fn):
        if l[0] == "#" or not l.strip():
            continue
        t = l.split()
        o[int(t[0])] = [float(x) for x in t[1:4]]
    return o


# gender, age in years, muscle, weight, height, ideal proportions, (african, asian, caucasian)
CHAR = {
    "man": dict(g=1.0, age=28, muscle=0.68, weight=0.48, height=0.56, prop=0.85, race=(0, 0, 1)),
    "woman": dict(g=0.0, age=25, muscle=0.42, weight=0.40, height=0.52, prop=0.85, race=(0, 0, 1)),
    "girl": dict(g=0.3, age=8, muscle=0.5, weight=0.48, height=0.72, prop=0.6, race=(0, 0, 1)),
    "boy": dict(g=1.0, age=9, muscle=0.5, weight=0.48, height=0.5, prop=0.6, race=(0, 0, 1)),
}


def tri(x, a, b, c):  # min / average / max weights
    lo = max(0, 1 - 2 * x)
    hi = max(0, 2 * x - 1)
    return {a: lo, b: 1 - lo - hi, c: hi}


def macro(c):
    a = c["age"]
    a = (a - 1) / 24 * 0.5 if a <= 25 else 0.5 + (a - 25) / 65 * 0.5
    if a < 0.5:
        ch = a / 0.1875 if a <= 0.1875 else max(0, (0.5 - a) / (0.5 - 0.1875))
        A = {"baby": 1 - ch if a < 0.1875 else 0, "child": ch, "young": 1 - ch if a > 0.1875 else 0}
    else:
        A = {"young": 1 - (a - 0.5) * 2, "old": (a - 0.5) * 2}
    g = {"male": c["g"], "female": 1 - c["g"]}
    m = tri(c["muscle"], "minmuscle", "averagemuscle", "maxmuscle")
    w = tri(c["weight"], "minweight", "averageweight", "maxweight")
    h = {"minheight": max(0, 1 - 2 * c["height"]), "maxheight": max(0, 2 * c["height"] - 1)}
    p = {"uncommonproportions": max(0, 1 - 2 * c["prop"]), "idealproportions": max(0, 2 * c["prop"] - 1)}
    r = dict(zip(("african", "asian", "caucasian"), c["race"]))
    v = np.zeros((NV, 3))
    for gn, gw in g.items():
        for an, aw in A.items():
            if gw * aw == 0:
                continue
            for rn, rw in r.items():
                if rw:
                    v += gw * aw * rw * target(f"macrodetails/{rn}-{gn}-{an}")
            for mn, mw in m.items():
                for wn, ww in w.items():
                    k = gw * aw * mw * ww
                    if k == 0:
                        continue
                    v += k * target(f"macrodetails/universal-{gn}-{an}-{mn}-{wn}")
                    for hn, hw in h.items():
                        if hw:
                            v += k * hw * target(f"macrodetails/height/{gn}-{an}-{mn}-{wn}-{hn}")
                    for pn, pw in p.items():
                        if pw:
                            try:
                                v += k * pw * target(f"macrodetails/proportions/{gn}-{an}-{mn}-{wn}-{pn}")
                            except FileNotFoundError:
                                pass
    return v


S2 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def conv(v):
    return v @ S2.T * 0.1


GV = {g: np.unique(FQ[FG == g]) for g in np.unique(FG)}
BODY = FG == "body"
JM = {"Hips": "pelvis", "Spine": "spine-4", "Spine1": "spine-3", "Spine2": "spine-2", "Neck": "neck", "Head": "head"}
for s, k in (("Left", "l"), ("Right", "r")):
    JM.update(
        {
            s + "Shoulder": k + "-clavicle",
            s + "Arm": k + "-shoulder",
            s + "ForeArm": k + "-elbow",
            s + "Hand": k + "-hand",
            s + "UpLeg": k + "-upper-leg",
            s + "Leg": k + "-knee",
            s + "Foot": k + "-ankle",
            s + "ToeBase": k + "-foot-2",
        }
    )
    for i, f in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
        for q in (1, 2, 3):
            JM[f"{s}{f}{q}"] = f"{k}-finger-{i + 1}-{q if i == 0 else q}"
ORDER = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
PAR = {"Hips": None, "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck"}
for P in ("Left", "Right"):
    L = [
        ("Shoulder", "Spine2"),
        ("Arm", "Shoulder"),
        ("ForeArm", "Arm"),
        ("ForeArmRoll", "ForeArm"),
        ("Hand", "ForeArmRoll"),
    ]
    for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        L += [(f + "1", "Hand"), (f + "2", f + "1"), (f + "3", f + "2")]
    L += [("UpLeg", "Hips"), ("Leg", "UpLeg"), ("Foot", "Leg"), ("ToeBase", "Foot")]
    for a, b in L:
        ORDER.append(P + a)
        PAR[P + a] = b if b in ("Spine2", "Hips") else P + b
IX = {n: i for i, n in enumerate(ORDER)}
PARI = [IX[PAR[n]] if PAR[n] else -1 for n in ORDER]


def jc(v, n):
    return v[GV["joint-" + n]].mean(0)


def heads(v):
    "v converted (metres, z-up)"
    H = np.zeros((len(ORDER), 3))
    for n in ORDER:
        if n in JM:
            H[IX[n]] = jc(v, JM[n])
    for s in ("Left", "Right"):
        H[IX[s + "ForeArmRoll"]] = H[IX[s + "ForeArm"]] + 0.06 * (H[IX[s + "Hand"]] - H[IX[s + "ForeArm"]])
    H[IX["Hips"]] = [
        0,
        (H[IX["LeftUpLeg"]][1] + jc(v, "pelvis")[1]) / 2,
        H[IX["LeftUpLeg"]][2] + 0.04 * v[:, 2].max() / 1.7,
    ]
    return H


WM = {
    "root": "Hips",
    "spine05": "Hips",
    "spine04": "Spine",
    "spine03": "Spine1",
    "spine02": "Spine1",
    "spine01": "Spine2",
    "neck01": "Neck",
    "neck02": "Neck",
    "neck03": "Neck",
}


def weights():
    W = np.zeros((NV, len(ORDER)))
    J = json.load(open(D + "/rigs/default_weights.mhw"))["weights"]
    for b, l in J.items():
        s = {"L": "Left", "R": "Right"}.get(b[-1], "") if "." in b else ""
        k = b.split(".")[0]
        if k in WM:
            t = WM[k]
        elif k == "breast":
            t = "Spine2"
        elif k == "pelvis":
            t = "Hips"
        elif k in ("clavicle", "shoulder01"):
            t = s + "Shoulder"
        elif k.startswith("upperarm"):
            t = s + "Arm"
        elif k == "lowerarm01":
            t = "FA"
        elif k == "lowerarm02":
            t = s + "ForeArmRoll"
        elif k == "wrist" or k.startswith("metacarpal"):
            t = s + "Hand"
        elif k.startswith("finger"):
            t = s + ("Thumb", "Index", "Middle", "Ring", "Pinky")[int(k[6]) - 1] + k[-1]
        elif k.startswith("upperleg"):
            t = s + "UpLeg"
        elif k.startswith("lowerleg"):
            t = s + "Leg"
        elif k == "foot":
            t = s + "Foot"
        elif k.startswith("toe"):
            t = s + "ToeBase"
        else:
            t = "Head"
        a = np.array(l)
        i = a[:, 0].astype(int)
        if t == "FA":
            W[i, IX[s + "ForeArm"]] += a[:, 1] * 0.72
            W[i, IX[s + "ForeArmRoll"]] += a[:, 1] * 0.28
        else:
            W[i, IX[t]] += a[:, 1]
    z = W.sum(1) == 0
    W[z, IX["Head"]] = 1
    return W / W.sum(1, keepdims=True)


def prune(w, k=4):
    w = np.clip(w - np.sort(w, axis=1)[:, -k - 1 : -k], 0, None)
    w = np.where(w < 0.004, 0, w)
    return w / w.sum(1, keepdims=True)


@functools.lru_cache(None)
def _macro(name):
    m = macro(CHAR[name])
    if name == "girl":  # one neutral pre-puberty body shape for both children; only the head follows the girl targets
        b = macro(dict(CHAR[name], g=1.0))
        w = weights()
        h = np.clip((w[:, IX["Head"]] - 0.15) / 0.7, 0, 1)[:, None]
        a = GV["joint-neck"]
        m = b * (1 - h) + (m + (b[a] - m[a]).mean(0)) * h
    return m


# faces of the torso and pelvis are never exported: the fitted base layer (vest + shorts) replaces them for every character
def visible_body_faces():
    w = weights()
    q = FQ[BODY]
    t = w[:, [IX[n] for n in ("Hips", "Spine", "Spine1", "Spine2")]].sum(1)
    v = conv(V0 + macro(CHAR["man"]))
    H = heads(v)
    z = v[:, 2]
    x = np.abs(v[:, 0])
    kn = H[IX["LeftLeg"]][2]
    hp = H[IX["LeftUpLeg"]][2]
    nk = H[IX["Neck"]][2]
    arm = w[
        :,
        [i for n, i in IX.items() if any(k in n for k in ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Pinky"))],
    ].sum(1)
    hid = (z < nk - 0.075) & (z > hp - 0.62 * (hp - kn) * 0.55) & (arm < 0.35)
    return q[~hid[q].all(1)]


def body(name, extra={}):
    v = V0 + _macro(name)
    for t, k in extra.items():
        v = v + k * target(t)
    v = conv(v)
    dz = -v[np.unique(FQ[BODY])][:, 2].min()
    v[:, 2] += dz
    return v


if __name__ == "__main__":
    for c in CHAR:
        v = body(c)
        H = heads(v)
        b = np.unique(FQ[BODY])
        print(
            c,
            "height",
            round(np.ptp(v[b][:, 2]), 3),
            "leg",
            round(H[IX["LeftUpLeg"]][2], 3),
            "head h",
            round(v[b][:, 2].max() - H[IX["Head"]][2], 3),
            "shoulder w",
            round(2 * H[IX["LeftArm"]][0], 3),
            "hip w",
            round(2 * H[IX["LeftUpLeg"]][0], 3),
        )
        for n in (
            "Hips",
            "Spine",
            "Spine1",
            "Spine2",
            "Neck",
            "Head",
            "LeftShoulder",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "LeftIndex1",
            "LeftFoot",
            "LeftToeBase",
        ):
            if c == "man":
                print("  ", n, H[IX[n]].round(3))
