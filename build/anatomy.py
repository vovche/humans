"""Fit the scanned male anatomy (BodyParts3D) to each character: every bone segment gets its own length, thickness and orientation, blended with the anatomical skin weights."""

import numpy as np, mh, acc, dimorph, json, sys, os, pickle, garments as G

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simplify import Src
from glb import GLB
from pack import add_anim, gl
from author import frame, unit

SRC = os.environ.get("ANAT", mh.work("anatomy_models"))
zup = lambda a: np.c_[a[:, 0], -a[:, 2], a[:, 1]]


def load(fn):
    s = Src(fn)
    g = s.g
    J = g["skins"][0]["joints"]
    nm = [g["nodes"][j]["name"] for j in J]
    ib = s.acc(g["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    H = np.array([np.linalg.inv(m)[:3, 3] for m in ib])
    V = []
    F = []
    W = []
    C = []
    M = []
    o = 0
    for m in g["meshes"]:
        for p in m["primitives"]:
            A = p["attributes"]
            v = s.acc(A["POSITION"])
            w = np.zeros((len(v), len(mh.ORDER)))
            jj = s.acc(A["JOINTS_0"]).astype(int)
            ww = s.acc(A["WEIGHTS_0"])
            lut = np.array([mh.IX[n] for n in nm])
            np.add.at(w, (np.arange(len(v))[:, None], lut[jj]), ww)
            f = s.acc(p["indices"]).reshape(-1, 3).astype(int)
            V.append(v)
            F.append(f + o)
            W.append(w)
            C.append(s.acc(A["COLOR_0"])[:, :3])
            M += [g["materials"][p["material"]]["name"]] * len(f)
            o += len(v)
    HH = np.zeros((len(mh.ORDER), 3))
    for n, h in zip(nm, zup(H)):
        HH[mh.IX[n]] = h
    return zup(np.concatenate(V)), np.concatenate(F), np.concatenate(W), np.concatenate(C), np.array(M), HH


def frames(H, palm):
    ix = mh.IX
    j = lambda n: H[ix[n]]
    O = {}
    X = np.array([1.0, 0, 0])
    B = np.array([0, 1.0, 0])
    for n in mh.ORDER:
        S = "Left" if n.startswith("Left") else "Right" if n.startswith("Right") else ""
        k = n[len(S) :]
        sg = 1 if S == "Left" else -1
        if not S:
            a = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head"}.get(n)
            d = np.array([0, 0, 1.0])
            L = np.linalg.norm(j(a) - j(n)) if a else None
            O[n] = (d, X, L)
        elif k == "Shoulder":
            d = j(S + "Arm") - j(n)
            O[n] = (d, np.array([0, 0, 1.0]), np.linalg.norm(d))
        elif k in ("Arm", "ForeArm"):
            u = j(S + "ForeArm") - j(S + "Arm")
            f = j(S + "Hand") - j(S + "ForeArm")
            d = u if k == "Arm" else f
            O[n] = (d, np.cross(u, f), np.linalg.norm(d))
        elif k == "ForeArmRoll":
            d = j(S + "Hand") - j(n)
            O[n] = (d, palm[S], np.linalg.norm(j(S + "Hand") - j(S + "ForeArm")))
        elif k == "Hand":
            d = j(S + "Middle1") - j(n)
            O[n] = (d, palm[S], np.linalg.norm(d))
        elif k[-1] in "123" and k[:-1] in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            q = int(k[-1])
            d = j(S + k[:-1] + str(min(q + 1, 3))) - j(S + k[:-1] + str(min(q, 2)))
            O[n] = (d, palm[S] if k[:-1] != "Thumb" else j(S + "Index1") - j(S + "Thumb1"), np.linalg.norm(d))
        elif k in ("UpLeg", "Leg"):
            d = j(S + ("Leg" if k == "UpLeg" else "Foot")) - j(n)
            O[n] = (d, X, np.linalg.norm(d))
        else:
            d = (j(S + "ToeBase") - j(S + "Foot")) * [1, 1, 0]
            O[n] = (d, np.array([0, 0, 1.0]), np.linalg.norm(d))
    return O


def palms(H):
    P = {}
    for S, sg in (("Left", 1), ("Right", -1)):
        j = lambda a: H[mh.IX[S + a]]
        n = np.cross(j("Index1") - j("Hand"), j("Pinky1") - j("Hand"))
        P[S] = unit(n) * sg * 1.0
    return P


def radius(V, W, H, O):
    r = {}
    for n, i in mh.IX.items():
        w = W[:, i] > 0.6
        if w.sum() < 12:
            continue
        d = unit(O[n][0])
        q = V[w] - H[i]
        q = q - np.outer(q @ d, d)
        r[n] = np.median(np.linalg.norm(q, axis=1))
    return r


def build(c, kind, clips, out, cache={}):
    fn = f"{SRC}/human_{kind}.glb"
    V, F, W, C, M, H0 = cache[kind] if kind in cache else cache.setdefault(kind, load(fn))
    V, F, W, C, M = dimorph.reshape(c, kind, V, F, W, C, M)
    sv, sf, sw, _, _, _ = cache.setdefault("skin", load(f"{SRC}/human_desktop.glb"))
    v1 = mh.body(c)
    H1 = mh.heads(v1)
    W1 = mh.prune(mh.weights())
    b = np.unique(mh.FQ[mh.BODY])
    O0, O1 = frames(H0, palms(H0)), frames(H1, palms(H1))
    r0, r1 = radius(sv, sw, H0, O0), radius(v1[b], W1[b], H1, O1)
    A = np.zeros((len(mh.ORDER), 3, 3))
    sk = lambda v, w, i: v[w[:, i] > 0.9]
    p0, p1 = sk(sv, sw, mh.IX["Head"]), sk(v1[b], W1[b], mh.IX["Head"])
    for n, i in mh.IX.items():
        d0, s0, L0 = O0[n]
        d1, s1, L1 = O1[n]
        R = frame(d1, s1) @ frame(d0, s0).T
        l = L1 / L0 if L0 else 1.0
        rr = r1.get(n, 1) / r0.get(n, 1) if n in r0 and n in r1 else l
        if n == "Head":
            S1 = acc.skull(v1)
            hs = (S1["top"] - S1["ez"]) / 0.1143
            A[i] = np.eye(3) * hs * 0.985
            continue
        if n[-4:] == "Foot" or n.endswith("ToeBase"):
            S_ = n[:4] if n.startswith("Left") else n[:5]
            fl = lambda v, w: np.ptp(v[(w[:, mh.IX[S_ + "Foot"]] + w[:, mh.IX[S_ + "ToeBase"]]) > 0.8][:, 1])
            A[i] = R * (fl(v1[b], W1[b]) / fl(sv, sw) * 0.97)
            continue
        if n in ("Hips", "Spine", "Spine1", "Spine2", "Neck"):
            q = lambda v, w: np.percentile(np.abs(v[w[:, i] > 0.5][:, 0]), 92) if (w[:, i] > 0.5).sum() > 12 else np.nan
            y = lambda v, w: (
                np.ptp(np.percentile(v[w[:, i] > 0.5][:, 1], [5, 95])) if (w[:, i] > 0.5).sum() > 12 else np.nan
            )
            sx = q(v1[b], W1[b]) / q(sv, sw)
            sy = y(v1[b], W1[b]) / y(sv, sw)
            hw = H1[mh.IX["LeftUpLeg"]][0] / H0[mh.IX["LeftUpLeg"]][0]
            tot = (H1[mh.IX["Neck"]][2] - H1[0, 2]) / (H0[mh.IX["Neck"]][2] - H0[0, 2])
            sx = {"Hips": hw}.get(n, sx if np.isfinite(sx) else hw)
            sy = sy if np.isfinite(sy) else sx
            sx = np.clip(sx, tot * 0.8, tot * 1.25)
            sy = np.clip(sy, tot * 0.8, tot * 1.15)
            A[i] = np.diag([sx * 0.97, sy * 0.95, tot])
            continue
        rr = (
            np.clip(rr, l * 0.72, l * 1.35)
            * 0.96
            * (
                0.93
                if c == "woman"
                and n != "UpLeg"
                and any(q in n for q in ("Arm", "Hand", "Shoulder", "Thumb", "Index", "Middle", "Ring", "Pinky"))
                else 1.0
            )
        )
        d = unit(d0)
        A[i] = R @ (np.eye(3) * rr + np.outer(d, d) * (l - rr))
    # torso joints: keep one common map along the spine so vertebrae stay stacked
    sp = [mh.IX[n] for n in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")]
    T = np.zeros_like(H0)
    for i in range(len(H0)):
        T[i] = H1[i]
    z0 = H0[sp, 2]
    tz = (H1[mh.IX["Neck"]][2] - H1[0, 2]) / (H0[mh.IX["Neck"]][2] - H0[0, 2])
    for i in sp[1:4]:
        T[i] = [
            0,
            np.interp(H0[i, 2], H0[[sp[0], sp[4]], 2], H1[[sp[0], sp[4]], 1])
            + (H0[i, 1] - np.interp(H0[i, 2], H0[[sp[0], sp[4]], 2], H0[[sp[0], sp[4]], 1])) * tz,
            H1[0, 2] + (H0[i, 2] - H0[0, 2]) * tz,
        ]
    i = mh.IX["Head"]
    S1 = acc.skull(v1)
    T[i] = np.array([0, S1["eye"][:, 1].mean(), S1["ez"]]) - A[i] @ (np.array([0, -0.1589, 1.5409]) - H0[i])
    for S_ in ("Left", "Right"):
        f_, t_ = mh.IX[S_ + "Foot"], mh.IX[S_ + "ToeBase"]
        T[t_] = T[f_] + A[f_] @ (H0[t_] - H0[f_])
    W = W.copy()  # toes ride with the foot: the scanned toe joint sits elsewhere than the rig's
    for S_ in ("Left", "Right"):
        W[:, mh.IX[S_ + "Foot"]] += W[:, mh.IX[S_ + "ToeBase"]]
        W[:, mh.IX[S_ + "ToeBase"]] = 0
    P = np.zeros_like(V)
    for i in range(len(H0)):
        w = W[:, i]
        if w.any():
            P += w[:, None] * ((V - H0[i]) @ A[i].T + T[i])
    n = G.normals(P, F)
    g = GLB()
    par = mh.PARI
    nb = len(mh.ORDER)
    for i, nme in enumerate(mh.ORDER):
        g.g["nodes"].append(
            dict(name=nme, translation=gl((H1[i] - (H1[par[i]] if par[i] >= 0 else 0))[None])[0].tolist())
        )
        if par[i] >= 0:
            g.g["nodes"][par[i]].setdefault("children", []).append(i)
    ib = np.tile(np.eye(4), (nb, 1, 1))
    ib[:, 3, :3] = -gl(H1)
    g.g["skins"].append(
        dict(joints=list(range(nb)), inverseBindMatrices=g.acc(ib.reshape(nb, 16).astype("f4"), "MAT4"), skeleton=0)
    )
    i4 = np.argsort(-W, 1)[:, :4]
    w4 = np.take_along_axis(W, i4, 1)
    w4 = np.round(w4 / w4.sum(1, keepdims=True) * 255).astype(int)
    w4[:, 0] += 255 - w4.sum(1)
    i4[w4 == 0] = 0
    rough = {"Muscle": 0.38, "Tendon": 0.45, "Bone": 0.6, "Cartilage": 0.35, "Tooth": 0.2, "Eye": 0.12}
    un = sorted(set(M))
    sl = np.searchsorted(un, M)
    mi = g.mesh(
        kind,
        gl(P),
        F,
        gl(n),
        None,
        i4,
        w4,
        sl,
        {k: g.material(x, rough=rough.get(x, 0.5)) for k, x in enumerate(un)},
        color=C,
    )
    meta = {}
    for cn, cl in clips.items():
        add_anim(g, cn, cl, H1, par)
        meta[cn] = {k: cl[k] for k in cl if k not in ("q", "root")}
        meta[cn].update(duration=round((len(cl["q"]) - 1) / cl["fps"], 4), frames=len(cl["q"]))
    g.g["nodes"].append(dict(name="character", children=[0, mi]))
    g.g["scenes"][0]["nodes"] = [len(g.g["nodes"]) - 1]
    g.save(out)
    json.dump(
        dict(character=c, layer=kind, triangles=len(F), joints=nb, clips=meta),
        open(out[:-4] + ".json", "w"),
        separators=(",", ":"),
    )
    print(os.path.basename(out), len(F), round(os.path.getsize(out) / 1e6, 2), "MB")


if __name__ == "__main__":
    cl = pickle.load(open(mh.work("kitclips.pkl"), "rb"))
    K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for c in mh.CHAR:
        for k in ("muscles", "skeleton"):
            build(c, k, cl[c], f"{K}/models/human_{c}_{k}.glb")
