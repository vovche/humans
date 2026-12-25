"""Assemble one GLB per character: body segments, wardrobe, hair, accessories, morphs, (optional) animations."""

import numpy as np, mh, garments as G, swim, gear, acc, hair, tex, glb, json, sys, os, pickle, time
from scipy.spatial import cKDTree
import trimesh


def T(p, k=1.0):
    return [(p, k)]


def LR(p, k=1.0):
    return [(p.replace("*", "l"), k), (p.replace("*", "r"), k)]


FACE = {  # name: (positive targets, negative targets)
    "headWidth": (T("head/head-scale-horiz-incr"), T("head/head-scale-horiz-decr")),
    "headHeight": (T("head/head-scale-vert-incr"), T("head/head-scale-vert-decr")),
    "faceRound": (T("head/head-round"), T("head/head-square")),
    "faceTaper": (T("head/head-invertedtriangular"), T("head/head-triangular")),
    "faceFat": (T("head/head-fat-incr"), T("head/head-fat-decr")),
    "forehead": (T("forehead/forehead-scale-vert-incr"), T("forehead/forehead-scale-vert-decr")),
    "cheekbones": (LR("cheek/*-cheek-bones-incr"), LR("cheek/*-cheek-bones-decr")),
    "cheeks": (LR("cheek/*-cheek-volume-incr"), LR("cheek/*-cheek-volume-decr")),
    "jawWidth": (T("chin/chin-width-incr"), T("chin/chin-width-decr")),
    "jawAngle": (T("chin/chin-bones-incr"), T("chin/chin-bones-decr")),
    "chinLength": (T("chin/chin-height-incr"), T("chin/chin-height-decr")),
    "chinForward": (T("chin/chin-prominent-incr"), T("chin/chin-prominent-decr")),
    "noseWidth": (T("nose/nose-scale-horiz-incr"), T("nose/nose-scale-horiz-decr")),
    "noseLength": (T("nose/nose-scale-vert-incr"), T("nose/nose-scale-vert-decr")),
    "noseForward": (T("nose/nose-scale-depth-incr"), T("nose/nose-scale-depth-decr")),
    "noseHump": (T("nose/nose-hump-incr"), T("nose/nose-hump-decr")),
    "noseTip": (T("nose/nose-point-up"), T("nose/nose-point-down")),
    "nostrils": (T("nose/nose-nostrils-width-incr"), T("nose/nose-nostrils-width-decr")),
    "eyeSize": (LR("eyes/*-eye-scale-incr"), LR("eyes/*-eye-scale-decr")),
    "eyeDistance": (LR("eyes/*-eye-trans-out"), LR("eyes/*-eye-trans-in")),
    "eyeHeight": (LR("eyes/*-eye-trans-up"), LR("eyes/*-eye-trans-down")),
    "eyeTilt": (LR("eyes/*-eye-corner2-up"), LR("eyes/*-eye-corner2-down")),
    "eyeFold": (LR("eyes/*-eye-epicanthus-in"), LR("eyes/*-eye-epicanthus-out")),
    "browHeight": (T("eyebrows/eyebrows-trans-up"), T("eyebrows/eyebrows-trans-down")),
    "browAngle": (T("eyebrows/eyebrows-angle-up"), T("eyebrows/eyebrows-angle-down")),
    "mouthWidth": (T("mouth/mouth-scale-horiz-incr"), T("mouth/mouth-scale-horiz-decr")),
    "mouthHeight": (T("mouth/mouth-trans-up"), T("mouth/mouth-trans-down")),
    "lipUpper": (T("mouth/mouth-upperlip-volume-incr"), T("mouth/mouth-upperlip-volume-decr")),
    "lipLower": (T("mouth/mouth-lowerlip-volume-incr"), T("mouth/mouth-lowerlip-volume-decr")),
    "earSize": (LR("ears/*-ear-scale-incr"), LR("ears/*-ear-scale-decr")),
    "earOut": (LR("ears/*-ear-wing-incr"), LR("ears/*-ear-wing-decr")),
    "neckWidth": (
        T("neck/neck-scale-horiz-incr") + T("neck/neck-scale-depth-incr"),
        T("neck/neck-scale-horiz-decr") + T("neck/neck-scale-depth-decr"),
    ),
}
U = "expression/units/caucasian/"
EXPR = {
    "smile": T(U + "mouth-corner-puller", 0.95) + T(U + "eye-left-slit", 0.35) + T(U + "eye-right-slit", 0.35),
    "sad": T(U + "mouth-depression", 0.8)
    + T(U + "eyebrows-left-inner-up", 0.9)
    + T(U + "eyebrows-right-inner-up", 0.9),
    "angry": T(U + "eyebrows-left-down", 1.0)
    + T(U + "eyebrows-right-down", 1.0)
    + T(U + "mouth-compression", 0.6)
    + T(U + "nose-left-elevation", 0.4)
    + T(U + "nose-right-elevation", 0.4)
    + T(U + "eye-left-slit", 0.4)
    + T(U + "eye-right-slit", 0.4),
    "surprise": T(U + "eyebrows-left-up", 1.0)
    + T(U + "eyebrows-right-up", 1.0)
    + T(U + "eye-left-opened-up", 0.9)
    + T(U + "eye-right-opened-up", 0.9)
    + T(U + "mouth-open", 0.45),
    "mouthOpen": T(U + "mouth-open", 0.9),
    "pucker": T(U + "mouth-pursing", 0.9) + T(U + "mouth-protusion", 0.3),
    "blinkLeft": T(U + "eye-left-closure", 1.0),
    "blinkRight": T(U + "eye-right-closure", 1.0),
}
S = mh.S2 * 0.1


def sumt(l):
    return sum(k * mh.target(p) for p, k in l)


def morphs(c):
    M = {}
    for n, (a, b) in FACE.items():
        M[n] = 0.5 * (sumt(a) - sumt(b)) @ S.T * (0.85 if c in ("girl", "boy") else 1.0)
    ch = mh.CHAR[c]
    W = mh.weights()
    h = np.clip((W[:, mh.IX["Head"]] - 0.2) / 0.6, 0, 1)[:, None]
    ax = mh.GV["joint-head"]

    def mac(**k):
        d = (mh.macro(dict(ch, **k)) - mh.macro(ch)) @ S.T
        return d

    for n, r in (("african", (1, 0, 0)), ("asian", (0, 1, 0))):
        d = mac(race=r)
        M[n] = (d - d[ax].mean(0)) * h
    if c in ("man", "woman"):
        d = mac(age=70)
        M["age"] = (d - d[ax].mean(0)) * h
    for n, l in EXPR.items():
        M[n] = sumt(l) @ S.T
    foot = np.unique(mh.FQ[mh.BODY])
    v0 = mh.body(c)
    sole = foot[v0[foot][:, 2] < 0.03]

    def bodym(lo, hi):
        d = (mh.macro(dict(ch, **hi)) - mh.macro(dict(ch, **lo))) @ S.T * 0.5
        d -= d[sole].mean(0) * [0, 0, 1]
        J = [f"joint-{k}-{q}" for k in "lr" for q in ("hand", "ankle")]
        return d * (1 - h * 0.55)

    M["weight"] = bodym(dict(weight=0.12), dict(weight=0.88))
    if c in ("man", "woman"):
        M["muscle"] = bodym(dict(muscle=0.2), dict(muscle=1.0))
    return M


gl = lambda a: np.c_[a[:, 0], a[:, 2], -a[:, 1]]


def jw(W):
    W = mh.prune(W) if (W > 0).sum(1).max() > 4 else W
    i = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, i, 1)
    w = np.round(w / w.sum(1, keepdims=True) * 255).astype(int)
    w[:, 0] += 255 - w.sum(1)
    i[w == 0] = 0
    return i, w


def build(c, out, clips=None, sims=None, dens=0.62, log=print):
    t0 = time.time()
    v = mh.body(c)
    H = mh.heads(v)
    W = mh.prune(mh.weights())
    M = morphs(c)
    bt = G.tris(mh.FQ[mh.BODY])
    sc = (v[bt].max((0, 1))[2] / 1.7) ** 0.5
    N = G.normals(v, bt)
    g = glb.GLB()
    info = dict(items={}, morphs={}, lift={})
    Hr = H.copy()
    parents = mh.PARI
    # skeleton
    nb = len(mh.ORDER)
    for i, n in enumerate(mh.ORDER):
        p = parents[i]
        l = Hr[i] - (Hr[p] if p >= 0 else 0)
        g.g["nodes"].append(dict(name=n, translation=gl(l[None])[0].tolist()))
    for i in range(nb):
        if parents[i] >= 0:
            g.g["nodes"][parents[i]].setdefault("children", []).append(i)
    bag = gear.hand_point(gear.Body(v, H, W, M))  # one more joint, in the left hand, for things that hang
    Hr = np.r_[Hr, bag[None]]
    lh = mh.IX["LeftHand"]
    g.g["nodes"].append(dict(name="LeftBag", translation=gl((bag - Hr[lh])[None])[0].tolist()))
    g.g["nodes"][lh].setdefault("children", []).append(nb)
    ib = np.tile(np.eye(4), (nb + 1, 1, 1))
    ib[:, 3, :3] = -gl(Hr)
    g.g["skins"].append(
        dict(
            joints=list(range(nb + 1)),
            inverseBindMatrices=g.acc(ib.reshape(nb + 1, 16).astype("f4"), "MAT4"),
            skeleton=0,
        )
    )
    roots = [0]
    mat = dict(
        head=g.material("skin_head", rough=0.55),
        body=g.material("skin_body", rough=0.6),
        eye=g.material("eye", rough=0.08),
        lash=g.material("lash", (0, 0, 0, 1), 0.8, alpha="MASK", double=True),
        teeth=g.material("teeth", (0.86, 0.82, 0.75, 1), 0.3),
        tongue=g.material("tongue", (0.55, 0.2, 0.2, 1), 0.4),
        hair=g.material("hair", rough=0.5, alpha="MASK", double=True),
        tie=g.material("hair_tie", (0.1, 0.1, 0.12, 1), 0.8),
    )

    def put(slot, name, vv, ff, uv, WW, slots, mats, mo, nn=None, col=None, tol=3e-4, extras={}, mtol=2e-4):
        j, w = jw(WW)
        mo = {k: gl(d) for k, d in mo.items() if np.abs(d).max() > tol}
        nn = G.normals(vv, ff) if nn is None else nn
        node = slot if name is None else f"{slot}_{name}"
        roots.append(
            g.mesh(
                node,
                gl(vv),
                ff,
                gl(nn),
                uv,
                j,
                w,
                slots,
                mats,
                mo,
                col,
                extras=dict(slot=slot, item=name or slot, **extras),
                mtol=mtol,
            )
        )
        if name:
            info["items"].setdefault(slot, {})[name] = dict(tris=len(ff), **extras)

    z0 = lambda f: np.zeros(len(f), int)
    # ---- body segments
    idm = G.fields(
        G.M(
            G.csr_matrix(np.eye(1)) if False else __import__("scipy.sparse", fromlist=["eye"]).eye(mh.NV).tocsr(),
            bt,
            None,
            {},
        )
    )
    a, l = idm.F["arm"], idm.F["leg"]
    a = np.where(
        (a < 0) & (idm.F["w_arm"] > 0.5), gear.along_arm(G.REF, mh.heads(G.REF)), a
    )  # fingertips below the hip
    qf = mh.visible_body_faces()
    hdw = W[:, mh.IX["Head"]] + W[:, mh.IX["Neck"]]
    nz = mh.heads(G.REF)[mh.IX["Neck"]]
    fa = a[qf].mean(1)
    fl = l[qf].mean(1)
    fz = G.REF[qf].mean(1)
    isarm = (fa > 0.05) & (np.abs(fz[:, 0]) > 0.17)
    seg = np.where(
        isarm,
        np.where(fa < 0.95, "arms", np.where(fa < 1.86, "forearms", "hands")),
        np.where(
            fz[:, 2] > 1.25,
            "head",
            np.where(fl < 1.02, "thighs", np.where(fl < 1.70, "shins", np.where(fl < 1.93, "ankles", "feet"))),
        ),
    )
    huv, _ = tex.head_uv()
    fu = mh.FU[mh.BODY]
    key = {tuple(q): u for q, u in zip(map(tuple, mh.FQ[mh.BODY]), fu)}
    bu = np.zeros((mh.NV, 2))
    for q, u in zip(mh.FQ[mh.BODY], fu):
        bu[q] = mh.UV[u]
    for s in ("head", "arms", "forearms", "hands", "thighs", "shins", "ankles", "feet"):
        f = G.tris(qf[seg == s])
        if s == "head":
            p = huv[f]
            wrap = np.ptp(p[:, :, 0], 1) > 0.5
            f = f.copy()
            ext = {}
            src = list(range(mh.NV))
            uv = [*huv]
            for r in np.where(wrap)[0]:
                for k in range(3):
                    i = f[r, k]
                    if huv[i, 0] < 0.5:
                        if i not in ext:
                            ext[i] = len(src)
                            src.append(i)
                            uv.append(huv[i] + [1, 0])
                        f[r, k] = ext[i]
            src = np.array(src)
            uv = np.array(uv)
            uv[:, 1] = 1 - uv[:, 1]
            put("head", None, v[src], f, uv, W[src], z0(f), {0: mat["head"]}, {k: d[src] for k, d in M.items()}, N[src])
        else:
            put(
                s,
                None,
                v,
                f,
                np.c_[bu[:, 0], 1 - bu[:, 1]] * 3,
                W,
                z0(f),
                {0: mat["body"]},
                {k: M[k] for k in ("weight", "muscle") if k in M},
                N,
            )
    adult = c in swim.FOR
    if adult:  # chest, belly and hips, with permanent cut-outs under the smallest swimsuit
        vis = {tuple(q) for q in qf}
        rest = np.array([q for q in mh.FQ[mh.BODY] if tuple(q) not in vis])
        bu3 = np.c_[bu[:, 0], 1 - bu[:, 1]] * 3
        m = swim.torso(c, G.tris(rest))
        fz_ = m.F["z"][m.f].mean(1)
        tv = m.B @ v
        tn = m.B @ N
        tn /= np.linalg.norm(tn, axis=1, keepdims=True)
        tW = m.B @ W
        for s, k_ in (("hips", fz_ < 0.045), ("belly", (fz_ >= 0.045) & (fz_ < 0.42)), ("chest", fz_ >= 0.42)):
            put(
                s,
                None,
                tv,
                m.f[k_],
                m.B @ bu3,
                tW,
                z0(m.f[k_]),
                {0: mat["body"]},
                {k: m.B @ M[k] for k in ("weight", "muscle")},
                tn,
            )
    HW = np.zeros((1, nb))
    HW[0, mh.IX["Head"]] = 1
    hW = lambda n: np.repeat(HW, n, 0)
    # ---- eyes, lashes, teeth
    ev = []
    ef = []
    eu = []
    em = {k: [] for k in M}
    n0 = 0
    for s in "lr":
        q = mh.GV[f"helper-{s}-eye"]
        p = v[q]
        ce = (p.max(0) + p.min(0)) / 2
        r = (np.ptp(p, 0) / 2).mean()
        lat = np.radians([0, 8, 16, 24, 30, 36, 48, 64, 84, 110])
        nl = 24
        pts = []
        for a_ in lat:
            for j in range(nl):
                t = 2 * np.pi * j / nl
                pts.append(
                    [
                        np.sin(a_) * np.cos(t),
                        -np.cos(a_) - 0.06 * max(0, np.cos(a_ * 2.6)) * (a_ < 0.6),
                        np.sin(a_) * np.sin(t),
                    ]
                )
        pts = np.array(pts)
        R_ = np.sin(np.radians(33))
        uv = 0.5 + pts[:, [0, 2]] * [0.5, -0.5] / R_ * 0.5 * 1.0
        ev.append(ce + pts * r)
        eu.append(np.clip(uv, -0.6, 1.6))
        f = acc.grid(nl, len(lat))
        ef.append(f[:, ::-1] + n0)
        n0 += len(pts)
        for k, d in M.items():
            dc = d[q].mean(0)
            rr = 1 + ((d[q] * (p - ce)).sum(1) / ((p - ce) ** 2).sum(1)).mean()
            em[k].append(dc + pts * r * (rr - 1))
    e_ = np.concatenate(ev)
    f = np.concatenate(ef)
    fn = G.normals(e_, f)
    if (fn[0] @ np.array([0, -1, 0])) < 0:
        f = f[:, ::-1]
    put(
        "eyes",
        None,
        e_,
        f,
        np.concatenate(eu),
        hW(len(e_)),
        z0(f),
        {0: mat["eye"]},
        {k: np.concatenate(d) for k, d in em.items()},
    )

    def helper(sel, name, m, uvfix=None):
        q = mh.FQ[sel]
        u = mh.FU[sel]
        ids = np.unique(q)
        f = G.tris(q)
        uv = np.zeros((mh.NV, 2))
        for a_, b_ in zip(q, u):
            uv[a_] = mh.UV[b_]
        uv[:, 1] = 1 - uv[:, 1]
        if uvfix:
            uv = uvfix(uv, ids)
        put(
            name,
            None,
            v,
            f,
            uv,
            hW(mh.NV),
            z0(f),
            {0: m},
            {k: d for k, d in M.items() if np.abs(d[ids]).max() > 3e-4 and k not in ("weight", "muscle")},
            tol=0,
        )

    sel = np.isin(
        mh.FG, ["helper-l-eyelashes-1", "helper-l-eyelashes-2", "helper-r-eyelashes-1", "helper-r-eyelashes-2"]
    )

    def lashuv(uv, ids):
        o = uv.copy()
        for s in "lr":
            for t_ in "12":
                i = np.unique(mh.FQ[mh.FG == f"helper-{s}-eyelashes-{t_}"])
                if len(i) == 0:
                    continue
                p = v[i]
                x = p[:, 0]
                ec = v[mh.GV[f"helper-{s}-eye"]].mean(0)
                er = np.ptp(v[mh.GV[f"helper-{s}-eye"]][:, 0]) / 2
                d = np.linalg.norm(p - ec, axis=1) / er
                b = np.digitize(x, np.linspace(x.min(), x.max(), 9))
                lo = np.array([d[b == k].min() if (b == k).any() else 1 for k in range(11)])
                hi = np.array([d[b == k].max() if (b == k).any() else 1.1 for k in range(11)])
                o[i, 0] = (x - x.min()) / np.ptp(x)
                o[i, 1] = 1 - (d - lo[b]) / np.maximum(hi[b] - lo[b], 0.02)
        return o

    helper(sel, "lashes", mat["lash"], lashuv)
    helper(np.isin(mh.FG, ["helper-upper-teeth", "helper-lower-teeth"]), "teeth", mat["teeth"])
    helper(mh.FG == "helper-tongue", "tongue", mat["tongue"])
    # ---- garments
    PRINT = (
        "tee",
        "longsleeve",
        "hoodie",
        "tank",
        "oversize",
        "herosuit",
        "jacket",
        "haori",
        "combat_shirt",
        "field_jacket",
        "vest",
    )

    def put_print(slot_, item, pr):
        ms = {0: g.material(slot_, rough=0.8, alpha="BLEND", double=True)}
        put(slot_, item, pr["v"], pr["f"], pr["uv"], pr["W"], z0(pr["f"]), ms, pr["mo"], pr["n"])

    hides = {
        "tee": ["arms_part"],
        "longsleeve": ["arms", "forearms"],
        "hoodie": ["arms", "forearms"],
        "shirt": ["arms", "forearms"],
        "jacket": ["arms", "forearms"],
        "jeans": ["thighs", "shins"],
        "sweatpants": ["thighs", "shins"],
        "leggings": ["thighs", "shins"],
        "baggy": ["thighs", "shins"],
        "oversize": ["arms_part"],
        "herosuit": ["arms", "forearms"],
        "haori": ["arms"],
        "combat_shirt": ["arms", "forearms"],
        "field_jacket": ["arms", "forearms"],
        "cargo": ["thighs", "shins"],
    }
    for k_ in ("tee", "longsleeve", "hoodie", "shirt", "tank", "under_top", "oversize", "herosuit", "combat_shirt"):
        hides[k_] = hides.get(k_, []) + ["chest", "belly"]
    for k_ in ("jeans", "sweatpants", "leggings", "shorts", "skirt", "under_bottom", "under_slip", "baggy", "cargo"):
        hides[k_] = hides.get(k_, []) + ["hips"]
    hides = {k_: [h for h in x if adult or h not in ("chest", "belly", "hips")] for k_, x in hides.items()}
    hides.update(swim.HIDES)
    slotn = {"jacket": "outer", "haori": "outer", "field_jacket": "outer", "vest": "outer"}
    bm = {k: M[k] for k in ("weight", "muscle") if k in M}
    cache = sims if sims is not None else {}
    if adult:
        G.DEF.update({k: (None, o) for k, o in swim.DEF.items()})
        ST = swim.make()
    names = [
        n
        for n in G.TOPO
        if not (c == "man" and n == "under_top") and n not in swim.DEF and (adult or n not in G.ADULT_ONLY)
    ] + swim.FOR.get(c, [])
    if adult:
        G.TOPO.update(ST)
    for n in names:
        m = G.TOPO[n]
        o = G.DEF[n][1]
        q = cache.get((c, n))
        if q is None:
            q = G.shape(n, v, H, sc)
            if o["sim"]:
                import sim

                z = m.F["z"]
                pin = (
                    np.clip((z - 0.02) / 0.04, 0, 1)
                    if o.get("pin")
                    else np.clip((z - 0.93) / 0.05, 0, 1) * (m.F["arm"] < 0.1)
                )
                q = sim.cloth(G.collider(v, bt, not o.get("pin"), sc), bt, {n: (q, m.f, pin, 15.0)})[n]
                if n == "skirt":
                    q = G.skirt_out(q, v, H, sc, 0.009)
            cache[(c, n)] = q
        bW = m.B @ W
        dm = {k: m.B @ d for k, d in bm.items()}
        uv = m.uv
        tight = n.startswith("under") or n in swim.SHAPES or o.get("tight")
        if tight:
            vv, ff, uu, sl, src = q, m.f, uv, z0(m.f), np.arange(len(q))
        else:
            vv, ff, uu, sl, src = G.finish(n, q, m.f, uv, sc)
        ww = bW[src]
        if n == "skirt":  # skirts follow the hips more than single legs
            LL, RL, HI = mh.IX["LeftUpLeg"], mh.IX["RightUpLeg"], mh.IX["Hips"]
            x = np.clip(vv[:, 0] / (0.075 * sc) * 0.5 + 0.5, 0, 1)
            lg = np.clip(m.F["leg"][src] / 0.30, 0, 1) * 0.93
            ww = np.zeros_like(ww)
            ww[:, LL] = lg * x
            ww[:, RL] = lg * (1 - x)
            ww[:, HI] = 1 - lg
        else:
            A = G.adj(ff, len(vv))
            for _ in range(6):
                ww = 0.5 * ww + 0.5 * (A @ ww)
            ww = mh.prune(ww)
            bt_ = src != np.arange(len(src))
            ww[bt_] = ww[src[bt_]]
        slot = (
            {"under_top": "base", "under_bottom": "base", "under_slip": "base"}.get(n)
            or slotn.get(n)
            or ("bottom" if o.get("pin") or n in ("leggings",) else "top")
        )
        nm = n.replace("under_", "")
        if n in swim.SLOT:
            slot, nm = swim.SLOT[n]
        if n == "haori":  # contrasting band along the opening and the sleeve ends
            sl = (G.trim(m)[src][ff].mean(1) < 0).astype(int)
        rough = 0.9
        mats = {
            0: g.material(f"{slot}_a", rough=rough, double=True),
            1: g.material(f"{slot}_b", rough=0.7, double=True),
        }
        mo = {k: d[src] for k, d in dm.items()}
        NN = G.normals(vv, ff)
        sm = G.adj(ff, len(vv))
        for _ in range(6):
            NN = 0.4 * NN + 0.6 * (sm @ NN)
        NN /= np.linalg.norm(NN, axis=1, keepdims=True) + 1e-9
        NN = NN[src] if len(src) == len(NN) else NN
        if slot == "bottom" and not tight:  # tucked away where a top covers it
            hz = H[mh.IX["LeftUpLeg"]][2]
            mo["underTop"] = (
                -NN
                * (
                    (0.024 if n == "skirt" else 0.034)
                    * sc
                    * np.clip((vv[:, 2] - hz - (0.004 if n != "skirt" else -0.030) * sc) / (0.022 * sc), 0, 1)
                )[:, None]
            )
        if slot == "top" and not tight:
            mo["underOuter"] = -NN * (0.012 * sc)
        put(
            slot,
            nm,
            vv,
            ff,
            uu * 70,
            ww,
            sl,
            mats,
            mo,
            extras=dict(
                hides=hides.get(n, []),
                **swim.EXTRA.get(n, {}),
                **(
                    {"fabric": "denim"}
                    if n == "jeans"
                    else {"fabric": "knit"}
                    if n in ("hoodie", "longsleeve", "sweatpants")
                    else {}
                ),
            ),
        )
        if n == "tee":
            on = (m.F["arm"] < 0.1) & (m.F["z"] > -0.02)
            cloth = (q[on], NN[: len(q)][on], ww[: len(q)][on], {k: mo[k][: len(q)][on] for k in dm})
        if n in PRINT:
            tz = lambda t: H[mh.IX["Hips"]][2] + t * (H[mh.IX["Neck"]][2] - H[mh.IX["Hips"]][2])
            wd = 0.225 * H[mh.IX["LeftArm"]][0] / 0.17
            for side, slot_ in (("front", "print_" + slot), ("back", "printback_" + slot)):
                if slot == "outer" and side == "front":
                    continue
                pr = gear.patch(
                    vv[: len(q)],
                    ff[: len(m.f)],
                    ww[: len(q)],
                    {k: d[: len(q)] for k, d in mo.items()},
                    (0, tz(0.63 if side == "front" else 0.62)),
                    wd,
                    wd,
                    side == "back",
                )
                put_print(slot_, nm, pr)
    # ---- gloves, masks, capes, bags
    for p_ in gear.everything(v, H, W, M, cloth)[0]:
        # uniform headwear is for adults only, like the uniforms themselves
        if not adult and p_.item in ("combat_helmet", "beret"):
            continue
        n_ = G.normals(p_.v, p_.f)
        if p_.slot in ("gloves", "back", "neck", "mask"):
            sm = G.adj(p_.f, len(p_.v))
            n_ = gear.unit(0.4 * n_ + 0.6 * (sm @ n_))
        s_ = p_.slot
        metal = 0.3 if p_.x.get("metal") else 0
        ms = {
            0: g.material(
                f"{s_}_a" + ("_metal" if metal else ""), rough=0.32 if metal else 0.75, metal=metal, double=True
            ),
            1: g.material(f"{s_}_b", rough=0.7, double=True),
            2: g.material(f"{s_}_c", (0.75, 0.72, 0.66, 1), 0.35, 0.3, double=True)
            if s_ in ("bag", "back")
            else g.material(f"{s_}_c", rough=0.95),
        }
        fit = p_.slot == "mask"
        put(
            s_,
            p_.item,
            p_.v,
            p_.f,
            p_.uv,
            p_.W,
            p_.sl,
            ms,
            p_.mo,
            n_,
            extras=p_.x,
            tol=1e-3 if fit else 3e-4,
            mtol=4e-4 if fit else 2e-4,
        )
        for slot_, pr in (p_.prints or {}).items():
            put_print(slot_, p_.item, pr)
    # ---- shoes
    qb = np.unique(mh.FQ[mh.BODY])
    KT = cKDTree(v[qb])
    for n in ("sneakers", "boots", "shoes", "flats"):
        vv, ff, sl, li = acc.shoe(v, H, W, n)
        d, i = KT.query(vv, k=12)
        w = 1 / (d + 0.004) ** 2
        w /= w.sum(1, keepdims=True)
        ww = np.einsum("nk,nkj->nj", w, W[qb[i]])
        side = vv[:, 0] > 0
        for k_, j_ in mh.IX.items():
            if "Right" in k_:
                ww[side, j_] = 0
            if "Left" in k_:
                ww[~side, j_] = 0
        ww /= ww.sum(1, keepdims=True)
        for _ in range(2):
            A = G.adj(ff, len(vv))
            ww = 0.5 * ww + 0.5 * (A @ ww)
        ms = {
            0: g.material("shoes_a", rough=0.55),
            1: g.material("shoes_sole", (0.85, 0.84, 0.80, 1), 0.8),
            2: g.material("shoes_b", rough=0.6),
            3: g.material("shoes_lace", (0.9, 0.9, 0.88, 1), 0.9),
        }
        put(
            "shoes",
            n,
            vv,
            ff,
            None,
            mh.prune(ww),
            sl,
            ms,
            {},
            extras=dict(lift=round(float(li), 4), hides=["feet"] + (["ankles"] if n == "boots" else [])),
        )
    # ---- head items: morph deltas from the nearest head surface
    hv = qb[
        (W[qb, mh.IX["Head"]] > 0.6)
        & (np.abs(v[qb][:, 0]) < np.abs(v[qb[W[qb, mh.IX["Head"]] > 0.6]][:, 0]).max() * 0.93)
    ]
    HT = cKDTree(v[hv])
    fm = [k for k in M if k not in ("weight", "muscle")]

    def headm(vv, k, names):
        d, i = HT.query(vv, k=k)
        w = 1 / (d + 0.006) ** 2
        w /= w.sum(1, keepdims=True)
        return {n: (M[n][hv[i]] * w[..., None]).sum(1) for n in names}

    big = [
        k
        for k in fm
        if k in ("headWidth", "headHeight", "faceRound", "faceTaper", "faceFat", "forehead", "african", "asian", "age")
    ]
    rims = {}
    for n in ("cap", "beanie", "fedora", "bucket", "sunhat"):
        vv, ff, sl, rim = acc.hat(v, n)
        rims[n] = rim
        mm = {k: d for k, d in headm(vv, 90, big).items() if np.abs(d).max() > 0.002}
        uv = np.c_[np.arctan2(vv[:, 0], vv[:, 1]) * 3, vv[:, 2] * 18]
        put(
            "hat",
            n,
            vv,
            ff,
            uv,
            hW(len(vv)),
            sl,
            {
                0: g.material("hat_a", rough=0.9, double=True),
                1: g.material("hat_b", rough=0.85, double=True),
                2: g.material("hat_c", rough=0.95),
            },
            mm,
            extras=dict(fabric="knit") if n == "beanie" else {},
        )
    for n in ("round", "square", "aviator", "cateye", "sport"):
        vv, ff, sl = acc.glasses(v, n)
        mm = headm(vv, 60, big + ["eyeDistance", "eyeHeight", "noseForward", "noseWidth", "earSize"])
        for k, d in mm.items():
            mm[k] = d * 0.4 + 0.6 * np.stack(
                [
                    d[:, 0].mean() * 0
                    + np.sign(vv[:, 0]) * np.abs(d[:, 0]).mean() * np.sign((d[:, 0] * np.sign(vv[:, 0])).mean()),
                    np.full(len(d), d[:, 1].mean()),
                    np.full(len(d), d[:, 2].mean()),
                ],
                1,
            )
        put(
            "glasses",
            n,
            vv,
            ff,
            None,
            hW(len(vv)),
            sl,
            {
                0: g.material("glasses_frame", (0.03, 0.03, 0.03, 1), 0.3),
                1: g.material("glasses_lens", (0.05, 0.06, 0.08, 0.35), 0.05, alpha="BLEND", double=True),
                2: g.material("glasses_temple", (0.03, 0.03, 0.03, 1), 0.35),
            },
            mm,
        )
    # ---- hair
    for n in hair.STYLES:
        vv, ff, uv, nn, sh = hair.style(v, n, dens=dens * {"crop": 1.5, "messy": 1.45, "sidepart": 1.35}.get(n, 1.0))
        tie = sh < 0
        sl = np.where(tie[ff].all(1), 1, 0)
        ww = hW(len(vv)).copy()
        nk = H[mh.IX["Neck"]][2]
        low = np.clip((nk + 0.03 - vv[:, 2]) / 0.14, 0, 1) * 0.65 * (0 if n in ("ponytail", "pigtails") else 1)
        ww[:, mh.IX["Head"]] -= low
        ww[:, mh.IX["Spine2"]] += low
        mm = {
            k: d
            for k, d in headm(vv, 24, ["headWidth", "headHeight", "faceFat", "african"]).items()
            if np.abs(d).max() > 0.0025
        }
        rm = rims["cap"]
        c0 = np.array(rm["c"])
        d_ = vv - c0
        th = np.arctan2(d_[:, 0], -d_[:, 1])
        rr = np.interp(th % (2 * np.pi), np.r_[np.arange(40) / 40 * 2 * np.pi, 2 * np.pi], np.r_[rm["r"], rm["r"][0]])
        rad = np.hypot(d_[:, 0], d_[:, 1]) + 1e-9
        pz = rm["z"] + rm["tilt"] * np.cos(th) * np.minimum(rad, rr)
        k = np.clip((vv[:, 2] - pz + 0.012 * sc) / (0.022 * sc), 0, 1)
        hh = np.clip((vv[:, 2] - pz) / rm["top"], 0, None)
        lim = rr * 0.90 * np.sqrt(np.clip(1 - np.clip(hh, 0, 0.98) ** 2.3, 0, 1))
        nx = np.minimum(1, lim / rad)
        dz = np.minimum(0, (pz + rm["top"] * 0.86) - vv[:, 2])
        mm["underHat"] = np.c_[d_[:, 0] * (nx - 1) * k, d_[:, 1] * (nx - 1) * k, dz * k]
        put(
            "hair",
            n,
            vv,
            ff,
            uv,
            ww,
            sl,
            {0: mat["hair"], 1: mat["tie"]},
            mm,
            nn,
            col=np.where(tie, 1, np.clip(sh, 0, 1)),
            mtol=1.6e-3,
        )
    # ---- animation
    meta = {}
    if clips:
        for cn, cl in clips.items():
            add_anim(g, cn, cl, H, parents)
            meta[cn] = {k: cl[k] for k in cl if k not in ("q", "root")}
            meta[cn].update(duration=round((len(cl["q"]) - 1) / cl["fps"], 4), frames=len(cl["q"]))
    g.g["nodes"].append(dict(name="character", children=roots))
    g.g["scenes"][0]["nodes"] = [len(g.g["nodes"]) - 1]
    g.save(out)
    info.update(
        character=c,
        height=round(float(v[qb][:, 2].max()), 3),
        joints=nb,
        clips=meta,
        face=[k for k in M if k in FACE or k in ("african", "asian", "age")],
        expressions=list(EXPR),
        body=[k for k in ("weight", "muscle") if k in M],
    )
    del info["morphs"], info["lift"]
    json.dump(info, open(out.replace(".glb", ".json"), "w"), separators=(",", ":"))
    log(c, round(os.path.getsize(out) / 1e6, 2), "MB", round(time.time() - t0, 1), "s")
    return cache


def add_anim(g, name, c, H, par):
    from scipy.spatial.transform import Rotation as R

    q, root = c["q"], c["root"]
    T = len(q)
    t = g.acc((np.arange(T) / c["fps"]).astype("f4"), "SCALAR", mm=True)
    t1 = g.acc(np.zeros(1, "f4"), "SCALAR", mm=True)
    D = [R.from_quat(q[:, j]) for j in range(q.shape[1])]
    S = []
    C = []

    def ch(node, path, arr, ty):
        if np.ptp(arr, axis=0).max() < 1e-5:
            s_ = dict(input=t1, output=g.acc(arr[:1], ty), interpolation="LINEAR")
        else:
            s_ = dict(input=t, output=g.acc(arr, ty), interpolation="LINEAR")
        S.append(s_)
        C.append(dict(sampler=len(S) - 1, target=dict(node=node, path=path)))

    for j, p in enumerate(par):
        r = (D[j] if p < 0 else D[p].inv() * D[j]).as_quat()
        r = np.c_[r[:, 0], r[:, 2], -r[:, 1], r[:, 3]]
        s = np.sign((r[1:] * r[:-1]).sum(1))
        s[s == 0] = 1
        r[1:] *= np.cumprod(s)[:, None]
        ch(j, "rotation", r.astype("f4"), "VEC4")
    ch(0, "translation", gl(root).astype("f4"), "VEC3")
    g.g["animations"].append(dict(name=name, samplers=S, channels=C))


if __name__ == "__main__":
    K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cf = mh.work("sims.pkl")
    sims = pickle.load(open(cf, "rb")) if os.path.exists(cf) else {}
    ck = mh.work("kitclips.pkl")
    clips = pickle.load(open(ck, "rb")) if os.path.exists(ck) else {}
    os.makedirs(K + "/models", exist_ok=True)
    for c in sys.argv[1:] or mh.CHAR:
        build(c, f"{K}/models/human_{c}.glb", clips.get(c), sims)
        pickle.dump(sims, open(cf, "wb"))
