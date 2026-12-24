#!/usr/bin/env python3
"""Turn a configured avatar into one light mesh (one material, vertex colours) with baked clips.

  pip install numpy scipy scikit-image fast-simplification trimesh pillow
  python simplify.py woman -o models/human_eva_low.glb --tris 4000 --clips idle,walk,run --rig humanoid
  python simplify.py boy --config look.json --tris 1500 --rig simple --fps 15 -o models/human_boy_crowd.glb

look.json is JSON.stringify(avatar.config) from avatar-babylon.js. The result works with HumanLibrary.spawn / crowd.
"""

import json, struct, numpy as np, argparse, os, sys, re
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R, Slerp
import fast_simplification as fs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/build")
from glb import GLB

CT = {5126: "<f4", 5123: "<u2", 5121: "u1", 5125: "<u4", 5120: "i1", 5122: "<i2"}
NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)


class Src:
    def __init__(s, fn):
        b = open(fn, "rb").read()
        n = struct.unpack("<I", b[12:16])[0]
        s.g = json.loads(b[20 : 20 + n])
        s.b = b[28 + n :]

    def raw(s, v, ct, cnt, nc, off=0):
        V = s.g["bufferViews"][v]
        d = np.dtype(CT[ct])
        st = V.get("byteStride") or d.itemsize * nc
        o = V.get("byteOffset", 0) + off
        return np.lib.stride_tricks.as_strided(
            np.frombuffer(s.b, d, (st * (cnt - 1) + d.itemsize * nc) // d.itemsize, o), (cnt, nc), (st, d.itemsize)
        )

    def acc(s, i):
        a = s.g["accessors"][i]
        nc = NC[a["type"]]
        x = (
            np.zeros((a["count"], nc), "f8")
            if "bufferView" not in a
            else s.raw(a["bufferView"], a["componentType"], a["count"], nc, a.get("byteOffset", 0)).copy()
        )
        if a.get("normalized"):
            x = np.maximum(x / np.iinfo(CT[a["componentType"]]).max, -1)
        if "sparse" in a:
            p = a["sparse"]
            i_ = s.raw(p["indices"]["bufferView"], p["indices"]["componentType"], p["count"], 1)[:, 0]
            x[i_] = s.raw(p["values"]["bufferView"], a["componentType"], p["count"], nc)
        return x


lin = lambda h: np.array(
    [
        (lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)(int(h[i : i + 2], 16) / 255)
        for i in (1, 3, 5)
    ]
)
srgb = lambda h: np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def defaults(ch):  # read from the runtime so both stay in step
    t = open(HERE + "/babylon/avatar-babylon.js", encoding="utf8").read()
    t = t[t.index("DEFAULTS = {") + 11 :]
    d = 0
    for i, c in enumerate(t):
        d += (c == "{") - (c == "}")
        if d == 0:
            break
    t = re.sub(r"'", '"', re.sub(r"([{,]\s*)(\w+)\s*:", r'\1"\2":', t[: i + 1]))
    return json.loads(re.sub(r",(\s*})", r"\1", t))[ch]


def merge(a, b):
    for k, v in b.items():
        a[k] = merge(dict(a[k]), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def face_texture(c, n=1024):
    from PIL import Image

    T = lambda x: np.asarray(Image.open(f"{HERE}/textures/{x}.png").convert("L").resize((n, n)), float) / 255
    im = (
        np.asarray(Image.open(HERE + "/textures/detail.png").convert("RGB").resize((n, n)), float)
        / 255
        * srgb(c["skin"])
    )
    hair = (c.get("hair") or {}).get("color", "#3a2618")

    def add(m, col, k):
        nonlocal im
        if k > 0:
            a = (T(m) * min(k, 1))[..., None]
            im = im * (1 - a) + col * a

    g = lambda k: c.get(k) or {}
    add("blush", srgb(g("blush").get("color", "#d8605c")), g("blush").get("amount", 0))
    add("freckles", srgb("#8a5232"), g("freckles").get("amount", 0))
    add("lips", srgb(g("lips").get("color", "#b56a5e")), g("lips").get("amount", 0.5))
    add("eyeshadow", srgb(g("eyeshadow").get("color", "#6a4a6a")), g("eyeshadow").get("amount", 0))
    add("eyeliner", srgb("#140c0a"), g("eyeliner").get("amount", 0.25))
    if c.get("hair"):
        add("scalp", srgb(hair) * 0.62, 0.88)
    if g("beard").get("id"):
        add(c["beard"]["id"], srgb(c["beard"].get("color", hair)), c["beard"].get("amount", 0.9))
    if c.get("brows", {}) is not None:
        add("brow_" + g("brows").get("id", "natural"), srgb(g("brows").get("color", hair)), 0.92)
    from scipy.ndimage import gaussian_filter

    im = gaussian_filter(im, (2, 2, 0))
    return np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)


def shell(v, f, k):
    "hair cards -> closed low-poly volume"
    import trimesh
    from scipy import ndimage as nd
    from skimage.measure import marching_cubes

    p = trimesh.sample.sample_surface(trimesh.Trimesh(v, f, process=False), 30000, seed=1)[0]
    h = 0.005 * k
    lo = p.min(0) - 6 * h
    g = np.zeros(np.ceil((p.max(0) - lo) / h).astype(int) + 7, bool)
    g[tuple(((p - lo) / h).astype(int).T)] = 1
    d = nd.gaussian_filter(nd.distance_transform_edt(~nd.binary_closing(g, iterations=2)), 1.0)
    V, F, _, _ = marching_cubes(-d, -1.05)
    m = trimesh.Trimesh(V * h + lo, F)
    c = max(m.split(only_watertight=False), key=lambda x: len(x.faces))
    return np.asarray(c.vertices), np.asarray(c.faces)


def main(a):
    s = Src(f"{HERE}/models/human_{a.character}.glb")
    info = json.load(open(f"{HERE}/models/human_{a.character}.json"))
    c = defaults(a.character)
    if a.config:
        c = merge(c, json.load(open(a.config)))
    g = s.g
    slots = ("top", "outer", "bottom", "shoes", "hat", "glasses", "hair", "gloves", "neck", "mask", "back", "bag")
    gear = {"gloves": "#2b2b30", "neck": "#c33a2a", "mask": "#2b2b30", "back": "#c33a2a", "bag": "#d9c7a3"}
    sel = {k: (c[k]["id"] if isinstance(c.get(k), dict) else c.get(k)) for k in slots}
    hid = {h for k in slots if sel[k] and sel[k] != "buzz" for h in info["items"][k][sel[k]].get("hides", [])}
    bi = info["items"].get("base", {})
    px = info["items"]["top"].get(sel["top"], {}) if sel["top"] else {}
    bon = {
        "top": not sel["top"] and "top" in bi,
        "bottom": sel["bottom"] == "shorts" if sel["bottom"] else not px.get("onepiece"),
        "slip": sel["bottom"] == "skirt",
    }
    short = bool(px.get("short")) if sel["top"] else "top" not in bi
    for k, on in bon.items():
        hid |= set(bi.get(k, {}).get("hides", [])) if on else set()
    J = g["skins"][0]["joints"]
    names = [g["nodes"][j]["name"] for j in J]
    nj = len(names)
    par = [-1] * nj
    ix = {j: i for i, j in enumerate(J)}
    for j in J:
        for k in g["nodes"][j].get("children", []):
            if k in ix:
                par[ix[k]] = ix[j]
    rest = np.zeros((nj, 3))
    for i in range(nj):
        rest[i] = np.array(g["nodes"][J[i]]["translation"]) + (rest[par[i]] if par[i] >= 0 else 0)
    face = face_texture(c)
    mv = {
        **(c.get("face") or {}),
        **(c.get("body") or {}),
        **(c.get("expression") or {}),
        "underHat": float(bool(sel["hat"]) and not info["items"]["hat"][sel["hat"]].get("loose")),
        "overOuter": 1.0 if c.get("outer") else 0.6 if sel["top"] in ("hoodie", "oversize") else 0.0,
        "underTop": float(bool((c.get("top") or c.get("outer")) and not short)),
        "underOuter": float(bool(c.get("outer"))),
    }
    P = []

    def color(mat, uv, vc):
        x = lambda k, d="#888888": lin((c.get(k) or {}).get("color") or d)
        y = lambda k: lin((c.get(k) or {}).get("color2") or (c.get(k) or {}).get("color") or "#888888")
        n = len(uv) if uv is not None else 0
        if mat == "skin_head":
            i = np.clip((uv * [1024, 1024]).astype(int), 0, None)
            return face[np.clip(i[:, 1], 0, 1023), i[:, 0] % 1024]
        t = {
            "skin_body": lin(c["skin"]) * 0.88,
            "lash": lin("#140c0a"),
            "teeth": np.array([0.8, 0.76, 0.7]),
            "tongue": np.array([0.4, 0.12, 0.12]),
            "hair": x("hair") * 0.8,
            "hair_tie": lin((c.get("hair") or {}).get("tie") or "#222222"),
            "shoes_sole": lin("#2a211b" if sel["shoes"] in ("shoes", "boots") else "#eeeae0"),
            "shoes_lace": lin("#eeeae0"),
            "glasses_frame": x("glasses", "#15120f"),
            "glasses_temple": x("glasses", "#15120f"),
            "glasses_lens": lin((c.get("glasses") or {}).get("lens") or "#8f979c"),
            "base_a": x("bottom") if bon["slip"] or (sel["bottom"] == "shorts" and not bon["top"]) else lin("#e8e6e1"),
            "hat_c": y("hat"),
            "bag_c": np.array([0.55, 0.50, 0.42]),
            "back_c": np.array([0.55, 0.50, 0.42]),
        }
        if mat in t:
            return t[mat]
        metal = mat.endswith("_metal")
        k, q = mat.removesuffix("_metal").rsplit("_", 1)
        d = "#e6b84a" if metal else gear.get(k, "#888888")
        if q == "a":
            return x(k, d)
        return lin((c.get(k) or {}).get("color2") or (c.get(k) or {}).get("color") or d)

    for nd in g["nodes"]:
        e = nd.get("extras")
        if (
            not e or e["slot"] in ("lashes", "tongue", "teeth") or e["slot"].startswith("print")
        ):  # vertex colours cannot hold a print
            continue
        k, it = e["slot"], e["item"]
        on = sel[k] == it if k in slots else k not in hid
        if k == "base":
            on = bon[it]
        if not on:
            continue
        m = g["meshes"][nd["mesh"]]
        tn = m.get("extras", {}).get("targetNames", [])
        for p in m["primitives"]:
            A = p["attributes"]
            v = s.acc(A["POSITION"]).astype(float)
            for q, t in enumerate(p.get("targets", [])):
                if mv.get(tn[q]):
                    v = v + mv[tn[q]] * s.acc(t["POSITION"])
            mat = g["materials"][p["material"]]["name"]
            f = s.acc(p["indices"]).reshape(-1, 3).astype(int)
            uv = s.acc(A["TEXCOORD_0"]) if "TEXCOORD_0" in A else None
            W = np.zeros((len(v), nj))
            np.add.at(W, (np.arange(len(v))[:, None], s.acc(A["JOINTS_0"]).astype(int)), s.acc(A["WEIGHTS_0"]))
            if mat == "glasses_lens" and not (c.get("glasses") or {}).get("lens"):
                continue
            if mat == "eye":
                r = np.linalg.norm((uv - 0.5), axis=1)
                col = np.where(
                    (r < 0.095)[:, None],
                    0.01,
                    np.where((r < 0.245)[:, None], lin(c.get("eyes", "#5a4632")), np.array([0.75, 0.71, 0.68])),
                )
            else:
                col = np.broadcast_to(color(mat, uv, None), (len(v), 3))
            if k == "hair" and mat == "hair" and a.tris < 15000:
                V, F = shell(v, f, info["height"] / 1.75)
                T = cKDTree(v)
                i = T.query(V)[1]
                v, f, W, col = V, F, W[i], np.broadcast_to(lin(c["hair"].get("color", "#3a2618")) * 0.8, (len(V), 3))
            P.append((k, v, f, W, np.array(col)))
    # drop what a garment already covers: decimated layers would otherwise poke through each other
    from trimesh import Trimesh, sample

    rank = {"base": 1, "bottom": 2, "shoes": 2, "top": 3, "outer": 4, "hat": 5}  # accessories are left whole
    cl = [
        (rank[p[0]], sample.sample_surface(Trimesh(p[1], p[2], process=False), 70000, seed=1)[0])
        for p in P
        if p[0] in rank and p[0] != "base"
    ]
    KD = [(r, cKDTree(q), q) for r, q in cl]
    h_ = info["height"] / 1.75
    for z, (k, v, f, W, col) in enumerate(P):
        r0 = rank.get(k, 0)
        if k in ("eyes", "glasses", "hair", "hat", "outer"):
            continue
        cen = v[f].mean(1)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        hide = np.zeros(len(f), bool)
        for r, T, q in KD:
            if r <= r0 or (k == "head" and r == 5):
                continue
            for off in (0.008, 0.02, 0.034):
                d, i = T.query(cen + fn * off * h_)
                e = q[i] - cen
                up = (e * fn).sum(1)
                hide |= (up > -0.002 * h_) & (np.linalg.norm(e - up[:, None] * fn, axis=1) < 0.008 * h_)
        # keep a margin of visible-adjacent faces
        vis = np.zeros(len(v), bool)
        vis[f[~hide].ravel()] = 1
        for _ in range(1 if len(f) < 900 else 2):
            vis[f[vis[f].any(1)].ravel()] = 1
        g_ = vis[f].any(1) if k not in ("arms", "forearms", "thighs", "shins", "base") else ~hide
        P[z] = (k, v, f[g_], W, col)
    P = [p for p in P if len(p[2])]
    # budget by slot, then decimate and copy colours / weights back from the dense mesh
    wt = {
        "head": 3.2,
        "eyes": 0.45,
        "hands": 1.3,
        "hair": 1.6,
        "glasses": 0.6,
        "hat": 0.8,
        "shoes": 1.1,
        "top": 1.8,
        "outer": 1.6,
        "bottom": 1.7,
        "feet": 0.8,
    }
    full = np.array([len(p[2]) for p in P], float)
    areas = np.array(
        [
            np.linalg.norm(
                np.cross(p[1][p[2][:, 1]] - p[1][p[2][:, 0]], p[1][p[2][:, 2]] - p[1][p[2][:, 0]]), axis=1
            ).sum()
            for p in P
        ]
    )
    w = np.array([wt.get(p[0], 0.8) for p in P]) * areas**0.35
    b = np.minimum(full, w / w.sum() * a.tris)
    for _ in range(20):
        fr = b < full - 0.5
        if fr.any():
            b[fr] *= max((a.tris - b[~fr].sum()) / b[fr].sum(), 0)
            b = np.minimum(b, full)
    import trimesh

    V = []
    F = []
    WW = []
    CC = []
    o = 0
    for (k, v, f, W, col), t in zip(P, b):
        m = trimesh.Trimesh(v, f, process=False)
        m.merge_vertices(merge_tex=True, merge_norm=True)
        v2, f2 = np.asarray(m.vertices), np.asarray(m.faces)
        if len(f2) > max(t, 8):
            v2, f2 = fs.simplify(
                v2.astype("f4"), f2.astype("i4"), target_count=int(max(t, 8)), agg=5 if k != "head" else 3
            )
        T = cKDTree(v)
        d, i = T.query(v2, k=3)
        q = 1 / (d + 1e-5)
        q /= q.sum(1, keepdims=True)
        V.append(v2)
        F.append(f2 + o)
        o += len(v2)
        WW.append(np.einsum("nk,nkj->nj", q, W[i]))
        CC.append(np.einsum("nk,nkj->nj", q, col[i]))
    V, F, WW, CC = np.concatenate(V).astype(float), np.concatenate(F), np.concatenate(WW), np.concatenate(CC)
    FN = ("Thumb", "Index", "Middle", "Ring", "Pinky")
    keep = [n for n in names if a.rig == "full" or not any(q in n for q in FN)]
    if not (sel["bag"] and info["items"]["bag"][sel["bag"]].get("held")):
        keep = [n for n in keep if n != "LeftBag"]
    if a.rig == "simple":
        keep = [n for n in keep if n != "Spine1" and not any(q in n for q in ("ForeArmRoll", "ToeBase", "Shoulder"))]
    up = []
    KI = [names.index(n) for n in keep]
    for i in range(nj):
        while i not in KI:
            i = par[i]
        up.append(KI.index(i))
    NW = np.zeros((len(V), len(KI)))
    [np.add.at(NW, (slice(None), up[i]), WW[:, i]) for i in range(nj)]
    i4 = np.argsort(-NW, 1)[:, :4]
    w4 = np.take_along_axis(NW, i4, 1)
    w4 = np.round(w4 / w4.sum(1, keepdims=True) * 255).astype(int)
    w4[:, 0] += 255 - w4.sum(1)
    i4[w4 == 0] = 0
    G = GLB()
    np_ = []
    for q, i in enumerate(KI):
        p = par[i]
        while p >= 0 and p not in KI:
            p = par[p]
        np_.append(KI.index(p) if p >= 0 else -1)
        G.g["nodes"].append(dict(name=names[i], translation=(rest[i] - (rest[p] if p >= 0 else 0)).tolist()))
        if p >= 0:
            G.g["nodes"][KI.index(p)].setdefault("children", []).append(q)
    ib = np.tile(np.eye(4), (len(KI), 1, 1))
    ib[:, 3, :3] = -rest[KI]
    G.g["skins"].append(
        dict(
            joints=list(range(len(KI))), inverseBindMatrices=G.acc(ib.reshape(-1, 16).astype("f4"), "MAT4"), skeleton=0
        )
    )
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for q in range(3):
        np.add.at(n, F[:, q], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    lift = info["items"]["shoes"][sel["shoes"]]["lift"] if sel["shoes"] else 0
    mi = G.mesh(
        "body", V, F, n, None, i4, w4, np.zeros(len(F), int), {0: G.material("Human", rough=0.7, double=True)}, color=CC
    )
    clips = list(info["clips"]) if a.clips == "all" else a.clips.split(",")
    meta = {}
    for an in g["animations"]:
        if an["name"] not in clips:
            continue
        ch = {}
        for h in an["channels"]:
            sm = an["samplers"][h["sampler"]]
            ch[h["target"]["node"], h["target"]["path"]] = (s.acc(sm["input"])[:, 0], s.acc(sm["output"]))
        I = info["clips"][an["name"]]
        N = max(2, int(round(I["duration"] * a.fps)) + 1)
        t = np.linspace(0, I["duration"], N)
        D = [None] * nj
        Pp = [None] * nj
        for i in range(nj):
            if names[i] == "LeftBag":  # a bag in the hand hangs straight down
                D[i] = R.identity(N)
                Pp[i] = Pp[par[i]] + D[par[i]].apply(rest[i] - rest[par[i]])
                continue
            tt, q = ch[J[i], "rotation"]
            q = R.from_quat(q)
            l = (
                R.from_quat(np.repeat(q.as_quat()[:1], N, 0))
                if len(tt) < 2
                else Slerp(tt, q)(np.clip(t, tt[0], tt[-1]))
            )
            if par[i] < 0:
                tt, x = ch[J[i], "translation"]
                D[i] = l
                Pp[i] = np.stack([np.interp(t, tt, x[:, k]) for k in range(3)], 1)
            else:
                D[i] = D[par[i]] * l
                Pp[i] = Pp[par[i]] + D[par[i]].apply(rest[i] - rest[par[i]])
        ti = G.acc((np.arange(N) / a.fps).astype("f4"), "SCALAR", mm=True)
        t1 = G.acc(np.zeros(1, "f4"), "SCALAR", mm=True)
        S = []
        C = []
        for q, i in enumerate(KI):
            p = np_[q]
            r = (D[i] if p < 0 else D[KI[p]].inv() * D[i]).as_quat()
            sg = np.sign((r[1:] * r[:-1]).sum(1))
            sg[sg == 0] = 1
            r[1:] *= np.cumprod(sg)[:, None]
            T = Pp[i] + [0, lift, 0] if p < 0 else D[KI[p]].inv().apply(Pp[i] - Pp[KI[p]])
            r0 = rest[i] - (rest[KI[p]] if p >= 0 else 0)
            for path, x, ty in (("rotation", r, "VEC4"), ("translation", T, "VEC3")):
                if path == "translation" and p >= 0 and np.abs(x - r0).max() < 2e-4:
                    continue
                cst = np.ptp(x, axis=0).max() < 1e-5
                S.append(
                    dict(
                        input=t1 if cst else ti,
                        output=G.acc((x[:1] if cst else x).astype("f4"), ty),
                        interpolation="LINEAR",
                    )
                )
                C.append(dict(sampler=len(S) - 1, target=dict(node=q, path=path)))
        G.g["animations"].append(dict(name=an["name"], samplers=S, channels=C))
        du = (N - 1) / a.fps
        meta[an["name"]] = dict(
            I,
            duration=round(du, 4),
            frames=N,
            fps=a.fps,
            root_speed_mps=I.get("root_speed_mps", 0) * I["duration"] / du,
        )
    G.g["nodes"].append(dict(name="character", children=[0, mi]))
    G.g["scenes"][0]["nodes"] = [len(G.g["nodes"]) - 1]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    G.save(a.out)
    json.dump(
        dict(character=a.character, triangles=len(F), joints=len(KI), height=info["height"], clips=meta, config=c),
        open(a.out[:-4] + ".json", "w"),
    )
    print(
        os.path.basename(a.out),
        len(F),
        "tris",
        len(KI),
        "joints",
        len(meta),
        "clips",
        round(os.path.getsize(a.out) / 1e6, 2),
        "MB",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character", choices=["man", "woman", "girl", "boy"])
    p.add_argument("--config")
    p.add_argument("--tris", type=int, default=4000)
    p.add_argument("--rig", choices=["full", "humanoid", "simple"], default="humanoid")
    p.add_argument("--clips", default="all")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("-o", "--out", required=True)
    main(p.parse_args())
