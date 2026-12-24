import json, struct, numpy as np


class GLB:
    def __init__(s):
        s.b = bytearray()
        s.g = dict(
            asset=dict(version="2.0", generator="human-kit"),
            extensionsUsed=["KHR_mesh_quantization"],
            extensionsRequired=["KHR_mesh_quantization"],
            scene=0,
            scenes=[dict(nodes=[])],
            nodes=[],
            meshes=[],
            accessors=[],
            bufferViews=[],
            materials=[],
            skins=[],
            animations=[],
        )

    def view(s, a, target=None, stride=None):
        while len(s.b) % 4:
            s.b.append(0)
        d = dict(buffer=0, byteOffset=len(s.b), byteLength=a.nbytes)
        s.b += a.tobytes()
        if target:
            d["target"] = target
        if stride:
            d["byteStride"] = stride
        s.g["bufferViews"].append(d)
        return len(s.g["bufferViews"]) - 1

    CT = {"float32": 5126, "uint16": 5123, "uint32": 5125, "uint8": 5121, "int8": 5120, "int16": 5122}

    def acc(s, a, ty, target=None, norm=False, mm=False, stride=None):
        a = np.ascontiguousarray(a)
        d = dict(bufferView=s.view(a, target, stride), componentType=s.CT[a.dtype.name], count=len(a), type=ty)
        if norm:
            d["normalized"] = True
        if mm:
            q = a.reshape(len(a), -1)
            d["min"] = q.min(0).tolist()
            d["max"] = q.max(0).tolist()
        s.g["accessors"].append(d)
        return len(s.g["accessors"]) - 1

    def sparse(s, delta, tol):
        i = np.where(np.abs(delta).max(1) > tol)[0]
        if len(i) == 0:
            i = np.array([0])
        idx = i.astype("u2" if len(delta) < 65535 else "u4")
        val = delta[i].astype("f4")
        full = np.zeros(delta.shape, "f4")
        full[i] = val
        d = dict(
            componentType=5126,
            count=len(delta),
            type="VEC3",
            min=full.min(0).tolist(),
            max=full.max(0).tolist(),
            sparse=dict(
                count=len(i),
                indices=dict(bufferView=s.view(idx), componentType=s.CT[idx.dtype.name]),
                values=dict(bufferView=s.view(val)),
            ),
        )
        s.g["accessors"].append(d)
        return len(s.g["accessors"]) - 1

    def material(s, name, color=(1, 1, 1, 1), rough=0.7, metal=0, alpha=None, double=False):
        for i, m in enumerate(s.g["materials"]):
            if m["name"] == name:
                return i
        m = dict(
            name=name,
            pbrMetallicRoughness=dict(
                baseColorFactor=list(map(float, color)), roughnessFactor=rough, metallicFactor=metal
            ),
        )
        if alpha:
            m["alphaMode"] = alpha
        if alpha == "MASK":
            m["alphaCutoff"] = 0.4
        if double:
            m["doubleSided"] = True
        s.g["materials"].append(m)
        return len(s.g["materials"]) - 1

    def mesh(s, name, v, f, n, uv, j, w, slots, mats, morphs={}, color=None, skin=0, extras=None, mtol=2e-4):
        "v,n in glTF space; morphs {name:delta}"
        P = []
        for sl in np.unique(slots):
            ff = f[slots == sl]
            u, ii = np.unique(ff, return_inverse=True)
            n8 = np.zeros((len(u), 4), "i1")
            n8[:, :3] = np.round(np.clip(n[u], -1, 1) * 127)
            A = dict(
                POSITION=s.acc(v[u].astype("f4"), "VEC3", 34962, mm=True),
                NORMAL=s.acc(n8, "VEC3", 34962, norm=True, stride=4),
                JOINTS_0=s.acc(j[u].astype("u1"), "VEC4", 34962),
                WEIGHTS_0=s.acc(w[u].astype("u1"), "VEC4", 34962, norm=True),
            )
            if uv is not None:
                A["TEXCOORD_0"] = s.acc(uv[u].astype("f4"), "VEC2", 34962)
            if color is not None:
                c = np.full((len(u), 4), 255, "u1")
                c[:, :3] = (
                    np.clip(color[u] * 255, 0, 255)[:, None] if color.ndim == 1 else np.clip(color[u] * 255, 0, 255)
                )
                A["COLOR_0"] = s.acc(c, "VEC4", 34962, norm=True)
            p = dict(
                attributes=A,
                indices=s.acc(ii.reshape(-1).astype("u2" if len(u) < 65535 else "u4"), "SCALAR", 34963),
                material=mats[int(sl)],
            )
            if morphs:
                p["targets"] = [dict(POSITION=s.sparse(d[u], mtol)) for d in morphs.values()]
            P.append(p)
        m = dict(name=name, primitives=P)
        if morphs:
            m["weights"] = [0.0] * len(morphs)
            m["extras"] = dict(targetNames=list(morphs))
        s.g["meshes"].append(m)
        nd = dict(name=name, mesh=len(s.g["meshes"]) - 1, skin=skin)
        if extras:
            nd["extras"] = extras
        s.g["nodes"].append(nd)
        return len(s.g["nodes"]) - 1

    def save(s, fn):
        while len(s.b) % 4:
            s.b.append(0)
        s.g["buffers"] = [dict(byteLength=len(s.b))]
        g = {k: v for k, v in s.g.items() if v != []}
        j = json.dumps(g, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        open(fn, "wb").write(
            struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(s.b))
            + struct.pack("<II", len(j), 0x4E4F534A)
            + j
            + struct.pack("<II", len(s.b), 0x004E4942)
            + bytes(s.b)
        )
