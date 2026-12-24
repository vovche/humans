"""Shared UV masks (all characters have the same UVs). 8-bit PNGs; the runtime tints and stacks them on a canvas."""

import numpy as np, mh, acc, garments as G, cv2, sys, os
from scipy import ndimage as nd

N = 1024
SS = 2048


def head_uv():
    "cylindrical unwrap with extra room for the face; same for every character"
    v = mh.body("woman")
    S = acc.skull(v)
    H = mh.heads(v)
    yc = S["p"][:, 1].mean() + 0.004
    a = np.arctan2(v[:, 0], -(v[:, 1] - yc))
    t = np.abs(a) / np.pi
    u = 0.5 + 0.5 * np.sign(a) * (1.55 * t - 0.55 * t * t)
    z0 = H[mh.IX["Neck"]][2] - 0.09
    return np.c_[u, (v[:, 2] - z0) / (S["top"] + 0.004 - z0)], np.hypot(v[:, 0], v[:, 1] - yc)


def raster(attr, n=SS):
    uv, rad = head_uv()
    W = mh.weights()
    q = mh.visible_body_faces()
    hd = W[:, mh.IX["Head"]] + W[:, mh.IX["Neck"]] + W[:, mh.IX["Spine2"]] * 0.6
    q = q[(hd[q] > 0.3).all(1)]
    t = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    out = np.zeros((n, n, attr.shape[1]), "f4")
    m = np.zeros((n, n), bool)
    D = np.zeros((n, n)) - 1
    for a in t:
        p = uv[a].copy()
        if np.ptp(p[:, 0]) > 0.5:
            p[p[:, 0] < 0.5, 0] += 1
        p = p * [n, -n] + [0, n]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        X, Y = np.meshgrid(np.arange(max(x0, 0), min(x1 + 1, n)), np.arange(max(y0, 0), min(y1 + 1, n)))
        d = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(d) < 1e-9 or X.size == 0:
            continue
        px, py = X + 0.5 - p[0, 0], Y + 0.5 - p[0, 1]
        l1 = (px * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * py) / d
        l2 = ((p[1, 0] - p[0, 0]) * py - px * (p[1, 1] - p[0, 1])) / d
        w = np.stack([1 - l1 - l2, l1, l2], -1)
        r = w @ rad[a]
        ok = (l1 >= -0.01) & (l2 >= -0.01) & (l1 + l2 <= 1.01) & (r > D[np.minimum(Y, n - 1), np.minimum(X, n - 1)])
        if ok.any():
            out[Y[ok], X[ok]] = w[ok] @ attr[a]
            D[Y[ok], X[ok]] = r[ok]
            m[Y[ok], X[ok]] = 1
    i = nd.distance_transform_edt(~m, return_distances=False, return_indices=True)
    return out[i[0], i[1]], m


def build(out):
    os.makedirs(out, exist_ok=True)
    v = mh.body("woman")
    S = acc.skull(v)
    e = S["eye"][:, 0].max()
    ez = S["ez"]
    W = mh.weights()
    hd = W[:, mh.IX["Head"]]
    tm = lambda *n: sum(np.linalg.norm(mh.target(x), axis=1) / np.linalg.norm(mh.target(x), axis=1).max() for x in n)
    lip = np.clip(tm("mouth/mouth-upperlip-volume-incr", "mouth/mouth-lowerlip-volume-incr") * 1.0, 0, 1)
    hand = W[
        :, [i for n, i in mh.IX.items() if any(k in n for k in ("Hand", "Thumb", "Index", "Middle", "Ring", "Pinky"))]
    ].sum(1)
    foot = W[:, [i for n, i in mh.IX.items() if "Foot" in n or "Toe" in n]].sum(1)
    nose = np.clip(tm("nose/nose-point-up"), 0, 1)
    ear = (np.abs(v[:, 0]) > np.abs(S["ear"][:, 0]).min() * 0.99) & (hd > 0.8)
    bt = G.tris(mh.FQ[mh.BODY])
    nn = G.normals(v, bt)
    A, m = raster(np.c_[v, lip, hand, foot, nose, ear, hd, nn])
    X, Y, Z = A[..., 0], A[..., 1], A[..., 2]
    x = np.abs(X) / e
    z = (Z - ez) / e
    face = (A[..., 8] > 0.5) & (A[..., 10] < 0.55) & (Y < S["p"][:, 1].mean() + 0.01)
    r = np.random.default_rng(1)
    sm = lambda a, s: nd.gaussian_filter(a.astype("f4"), s)
    fine = sm(r.standard_normal((SS, SS)), 1.2) * 3
    mid = sm(r.standard_normal((SS, SS)), 9) * 22
    big = sm(r.standard_normal((SS, SS)), 40) * 90

    def save(n, a):
        a = cv2.resize(np.clip(a, 0, 1).astype("f4"), (N, N), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{out}/{n}.png", (a * 255).round().astype("u1"), [cv2.IMWRITE_PNG_COMPRESSION, 9])

    noseM = np.clip(A[..., 6] * 1.3, 0, 1)
    cheek = np.exp(-(((x - 1.15) / 0.62) ** 2) - ((z + 1.05) / 0.55) ** 2) * face
    red = np.clip(
        0.55 * noseM + 0.42 * cheek + 0.6 * A[..., 7] + 0.42 * (A[..., 4] * (A[..., 10] > 0.0)) + 0.3 * A[..., 5], 0, 1
    )
    eyeS = np.exp(-((((x - 1) / 0.72) ** 2 + ((z - 0.02) / 0.42) ** 2) ** 2)) * face
    lum = 1 - 0.035 * fine * 0.5 - 0.016 * mid - 0.012 * big - 0.08 * eyeS
    c = np.stack([lum * (1 + 0.03 * red), lum * (1 - 0.17 * red), lum * (1 - 0.15 * red)], -1) / 1.12
    c = cv2.resize(np.clip(c, 0, 1), (N, N), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out + "/detail.png", (c[..., ::-1] * 255).round().astype("u1"), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    body = np.clip(1 - 0.03 * fine * 0.5 - 0.016 * mid, 0, 1) / 1.12
    cv2.imwrite(
        out + "/body.png", (cv2.resize(body.astype("f4"), (512, 512), interpolation=cv2.INTER_AREA) * 255).astype("u1")
    )
    L0 = np.clip((sm(A[..., 3], 2) - 0.30) / 0.22, 0, 1) * face
    L0 = np.maximum(L0, nd.grey_closing(L0, (41, 9)) * (x < 0.66))
    save("lips", L0 * (0.85 + 0.15 * fine))
    save("blush", np.exp(-(((x - 1.3) / 0.5) ** 2) - ((z + 0.95 - 0.35 * (x - 1.3)) / 0.36) ** 2) * face)
    save("eyeshadow", np.exp(-(((x - 1.03) / 0.52) ** 4) - ((z - 0.27) / 0.24) ** 4) * face)
    lid = (
        np.exp(-(((x - 1) / 0.62) ** 8))
        * (
            np.exp(-(((z - 0.10 + 0.24 * (x - 1) ** 2) / 0.055) ** 2))
            + 0.6 * np.exp(-(((z + 0.17 - 0.20 * (x - 1) ** 2) / 0.035) ** 2))
        )
        * face
    )
    save("eyeliner", lid)

    # strokes: hair painted along a direction field, in face coordinates
    def strokes(den, ang, ln, w, mask, cnt, seed):
        g = np.random.default_rng(seed)
        im = np.zeros((SS, SS), np.uint8)
        ys, xs = np.where(mask > 0.02)
        p = mask[ys, xs]
        i = g.choice(len(ys), cnt, p=p / p.sum())
        Xs = np.stack([np.gradient(X, axis=1), np.gradient(X, axis=0)], -1) / e
        Zs = np.stack([np.gradient(Z, axis=1), np.gradient(Z, axis=0)], -1) / e
        for y, x_ in zip(ys[i], xs[i]):
            a = ang(x[y, x_], z[y, x_]) + g.normal(0, 0.20)
            sx = np.sign(X[y, x_]) or 1
            L = ln * 195 * g.uniform(0.6, 1.15)
            cv2.line(
                im,
                (int(x_ * 8), int(y * 8)),
                (int((x_ + np.cos(a) * sx * L) * 8), int((y - np.sin(a) * L) * 8)),
                int(g.uniform(110, 255)),
                w,
                cv2.LINE_AA,
                3,
            )
        return im / 255.0

    def brow(th, arch, ang0, l0=0.40, l1=1.72, zb=0.60):
        t = np.clip((x - l0) / (l1 - l0), 0, 1)
        c0 = (
            zb
            + arch * np.sin(np.clip(t / 0.68, 0, 1) * np.pi / 2) * 1.0
            - arch * 1.25 * np.clip((t - 0.62) / 0.38, 0, 1) ** 1.6
            + ang0 * (t - 0.3)
        )
        h = th * np.interp(t, [0, 0.12, 0.55, 1], [0.72, 1, 0.85, 0.18])
        return np.clip(1.25 - np.abs(z - c0) / h, 0, 1) * np.clip((x - l0 + 0.05) / 0.16, 0, 1) * (x < l1) * face

    ba = lambda X_, Z_: np.interp(X_, [0.4, 0.65, 1.2, 1.75], [1.35, 0.75, 0.25, -0.45])
    for n, a in dict(
        natural=(0.115, 0.16, 0.05),
        straight=(0.105, 0.05, 0.03),
        arched=(0.090, 0.27, 0.10),
        thick=(0.165, 0.13, 0.05),
        thin=(0.055, 0.22, 0.08),
    ).items():
        M = brow(*a)
        save("brow_" + n, np.clip(sm(M, 3) * 0.35 + strokes(1, ba, 0.20, 2, M, 1500, 3) * 1.0, 0, 1))
    mz = (v[lip > 0.6][:, 2].mean() - ez) / e
    jaw = np.clip((x - 1.55 + 0.55 * np.clip(-(z - mz) / 1.0, -0.8, 1) * 0) / 0.25, 0, 1)
    chin = np.clip((mz - 0.22 - z) / 0.14, 0, 1) * np.clip((x * 0 + 1), 0, 1)
    mous = np.exp(-(((z - (mz + 0.36 - 0.10 * x**1.5)) / 0.17) ** 4)) * (x < 0.98) * (x > 0.03)
    side = np.clip((z * -1 - (0.35 + 1.35 * np.clip((1.95 - x) / 0.9, 0, 1))) / 0.35, 0, 1) * np.clip(
        (x - 0.95) / 0.25, 0, 1
    ) + np.clip((x - 1.86) / 0.14, 0, 1) * np.clip((0.45 - z) / 0.4, 0, 1)
    side = np.clip(side, 0, 1)
    under = np.clip((z - (mz - 1.75 - 0.35 * 0)) / 0.5, 0, 1)
    full = (
        np.clip(np.maximum(chin * np.clip((1.9 - 0 * x) / 0.2, 0, 1), side) + mous * 1.0, 0, 1)
        * under
        * (A[..., 3] < 0.25)
    )
    bf = (A[..., 8] > 0.35) & (Y < S["p"][:, 1].mean() + 0.018) & (A[..., 7] < 0.3)
    dn = lambda X_, Z_: -1.35 - 0.15 * (X_ - 0.5)
    full = full * bf
    gt = np.clip(np.exp(-((x / 0.62) ** 6)) * chin * under + mous, 0, 1) * bf * (A[..., 3] < 0.25) * (z > mz - 1.75)
    save("stubble", np.clip(sm(full, 8) * 0.45 + (fine * 0.5 + 0.5 > 0.92) * full * 0.6, 0, 1))
    save("beard", np.clip(sm(full, 5) * 0.72 + strokes(1, dn, 0.24, 2, full, 24000, 4), 0, 1))
    save("goatee", np.clip(sm(gt, 5) * 0.6 + strokes(1, dn, 0.24, 2, gt, 8000, 5), 0, 1))
    ms = mous * bf * (A[..., 3] < 0.25)
    save(
        "moustache",
        np.clip(
            sm(ms, 4) * 0.6 + strokes(1, lambda X_, Z_: -1.0 + 0.55 * np.clip(X_, 0, 1), 0.26, 2, ms, 6000, 6), 0, 1
        ),
    )
    g = np.random.default_rng(9)
    fr = np.zeros((SS, SS), "f4")
    pm = np.exp(-(((x - 0.75) / 0.75) ** 2) - ((z + 0.85) / 0.42) ** 2) * face
    ys, xs = np.where(pm > 0.08)
    p = pm[ys, xs]
    i = g.choice(len(ys), 420, p=p / p.sum())
    for y, x_ in zip(ys[i], xs[i]):
        cv2.circle(
            fr, (int(x_ * 8), int(y * 8)), int(g.uniform(9, 24)), float(g.uniform(0.3, 0.95)), -1, cv2.LINE_AA, 3
        )
    save("freckles", sm(fr, 1.0))
    save(
        "wrinkles",
        np.clip(
            0.55 * np.exp(-(((z + 0.42 + 0.10 * (x - 1) ** 2) / 0.05) ** 2)) * (np.abs(x - 1) < 0.55)
            + 0.6
            * np.exp(-(((x - (0.62 + 0.42 * np.clip((-0.9 - z) / 1.1, 0, 1))) / 0.05) ** 2))
            * (z < -0.85)
            * (z > mz - 0.05)
            + 0.45
            * sum(np.exp(-(((z - q - 0.05 * np.sin(x * 3)) / 0.035) ** 2)) for q in (1.35, 1.68, 2.0))
            * (x < 1.25),
            0,
            1,
        )
        * face,
    )
    from hair import HL_T, HL_Z

    sc = np.array(
        [0, (S["p"][S["p"][:, 2] > ez + 0.03][:, 1].min() + S["p"][S["p"][:, 2] > ez + 0.03][:, 1].max()) / 2]
    )
    an = np.abs(np.arctan2(X - sc[0], -(Y - sc[1])))
    hz = (Z - ez) / S["k"] - np.interp(an, HL_T, HL_Z)
    save(
        "scalp",
        np.clip(hz / 0.007 + 0.3, 0, 1) * (A[..., 8] > 0.6) * (A[..., 7] < 0.4) * (0.86 + 0.14 * np.clip(fine, -1, 1)),
    )
    for nme, f in (
        (
            "knit",
            lambda X_, Y_: (
                np.abs(np.sin(X_ * 16 * np.pi)) * 0.6
                + 0.4 * np.sin(Y_ * 2 * np.pi * 16 + np.abs(np.sin(X_ * 16 * np.pi)) * 2.2)
            ),
        ),
        ("denim", lambda X_, Y_: np.sin((X_ * 24 + Y_ * 24) * 2 * np.pi) * 0.6 + 0.3 * np.sin(X_ * 2 * np.pi * 48)),
    ):
        n = 256
        Y_, X_ = np.mgrid[:n, :n] / n
        hh = f(X_, Y_) + nd.gaussian_filter(np.random.default_rng(4).standard_normal((n, n)), 1.0, mode="wrap") * 0.8
        gx = np.roll(hh, -1, 1) - np.roll(hh, 1, 1)
        gy = np.roll(hh, -1, 0) - np.roll(hh, 1, 0)
        nv = np.stack([-gx * 0.9, gy * 0.9, np.ones_like(gx)], -1)
        nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
        cv2.imwrite(f"{out}/fabric_{nme}.png", ((nv[..., ::-1] * 0.5 + 0.5) * 255).astype("u1"))
    # eye: white iris to tint + sclera
    n = 256
    yy, xx = np.mgrid[:n, :n]
    q = np.hypot(xx - 127.5, yy - 127.5) / 127.5
    th = np.arctan2(yy - 127.5, xx - 127.5)
    fib = np.interp(th, np.linspace(-np.pi, np.pi, 160), np.random.default_rng(3).uniform(0.6, 1, 160))
    iris = (0.55 + 0.45 * fib) * np.interp(q, [0, 0.40, 0.50, 0.86, 1], [0.9, 1.15, 1.05, 0.8, 0.25])
    iris[q < 0.38] *= np.clip((q[q < 0.38] - 0.34) / 0.04, 0, 1) * 0.9 + 0.0
    cv2.imwrite(
        out + "/iris.png",
        np.dstack([np.clip(iris, 0, 1) * 255] * 3 + [np.clip((1 - q) / 0.05, 0, 1) * 255]).astype("u1"),
    )
    import hair

    l, a = hair.texture()
    cv2.imwrite(out + "/hair.png", np.dstack([l, l, l, a]), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    # lashes: u along the lid, v from the lid outwards
    n = 256
    la = np.zeros((64, n), np.uint8)
    g = np.random.default_rng(2)
    for i in range(95):
        x0 = g.uniform(4, n - 4)
        cv2.line(
            la,
            (int(x0 * 8), 63 * 8),
            (int((x0 + (x0 / n - 0.5) * 26 + g.normal(0, 3)) * 8), int(g.uniform(4, 26) * 8)),
            int(g.uniform(150, 255)),
            2,
            cv2.LINE_AA,
            3,
        )
    la[56:] = np.maximum(la[56:], 170)
    cv2.imwrite(out + "/lash.png", np.dstack([np.zeros_like(la)] * 3 + [la]))


if __name__ == "__main__":
    build(sys.argv[1])
