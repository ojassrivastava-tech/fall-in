"""The eye as a landscape: every blade, lash and star is placed here.  Units: iris radius = 1, z is up."""

import numpy as np
from scipy.spatial import cKDTree

PUPIL, HALF = 0.42, 2.45
rng = np.random.default_rng(7)
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, t: np.asarray(a) * (1 - t) + np.asarray(b) * t


def lids(x):
    q = np.clip(np.abs(x) / HALF, 0, 1)
    tilt = 0.13 * x / HALF
    return 1.20 * (1 - q**2.1) ** 0.95 + tilt, -1.06 * (1 - q**2.5) ** 1.05 + tilt


X = np.linspace(-HALF, HALF, 1500)
UP, LOW = lids(X)
EDGE = np.r_[np.c_[X, UP], np.c_[X[::-1], LOW[::-1]]]
TREE = cKDTree(EDGE)


def outside(x, y):
    """Distance to the lid line: positive on the skin, negative on the eyeball."""
    d, i = TREE.query(np.c_[x, y], workers=-1)
    u, l = lids(x)
    return np.where((np.abs(x) < HALF) & (y < u) & (y > l), -d, d), EDGE[i]


def brow(x, y):
    c = 2.55 + 0.16 * x - 0.105 * (x - 0.4) ** 2
    w = 0.36 * sm(-3.6, -2.2, x) * (1 - 0.72 * sm(0.8, 4.2, x)) * (1 - sm(3.9, 4.5, x)) + 1e-3
    return np.exp(-(((y - c) / w) ** 2)) * (w > 0.03), c


def noise(x, y, f, s):
    g = np.random.default_rng(s)
    v = 0
    for k in range(5):
        a = g.uniform(0, 6.28)
        v = v + np.sin(f * (1 + 0.6 * k) * (x * np.cos(a) + y * np.sin(a)) + g.uniform(0, 6.28)) / (
            1 + 0.5 * k
        )
    return v / 2.6


def ground(x, y, d=None):
    if d is None:
        d = outside(x, y)[0]
    r = np.hypot(x, y)
    ball = 0.16 * np.clip(1 - (r / 2.7) ** 2, 0, 1) - 0.20 * np.exp(-((r / 0.52) ** 4))
    lid = np.where(y > 0, 0.27, 0.19) * np.exp(-(((d - 0.20) / 0.17) ** 2)) + 0.05 * (d > 0)
    crease = np.where(
        y > 0, -0.20 * np.exp(-(((d - 0.80) / 0.20) ** 2)), -0.10 * np.exp(-(((d - 0.75) / 0.22) ** 2))
    )
    puff = 0.24 * np.exp(-(((d - 1.35) / 0.42) ** 2)) * np.where(y > 0, 1, 0.75)
    nose = 1.5 * sm(3.0, 5.6, -x + 0.12 * y) * np.exp(-(((y + 1.2) / 5.5) ** 2))
    far = 0.50 * noise(x, y, 0.32, 3) * sm(3, 9, r) + 2.4 * noise(x, y, 0.12, 9) * sm(9, 24, r)
    skin = lid + crease + puff + 0.55 * brow(x, y)[0] + nose + 0.05 * noise(x, y, 2.2, 5) + far
    return np.where(d < 0, ball, ball * np.exp(-np.clip(d, 0, 9) * 4) + skin * sm(0, 0.12, d))


def light(x, y, d):
    e = 0.03
    gx = (ground(x + e, y) - ground(x - e, y)) / (2 * e)
    gy = (ground(x, y + e) - ground(x, y - e)) / (2 * e)
    n = np.stack([-gx, -gy, np.ones_like(gx)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    L = np.array([-0.45, 0.62, 0.64])
    return np.clip(n @ L / 0.72, 0, 1.7)


def blades(x, y, z, az, lean, curve, twist, length, width, root, tip, emit):
    n = len(x)
    f = lambda a: np.broadcast_to(np.asarray(a, float), (n,))
    c = lambda a: np.broadcast_to(np.asarray(a, float), (n, 3))
    return np.float32(
        np.column_stack(
            [
                x,
                y,
                z,
                f(az),
                f(lean),
                f(curve),
                f(twist),
                f(length),
                f(width),
                c(root),
                c(tip),
                f(emit),
                rng.random(n),
            ]
        )
    )


def skin():
    parts = []
    for lo, hi, count, size in ((0, 3.6, 110000, 1.0), (3.0, 9.5, 60000, 1.6), (6.2, 34, 45000, 3.2)):
        r = np.sqrt(rng.uniform(lo**2, hi**2, int(count * 1.6)))
        a = rng.uniform(0, 2 * np.pi, len(r))
        x, y = r * np.cos(a) * (1.25 if hi < 4 else 1), r * np.sin(a)
        d, near = outside(x, y)
        k = d > 0.035
        x, y, d, near = (v[k][:count] for v in (x, y, d, near))
        r = np.hypot(x, y)
        b, _ = brow(x, y)
        s = light(x, y, d)
        out = np.arctan2(y - near[:, 1], x - near[:, 0])
        w = np.exp(-d / 1.1)
        sx, sy = np.tanh(x / 1.6) * 0.9, np.sign(y) * (0.30 + 0.8 * np.exp(-((x / 1.7) ** 2)))
        flow = (
            np.arctan2(np.sin(out) * w + sy * (1 - w), np.cos(out) * w + sx * (1 - w))
            + 0.55 * noise(x, y, 1.1, 21)
            + rng.normal(0, 0.28, len(x))
        )
        flow = np.where(b > 0.3, 0.12 + 0.30 * noise(x, y, 2, 8) + 0.35 * np.exp(-((x + 2) ** 2)), flow)
        rose, plum, ink, hot = (
            (0.92, 0.022, 0.050),
            (0.60, 0.008, 0.045),
            (0.36, 0.004, 0.060),
            (1.0, 0.07, 0.08),
        )
        t1 = sm(0.25, 1.5, d)[:, None]
        t2 = sm(1.6, 5.5, d)[:, None]
        c = mix(
            mix(np.array(hot)[None], np.array(rose)[None], sm(0.08, 0.5, d)[:, None]),
            np.array(plum)[None],
            t1,
        )
        c = mix(c, np.array(ink)[None], t2)
        v = 0.5 + 0.5 * noise(x, y, 1.6, 33)
        c = mix(c, np.array((1.0, 0.05, 0.12))[None], (0.38 * sm(0.55, 0.95, v) * sm(0.6, 2, d))[:, None])
        c = c * (1 - 0.8 * b[:, None]) + np.array((0.42, 0.008, 0.03)) * b[:, None] * 0.75
        under = 0.30 + 0.75 * b
        shade = (
            under
            * (0.46 * np.minimum(s, 1.5) ** 2.2 + 0.05)
            * (0.55 + 0.45 * sm(0.02, 0.16, d))
            * (1 - 0.55 * np.exp(-(((d - 0.80) / 0.17) ** 2)) * (y > 0))
            * rng.uniform(0.65, 1.25, len(x))
        )
        c = c * shade[:, None]
        L = 0.17 * size * (0.62 + 1.3 * b) * (0.55 + 0.45 * sm(0.05, 0.4, d)) * rng.uniform(0.7, 1.35, len(x))
        lean = rng.normal(0.62, 0.16, len(x)) + 0.35 * b
        glint = (rng.random(len(x)) < 0.013)[:, None]
        tip = c * 1.55 + 0.02
        tip = np.where(glint, np.array((1.5, 0.22, 0.16)) * np.clip(s, 0.2, 1.3)[:, None], tip)
        parts.append(
            blades(
                x,
                y,
                ground(x, y, d) - 0.01,
                flow,
                lean,
                rng.uniform(0.5, 1.2, len(x)),
                rng.normal(0, 0.35, len(x)),
                L,
                0.0125 * size**0.95 * (1 + 0.2 * b),
                c * 0.20,
                tip,
                0.0,
            )
        )
    return np.concatenate(parts)


def white():
    n = 45000
    x = rng.uniform(-HALF, HALF, n * 2)
    y = rng.uniform(-1.1, 1.3, n * 2)
    d, _ = outside(x, y)
    r = np.hypot(x, y)
    k = (d < -0.03) & (r > 0.93)
    x, y, d, r = (v[k][:n] for v in (x, y, d, r))
    s = (
        sm(0.02, 0.42, -d)
        * (0.42 + 0.58 * np.clip(1 - (np.abs(x) / HALF) ** 2.6, 0, 1))
        * (0.45 + 0.55 * sm(0.98, 1.30, r))
        * (1 - 0.42 * sm(0.1, 1.15, y))
    )
    c = (
        mix(
            np.array((0.74, 0.78, 1.0))[None],
            np.array((0.95, 0.50, 0.62))[None],
            sm(1.7, 2.4, np.abs(x))[:, None],
        )
        * s[:, None]
        * rng.uniform(0.45, 1.1, len(x))[:, None]
    )
    return blades(
        x,
        y,
        ground(x, y, d),
        rng.uniform(0, 6.28, len(x)),
        rng.uniform(0.2, 1.2, len(x)),
        rng.uniform(0.3, 1.5, len(x)),
        0,
        rng.uniform(0.045, 0.10, len(x)),
        0.0095,
        c * 0.05,
        c * 0.30,
        0.0,
    )


def ringpos(n, lo, hi, p=1.0):
    a = rng.uniform(0, 2 * np.pi, n)
    r = lo + (hi - lo) * rng.random(n) ** p
    return a, r, r * np.cos(a), r * np.sin(a)


def petal(
    a0, r0, L, t0, t1, half, nu, nv, wrap=None, jag=0.0, twist=0.0, ruffle=0.0, z0=0.0, back=0.28, seed=0
):
    """One curved petal: u runs from root to lip, v across.  Returns points, normals, (u,v) and triangles."""
    u = np.linspace(0, 1, nu)
    v = np.linspace(-1, 1, nv)
    g = np.random.default_rng(seed)
    U, V = np.meshgrid(u, v, indexing="ij")
    teeth = jag * np.abs(((V * 2.5 + g.random()) % 1) * 2 - 1) + jag * 0.6 * g.random(nv)[None]
    E = U * (1 - back * np.abs(V) ** 2.6 - teeth)
    S = np.linspace(0, 1, 60)
    th = t0 + (t1 - t0) * S**1.6
    pr = np.r_[0, np.cumsum(np.sin((th[1:] + th[:-1]) / 2))] / 59
    pz = np.r_[0, np.cumsum(np.cos((th[1:] + th[:-1]) / 2))] / 59
    rr = r0 + L * np.interp(E, S, pr)
    zz = z0 + L * np.interp(E, S, pz) + ruffle * L * np.sin(V * 5 + a0 * 3) * U**3
    w = 0.30 + 0.70 * np.sin(np.minimum(U * 1.25, 1) * np.pi / 2)
    ang = V * (wrap * w if wrap else half * w / np.maximum(rr, 0.05))
    cup = 0.10 * L * V**2 * (1 - U * 0.5)
    A = a0 + ang + twist * U
    X = np.stack([rr * np.cos(A), rr * np.sin(A), zz + (0 if wrap else cup)], -1)
    du = np.gradient(X, axis=0)
    dv = np.gradient(X, axis=1)
    n = np.cross(dv, du)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    i = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)).ravel()
    return (
        X.reshape(-1, 3),
        n.reshape(-1, 3),
        np.c_[U.ravel(), V.ravel()],
        np.c_[i, i + 1, i + nv, i + 1, i + nv + 1, i + nv].ravel(),
    )


def join(parts):
    """Petals -> one mesh: p3 n3 uv2 colour3 depth1."""
    V, I, o = [], [], 0
    for (p, n, uv, i), c, d in parts:
        V.append(np.c_[p, n, uv, np.broadcast_to(c, (len(p), 3)), np.broadcast_to(d, (len(p),))])
        I.append(i + o)
        o += len(p)
    return np.float32(np.concatenate(V)), np.uint32(np.concatenate(I))


def rose(n, nu, nv, seed):
    g = np.random.default_rng(seed)
    P = []
    for k in range(n):
        f = (k / (n - 1)) ** 0.85
        a = k * 2.399 + g.normal(0, 0.12)
        P.append(
            (
                petal(
                    a,
                    0.05 + 0.17 * f,
                    0.50 + 0.32 * f,
                    0.02 + 0.22 * f,
                    0.12 + 1.62 * f**1.25,
                    0,
                    nu,
                    nv,
                    wrap=1.75 - 0.95 * f,
                    ruffle=0.05 * f,
                    z0=-0.10 * f,
                    back=0.16,
                    seed=seed * 99 + k,
                ),
                (1, 1, 1),
                f,
            )
        )
    v, i = join(P)
    v[:, :3] /= np.hypot(v[:, 0], v[:, 1]).max()
    return v, i


def daisy(seed):
    g = np.random.default_rng(seed)
    P = []
    for k in range(17):
        o = k < 9
        a = (k if o else k + 0.5) * 2 * np.pi / (9 if o else 8) + g.normal(0, 0.09)
        P.append(
            (
                petal(
                    a,
                    0.08,
                    0.92 if o else 0.66,
                    0.75 if o else 0.30,
                    1.75 if o else 1.35,
                    0.17,
                    4,
                    3,
                    back=0.35,
                    seed=seed * 50 + k,
                ),
                (1, 1, 1),
                0.9 if o else 0.55,
            )
        )
    for k in range(7):
        P.append((petal(k * 0.9, 0.0, 0.24, 0.2, 0.9, 0.07, 3, 3, seed=k), (1.25, 0.85, 0.35), 1.0))
    return join(P)


def great():
    """The iris: four rings of big torn petals, light inside, deep outside."""
    g = np.random.default_rng(11)
    P = []
    for n, r0, L, t0, t1, w, c0, c1, z in (
        (30, 0.80, 0.40, 0.75, 1.62, 0.125, (0.030, 0.045, 0.62), (0.05, 0.10, 0.95), 0.00),
        (32, 0.68, 0.38, 0.55, 1.45, 0.110, (0.035, 0.07, 0.85), (0.05, 0.16, 1.0), 0.02),
        (34, 0.55, 0.36, 0.38, 1.25, 0.085, (0.04, 0.17, 1.0), (0.06, 0.30, 1.0), 0.02),
        (38, 0.435, 0.30, 0.22, 0.95, 0.062, (0.08, 0.42, 1.0), (0.16, 0.62, 1.0), -0.03),
    ):
        for k in range(n):
            a = (k + g.uniform(-0.25, 0.25)) * 2 * np.pi / n
            m = g.random()
            P.append(
                (
                    petal(
                        a,
                        r0,
                        L * g.uniform(0.86, 1.14),
                        t0,
                        t1,
                        w * g.uniform(0.85, 1.2),
                        9,
                        9,
                        jag=0.09,
                        twist=0.20,
                        ruffle=0.05,
                        z0=float(ground(np.array([r0]), np.array([0.0]))[0]) + z,
                        back=0.10,
                        seed=int(g.integers(1e6)),
                    ),
                    mix(c0, c1, m) * g.uniform(0.75, 1.2),
                    0.35 + 0.65 * g.random(),
                )
            )
    return join(P)


def scatter(lo, hi, gap, keep, tries):
    """Random places that keep their distance from each other."""
    r = np.sqrt(rng.uniform(lo**2, hi**2, tries))
    a = rng.uniform(0, 2 * np.pi, tries)
    p = np.c_[r * np.cos(a), r * np.sin(a)]
    p = p[keep(p[:, 0], p[:, 1])]
    G = gap(p)
    T = cKDTree(p)
    dead = np.zeros(len(p), bool)
    out = []
    for i in range(len(p)):
        if dead[i]:
            continue
        out.append(i)
        dead[T.query_ball_point(p[i], G[i])] = True
    return p[out]


def normal(x, y):
    e = 0.04
    gx = (ground(x + e, y) - ground(x - e, y)) / (2 * e)
    gy = (ground(x, y + e) - ground(x, y - e)) / (2 * e)
    n = np.stack([-gx, -gy, np.ones_like(gx)], 1) + rng.normal(0, 0.20, (len(x), 3))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def garden():
    near = lambda p: 0.066 + 0.050 * sm(0.15, 1.1, outside(p[:, 0], p[:, 1])[0])
    K = lambda x, y: (outside(x, y)[0] > 0.15) & (brow(x, y)[0] < 0.42)
    A = scatter(0, 5.2, near, K, 150000)
    B = scatter(5.1, 10.5, lambda p: np.full(len(p), 0.19), K, 50000)
    C = scatter(10.3, 34, lambda p: np.full(len(p), 0.78), K, 30000)
    out = []
    for p, size in ((A, None), (B, 0.145), (C, 0.60)):
        x, y = p.T
        d, _ = outside(x, y)
        R = near(p) * 0.80 if size is None else np.full(len(x), size)
        R = R * rng.uniform(0.80, 1.28, len(x))
        s = light(x, y, d)
        t = rng.random((len(x), 1))
        c = mix(np.array((0.95, 0.018, 0.045))[None], np.array((0.62, 0.006, 0.040))[None], t)
        c = np.where(rng.random((len(x), 1)) < 0.03, np.array((1.0, 0.07, 0.13)), c)
        c = c * (0.19 + 0.29 * np.clip(s, 0, 1.25) ** 1.8)[:, None] * (1 - 0.45 * sm(3, 12, d))[:, None]
        out.append(
            np.float32(
                np.c_[
                    x,
                    y,
                    ground(x, y, d) + R * 0.25,
                    normal(x, y),
                    R,
                    rng.uniform(0, 6.28, len(x)),
                    c,
                    np.zeros(len(x)),
                    rng.random(len(x)),
                ]
            )
        )
    K = lambda x, y: (outside(x, y)[0] < -0.075) & (np.hypot(x, y) > 1.0)
    p = scatter(0.95, 2.5, lambda p: np.full(len(p), 0.078), K, 40000)
    x, y = p.T
    d, _ = outside(x, y)
    s = (
        (0.45 + 0.55 * sm(0.05, 0.40, -d))
        * (1 - 0.35 * sm(0.2, 1.15, y))
        * (0.55 + 0.45 * sm(1.0, 1.25, np.hypot(x, y)))
    )
    c = (
        mix(
            np.array((0.60, 0.66, 0.95))[None],
            np.array((0.95, 0.36, 0.48))[None],
            sm(1.75, 2.35, np.abs(x))[:, None],
        )
        * s[:, None]
        * rng.uniform(0.65, 1.15, len(x))[:, None]
    )
    W = np.float32(
        np.c_[
            x,
            y,
            ground(x, y, d) + 0.02,
            normal(x, y),
            rng.uniform(0.058, 0.088, len(x)),
            rng.uniform(0, 6.28, len(x)),
            c,
            np.ones(len(x)),
            rng.random(len(x)),
        ]
    )
    return out, W


def iris():
    n = 84
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.normal(0, 0.012, n)
    r = np.where(np.arange(n) % 2, 0.47, 0.66) + rng.uniform(-0.03, 0.05, n)
    L = np.where(np.arange(n) % 2, rng.uniform(0.42, 0.66, n), rng.uniform(0.62, 0.98, n))
    i = np.arange(n) % 2 == 1
    return blades(
        r * np.cos(a),
        r * np.sin(a),
        ground(r * np.cos(a), r * np.sin(a)) + 0.02,
        a,
        rng.uniform(0.06, 0.22, n),
        rng.uniform(0.50, 0.95, n),
        rng.uniform(0.10, 0.35, n),
        L,
        0.0062,
        np.where(i[:, None], (0.10, 0.50, 0.95), (0.06, 0.12, 0.95)),
        np.where(i[:, None], (0.55, 1.05, 1.4), (0.20, 0.40, 1.4)),
        1.0,
    )


def lashes():
    P = []
    for sign, n, Lm in ((1, 190, 1.15), (-1, 130, 0.62)):
        x = np.linspace(-HALF * 0.965, HALF * 0.975, n) + rng.normal(0, 0.006, n)
        u, l = lids(x)
        y = u if sign > 0 else l
        e = 1e-3
        g = (np.array(lids(x + e)[0 if sign > 0 else 1]) - np.array(lids(x - e)[0 if sign > 0 else 1])) / (
            2 * e
        )
        a = np.arctan2(1, -g) if sign > 0 else np.arctan2(-1, g)
        a = np.where(sign > 0, a, a)
        fan = a - (0.34 * x / HALF) * sign
        q = np.abs(x) / HALF
        L = Lm * (1 - 0.42 * q**3) * rng.uniform(0.78, 1.15, n) * (0.82 + 0.25 * sm(-2, 2, x))
        c = mix(np.array((1.0, 0.030, 0.070))[None], np.array((1.0, 0.10, 0.08))[None], rng.random((n, 1)))
        P.append(
            blades(
                x,
                y + sign * 0.13,
                ground(x, y + sign * 0.13) - 0.01,
                fan + rng.normal(0, 0.07, n),
                rng.uniform(0.55, 0.80, n),
                rng.uniform(0.25, 0.75, n) if sign < 0 else rng.uniform(0.45, 0.85, n),
                rng.normal(0, 0.12, n),
                L,
                0.0085,
                c * 0.45,
                c * 1.25 + 0.01,
                0.55,
            )
        )
    i = np.arange(0, len(EDGE), 1)
    p = EDGE[i]
    q = np.roll(EDGE, -4, 0)[i]
    t = np.arctan2(q[:, 1] - p[:, 1], q[:, 0] - p[:, 0])
    P.append(
        blades(
            p[:, 0],
            p[:, 1],
            ground(p[:, 0], p[:, 1]) + 0.05,
            t,
            1.55,
            0,
            0,
            0.03,
            0.016,
            (1.0, 0.05, 0.12),
            (1.0, 0.05, 0.12),
            0.8,
        )
    )  # wet lid line
    return np.concatenate(P)


def stars(p, size, colour, spin, lit):
    n = len(p)
    return np.float32(
        np.column_stack(
            [
                p,
                np.broadcast_to(size, (n,)),
                np.broadcast_to(np.asarray(colour, float), (n, 3)),
                np.broadcast_to(spin, (n,)),
                rng.random(n),
                np.broadcast_to(lit, (n,)),
            ]
        )
    )


def lights():
    S = []
    n = 9000
    r = 0.44 + 0.70 * rng.random(n) ** 0.9
    arm = rng.integers(0, 5, n) * 2 * np.pi / 5
    a = arm + 1.9 * np.log(r / 0.42) + rng.normal(0, 0.16 + 0.18 * (rng.random(n) < 0.35), n)
    z = 0.10 + 0.26 * np.exp(-(((r - 0.5) / 0.3) ** 2)) * rng.random(n) + rng.normal(0, 0.03, n)
    hot = np.clip((r - 0.44) / 0.55, 0, 1)[:, None]
    c = mix(np.array((0.45, 0.85, 1.0))[None], np.array((0.14, 0.36, 1.0))[None], hot) * (
        rng.random((n, 1)) ** 2.6 * 1.2 + 0.06
    )
    pink = rng.random(n) < 0.06
    c[pink] = np.array((1.3, 0.80, 0.30))
    S.append(
        stars(
            np.c_[r * np.cos(a), r * np.sin(a), z], rng.uniform(0.0035, 0.0085, n), c, 0.10 / np.sqrt(r), 1.0
        )
    )  # the galaxy itself
    n = 2600
    a = rng.uniform(0, 6.28, n)
    r = np.sqrt(rng.random(n)) * 14
    S.append(
        stars(
            np.c_[r * np.cos(a), r * np.sin(a), rng.uniform(0.25, 3.6, n) + 0.02 * r * r],
            rng.uniform(0.004, 0.013, n),
            mix(np.array((1.0, 0.62, 0.30))[None], np.array((0.45, 0.62, 1.0))[None], rng.random((n, 1)))
            * rng.uniform(0.3, 1.6, n)[:, None],
            0.012,
            0.35,
        )
    )  # drifting dust
    n = 9000
    a = rng.uniform(0, 6.28, n)
    e = np.arcsin(rng.random(n) * 0.98)
    band = np.exp(-(((e - 0.45 - 0.35 * np.sin(a)) / 0.16) ** 2))
    k = rng.random(n) < 0.35 + 0.65 * band
    a, e = a[k], e[k]
    n = len(a)
    R = 70.0
    S.append(
        stars(
            R * np.c_[np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)],
            R * rng.uniform(0.0004, 0.0013, n),
            mix(np.array((1.0, 0.8, 0.7))[None], np.array((0.6, 0.75, 1.0))[None], rng.random((n, 1)))
            * rng.uniform(0.2, 1.5, n)[:, None],
            0.0,
            2.0,
        )
    )  # sky
    return np.concatenate(S)


def mesh():
    r = np.r_[np.linspace(0.40, 3.4, 210), np.geomspace(3.45, 40, 150)]
    a = np.linspace(0, 2 * np.pi, 541)
    A, R = np.meshgrid(a, r)
    x, y = (R * np.cos(A)).ravel(), (R * np.sin(A)).ravel()
    d, _ = outside(x, y)
    z = ground(x, y, d) - 0.03
    s = light(x, y, d)
    c = np.where(d[:, None] < 0, np.array((0.020, 0.026, 0.05)), np.array((0.040, 0.002, 0.006))) * s[:, None]
    c = np.where((np.hypot(x, y) < 1.02)[:, None], np.array((0.004, 0.006, 0.02)), c)
    c = c * np.where(d > 0, 1 - 0.8 * sm(1, 9, d), 1)[:, None]
    m, n = A.shape
    i = (np.arange(m - 1)[:, None] * n + np.arange(n - 1)).ravel()
    return np.float32(np.c_[x, y, z, c]), np.uint32(np.c_[i, i + 1, i + n, i + 1, i + n + 1, i + n]).ravel()


def build(path="garden.npz"):
    """Plant everything and save it for the renderer."""
    la, ir = lashes(), iris()
    sk, wh = skin(), white()
    s = lights()
    v, i = mesh()
    (A, B, C), W = garden()
    st = np.concatenate([ir, la[:320]])
    d = {}
    for k, (m, q) in dict(
        r0=(rose(19, 7, 7, 1), A[::2]),
        r1=(rose(17, 7, 7, 2), A[1::2]),
        r2=(rose(13, 4, 5, 3), B),
        r3=(rose(9, 4, 4, 4), C),
        w0=(daisy(1), W[::2]),
        w1=(daisy(2), W[1::2]),
        iris=(great(), np.float32([[0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 2, 0.5]])),
    ).items():
        d[k + "_v"], d[k + "_i"], d[k + "_q"] = m[0], m[1], q
    np.savez(path, blades=np.concatenate([sk, wh, ir, la]), stems=st, stars=s, verts=v, index=i, **d)
    print(
        "roses",
        len(A) + len(B) + len(C),
        "white flowers",
        len(W),
        "near roses",
        len(A),
        "triangles",
        sum(len(d[k + "_i"]) // 3 * len(d[k + "_q"]) for k in ("r0", "r1", "r2", "r3", "w0", "w1", "iris")),
    )


if __name__ == "__main__":
    build()
