"""Photo-based resin doll. mm, front -Y. Run from repo root as python -m v2.model."""

import itertools
import sys
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.interpolate import CubicSpline
from skimage.measure import marching_cubes

from build import A, M, ball, bore, clip, mesh, rod, solid, union

dest = Path("out/v2")
dest.mkdir(exist_ok=True)
Z = A([0.0, 0.0, 1.0])
X = A([1.0, 0.0, 0.0])
Y = A([0.0, 1.0, 0.0])
neck = 256 * Z
waist = 213 * Z
shoulder = A([17.8, 1, 231.5])
hip = A([10.9, 0, 174.5])
elbow = A([24.6, 1, 198.0])
wrist = A([35.0, -1, 160.0])
knee = A([15.0, -1.0, 105.0])
ankle = A([17.8, 0.0, 27.0])
junction = 230 * Z
fork = 185 * Z


def write(k, s):
    assert s.volume() > 0, (k, s.status())
    pieces = s.decompose()
    if len(pieces) > 1:
        print("pieces", k, [p.volume() for p in pieces][:8])
        assert (
            sum(abs(p.volume()) for p in pieces) - s.volume() < 0.001
            and sorted(abs(p.volume()) for p in pieces)[-2] < 0.001
        )
        s = max(pieces, key=lambda p: p.volume())
    m = mesh(s)
    print(k, len(m.faces), m.is_volume, flush=True)
    m.export(dest / (k + ".stl"))


def pair(k, s):
    write("right_" + k, s)
    write("left_" + k, s.mirror(X))


def g(x, w):
    return np.exp(-((x / w) ** 2))


def oval(c, r):
    return M.sphere(1, 96).scale(r).translate(c)


def rings(rows, detail=None, N=112, step=0.32):
    """Interpolate z, lateral & sagittal center, width and depth radii. Sculpt before cutting."""
    rows = A(rows)
    z = np.linspace(rows[0, 0], rows[-1, 0], int(np.ptp(rows[:, 0]) / step) + 2)
    cx, cy, w, d = CubicSpline(rows[:, 0], rows[:, 1:], bc_type="natural")(z).T[
        :, :, None
    ]
    t = np.arange(N) * 2 * np.pi / N
    x = cx + w * np.sin(t)
    y = cy - d * np.cos(t)
    z = np.broadcast_to(z[:, None], x.shape)
    if detail:
        detail(x, y, z, t)
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    i = np.arange(len(v) - N)
    j = i // N * N + (i + 1) % N
    k = np.arange(1, N - 1)
    f = np.vstack(
        [
            np.c_[i, j, j + N],
            np.c_[i, j + N, i + N],
            np.c_[k * 0, k + 1, k],
            np.c_[k * 0, k, k + 1] + len(v) - N,
        ]
    )
    return solid(tm.Trimesh(v, f, process=False))


def portrait(x, y, z, t):
    crown = z > 281
    radius = np.sqrt(np.maximum(0.00008, 1 - ((z[crown] - 281) / 19) ** 2))
    x[crown] = 18.05 * radius * np.broadcast_to(np.sin(t), x.shape)[crown]
    y[crown] = 1 - 19.31 * radius * np.broadcast_to(np.cos(t), x.shape)[crown]
    u = abs(x)
    # malar pad, temples and orbital hollow
    q = (u - 7.71) / 4.67
    arc = np.maximum(0, 1 - q * q)
    line = 271.15 + 1.58 * q
    top = line + 3.46 * arc**0.87
    low = line - 1.51 * arc**0.96
    lid = np.clip((1.07 - abs(q)) * 4.2, 0, 1)
    lid = lid**2 * (3 - 2 * lid)
    relief = 1.80 * g(u - 9.33, 5.7) * g(z - 266.41, 3.65) - 1.16 * g(q, 1.04) * g(
        z - line, 3.42
    )
    relief += 0.78 * g(q, 0.96) * g(z - top - 1.48, 1.55)
    relief += 1.64 * g(q, 0.78) * g(z - line - 0.56, 2.32)
    relief += lid * (
        0.73 * g(z - top, 0.57)
        - 0.29 * g(z - top + 0.62, 0.39)
        + 0.12 * g(z - low, 0.6)
        - 0.085 * g(z - low - 0.4, 0.34)
    )
    wing = u - 12.45
    relief += (
        1.02 * g(wing - 0.75, 1.54) * g(z - 273.4 + 0.18 * wing - 0.18 * wing**2, 0.57)
    )
    # bridge, tip, alae, nostrils, philtrum
    relief += 1.45 * g(u, 1.75) * g(z - 266.4, 3.88) + 2.17 * g(u, 1.32) * g(
        z - 264.27, 1.11
    )
    relief += 0.88 * g(u - 1.43, 0.73) * g(z - 263.36, 0.64) - 0.52 * g(
        u - 1.07, 0.42
    ) * g(z - 263.06, 0.21)
    relief += 0.24 * g(u - 0.54, 0.41) * g(z - 262.1, 0.86)
    mouth = 260.73 + 0.58 * (u / 3.65) ** 2 + 0.13 * g(u, 0.63)
    m = np.exp(-((u / 2.95) ** 4))
    relief += 0.57 * g(u, 4.6) * g(z - 260.5, 1.9)
    relief += m * (
        0.97 * g(z - mouth - 0.49 - 0.23 * g(u - 0.98, 0.61), 0.49)
        + 1.04 * g(z - mouth + 0.68, 0.57)
        - 0.28 * g(z - mouth, 0.32)
        - 0.22 * g(z - mouth + 1.46, 0.5)
    )
    relief -= 0.33 * g(u - 3.34, 0.47) * g(z - 261.4, 0.33)
    relief += 0.69 * g(u, 2.9) * g(z - 256.75, 1.48)
    relief += 1.15 * g(z - 254, 5.2) * g(u, 6.5)
    y -= relief * np.clip(np.cos(t) * 2.5, 0, 1)


def head():
    rows = [
        [252.65, 0, -11.91, 0.35, 0.4],
        [253.1, 0, -10.32, 2.54, 2.4],
        [254, 0, -8.2, 4.46, 4.5],
        [255.5, 0, -5.1, 6.33, 8.25],
        [258, 0, -2.55, 9.64, 11.55],
        [261, 0, -1, 12.51, 15.1],
        [265, 0, 0.25, 15.82, 17.65],
        [267, 0, 0.46, 17.12, 18.15],
        [271, 0, 0.68, 16.91, 18.62],
        [276, 0, 0.83, 17.42, 19.35],
        [281, 0, 1, 18.05, 19.31],
        [285, 0, 1, 17.8, 18.75],
        [290, 0, 1, 16.1, 17],
        [294, 0, 1, 13.48, 14.3],
        [297, 0, 1, 9.68, 10.64],
        [299, 0, 1, 5.62, 6.24],
        [299.82, 0, 1, 2.42, 2.64],
        [300, 0, 1, 0.35, 0.4],
    ]
    h = rings(rows, portrait, 640, 0.081).simplify(0.008)

    def helix(x, y, z, t):
        x -= 0.14 * (267 - z)
        r = np.sqrt(
            ((x - 17.62 - 0.33 * (z - 267)) / 2.4) ** 2 + ((z - 267) / 3.76) ** 2
        )
        y += np.clip(np.cos(t) * 3, 0, 1) * (
            0.96 * g(r, 0.51)
            - 0.45 * g(r - 0.78, 0.19)
            - 0.53 * g(x - 17.8 - 0.3 * (z - 267), 0.5) * g(z - 267.7, 1.65)
        )

    ear = rings(
        [
            [262.3, 16, -0.4, 0.3, 0.24],
            [263, 16, -0.6, 1.92, 1.18],
            [265, 16.85, -0.77, 2.84, 1.84],
            [268, 17.06, -0.55, 3.46, 1.92],
            [270.45, 17.25, -0.3, 2.98, 1.32],
            [271.25, 17.4, -0.25, 0.46, 0.31],
        ],
        helix,
        112,
        0.12,
    )
    ear = ear.translate(3.25 * Z)
    h = h + ear + ear.mirror(X)
    h = clip(h + ball(neck, 6.65, 96), neck + 0.06 * Z, Z - 0.36 * Y)
    h = h - ball(neck, 4.72, 96) - bore([neck - 6 * Z, neck + 21 * Z], 2.62)
    p = A([0, 1, 284.0])
    cap = clip(h, p + 0.16 * Z, Z)
    h = (
        clip(h, p, -Z)
        - clip(oval(p - 4 * Z, [14.15, 14.35, 14.65]), p - 3.55 * Z, -Z)
        - rod(p - 5 * Z, p + Z, 11.74, 128)
    )
    cap = cap + rod(p - 2.36 * Z, p + Z, 11.42, 128)
    cap = cap - rod(p - 4 * Z, p + 2 * Z, 9.32, 128) - oval(p + Z, [9.36, 9.36, 11.88])
    for sign in (-1, 1):
        a = p + sign * 14.43 * X
        h -= rod(a - 1.29 * Z, a + Z, 1.13)
        cap -= rod(a, a + 1.45 * Z, 1.13)
        h -= rod([sign * 4, 4, 274], [sign * 4, 24, 269], 1.76)
    write("head", h)
    write("headcap", cap)


class Clay:
    """Blend anatomical volumes on a local grid, keeping machined faces analytic."""

    def __init__(self, lo, hi, step):
        self.xyz = np.ogrid[tuple(slice(a, b, step) for a, b in zip(lo, hi))]
        self.xyz = [a.astype("f") for a in self.xyz]
        self.origin = lo
        self.pitch = step
        self.field = None

    def add(self, f, w):
        if self.field is None:
            self.field = f
        else:
            self.field = np.minimum(self.field, f) - np.maximum(
                w - abs(self.field - f), 0
            ) ** 2 / (4 * w)

    def ell(self, p, r, w, mirror=False):
        x, y, z = self.xyz
        if mirror:
            x = abs(x)
        self.add(
            (np.sqrt(sum(((a - b) / c) ** 2 for a, b, c in zip([x, y, z], p, r))) - 1)
            * min(r),
            w,
        )

    def trunk(self, rows):
        x, y, z = self.xyz
        rows = A(rows)
        zc = np.clip(z, *rows[[0, -1], 0])
        mid, r, d = CubicSpline(rows[:, 0], rows[:, 1:], bc_type="natural")(
            zc.ravel()
        ).T.astype("f")
        self.add(
            np.maximum(
                (np.sqrt((x / r) ** 2 + ((y - mid) / d) ** 2) - 1) * d,
                np.maximum(rows[0, 0] - z, z - rows[-1, 0]).astype("f"),
            ),
            1,
        )

    def finish(self):
        v, f, *_ = marching_cubes(
            self.field,
            0,
            spacing=(self.pitch,) * 3,
            allow_degenerate=False,
            gradient_direction="ascent",
        )
        m = tm.Trimesh(v + self.origin, f, process=False)
        if m.volume < 0:
            m.invert()
        return solid(m).simplify(0.014)


def unchanged(name, blank):
    """Identity for v2. Later revisions can register a blank before joint cutting."""
    return blank


def torso(wrap=unchanged, save=write):
    c = Clay([-26, -18, 209], [26, 16, 259], 0.215)
    c.trunk(
        [
            [211, 0, 10.3, 8.4],
            [216, 0, 12.2, 9.3],
            [222, 0.4, 13.62, 9.82],
            [228, 0.65, 14, 9.25],
            [232, 1, 16.4, 8.38],
            [235, 1, 16, 7.45],
            [237.5, 1, 13.6, 6.4],
            [240, 0.86, 8.25, 5.03],
            [243, 0.57, 5.1, 4.27],
            [249, 0.14, 3.96, 3.88],
            [254, 0, 3.9, 3.86],
        ]
    )
    c.ell(shoulder, [6.55] * 3, 4.6, True)
    c.ell([6.38, -7.28, 217.55], [6.82, 6.48, 5.85], 4.8, True)
    x, y, z = c.xyz
    c.field -= (
        0.46 * g(z - 233.22 - 0.22 * abs(x), 1.09) * g(abs(x) - 7, 6.6) * g(y + 6, 4.3)
    )
    chest = wrap("chest", c.finish())
    print("chest", chest.status())
    a = Clay([-24, -18, 161], [24, 19, 217], 0.215)
    a.trunk(
        [
            [165, 0, 6, 7],
            [172, 0, 15, 10.55],
            [177, 0, 19.86, 11.73],
            [181, 0, 18.54, 11.35],
            [186, -0.3, 13.9, 9.58],
            [193, -0.6, 8.98, 7.44],
            [198, -0.42, 8.46, 7.18],
            [205, -0.1, 9.65, 7.88],
            [214, 0, 11.34, 8.76],
        ]
    )
    a.ell(hip, [10.78] * 3, 3.2, True)
    a.ell([8, 5.45, 175], [10.36, 8.36, 10.76], 4.74, True)
    x, y, z = a.xyz
    a.field += 0.46 * g(x, 0.67) * g(y + 9, 2.7) * g(z - 190, 0.97) + 0.46 * g(
        x, 1.1
    ) * g(y - 9, 4) * g(z - 191, 14)
    pelvis = wrap("pelvis", a.finish())
    for sign in (-1, 1):
        b = shoulder * [sign, 1, 1]
        hp = hip * [sign, 1, 1]
        # oblique seats with an unbroken arc of material across the outside
        chest = (
            clip(chest, b, [-sign, 0.026, 0.316])
            - ball(b, 4.81, 96)
            - bore([b, junction], 1.68)
        )
        for side in [-1, 1]:
            pelvis = clip(pelvis, hp, [-sign * 0.365, side * 0.304, 1])
        pelvis = pelvis - ball(hp, 8.86, 96) - bore([hp, fork], 1.7)
    pelvis = clip(pelvis, hip - 4.03 * Z, Z)
    chest = clip(chest, waist, Z) - ball(waist, 6.86, 96)
    chest = chest + ball(neck, 4.41, 96)
    chest -= bore([waist, junction, neck, neck + Z * 6], 2.33)
    pelvis = clip(pelvis, waist - 0.16 * Z, -Z) + ball(waist, 6.55, 96)
    pelvis -= bore([fork, waist, waist + Z * 9], 2.53)
    save("pelvis", pelvis)
    save("chest", chest)


roll = -21.0


def spin(m, p, deg):
    return m.translate(-p).rotate([0, 0, deg]).translate(p)


def local(p):
    return elbow + tm.transformations.rotation_matrix(np.radians(-roll), Z)[:3, :3] @ (
        p - elbow
    )


def swivel(p, axis, deg):
    return p.translate(-axis).rotate([deg, 0, 0]).translate(axis)


def fan(c, a, extent):
    return union(swivel(bore([c, a], 1.64), c, u) for u in np.linspace(0, extent, 13))


def link(mid, d, r, flex, upper, lower):
    # Divide the relief between socket and link on the flexion side. Keep the
    # patella / olecranon side full, even at maximum bend.
    a, b = mid + d * Z, mid - d * Z
    x, y, z = mid
    outer = r + 1.94
    body = rings(
        [
            [z + t * d, x, y - flex * offset, outer - extra, outer - extra - offset]
            for t, extra, offset in [
                (-1, 0.45, 0.19),
                (-0.78, 0.19, 0.28),
                (0, 0.03, 0.65),
                (0.78, 0.19, 0.28),
                (1, 0.45, 0.19),
            ]
        ]
    )
    for c, sign in [(a, 1), (b, -1)]:
        body = clip(body, c - sign * 0.17 * Z, -sign * Z)
        body = clip(
            body,
            c - sign * 0.14 * Z,
            -sign * Z - (0.62 if flex == 1 else 0.777) * flex * Y,
        )
    body = body + ball(a, r, 96) + ball(b, r, 96)
    return (
        body - bore([a, b], 1.67) - fan(a, upper, -60 * flex) - fan(b, lower, 60 * flex)
    )


def cup(s, c, r, sign, flex):
    s = clip(s, c, sign * Z)
    s = clip(s, c, sign * Z - (0.62 if flex == 1 else 0.48) * flex * Y)
    return s - ball(c, r + 0.31, 96)


def endcup(s, c, r):
    for side in (-1, 1):
        s = clip(s, c, Z + side * 0.376 * Y)
    return s - ball(c, r + 0.31, 96)


def arms(wrap=unchanged, emit=pair):
    a, b = elbow + 3.6 * Z, elbow - 3.6 * Z
    upper = rings(
        [
            [201, 24.6, 1, 5.12, 5.12],
            [204, 24.26, 1, 5, 5.05],
            [210, 23.15, 1, 4.42, 4.6],
            [218, 21.64, 1, 4.51, 4.81],
            [225, 20.48, 1, 4.96, 5.24],
            [230, 19.6, 1, 5.18, 5.68],
            [233, 18.92, 1, 4.81, 5.32],
            [236, 17.86, 1, 3.92, 4.06],
            [237.6, 17.46, 1, 1.84, 2.08],
            [238, 17.27, 1, 0.42, 0.51],
        ]
    )
    upper = wrap("upper_arm", upper)
    for angle in (-15, 0, 15, 30, 45):
        rotation = tm.transformations.rotation_matrix(np.radians(angle), X)[:3, :3]
        upper = clip(upper, shoulder + 0.18 * X, rotation @ (X - 0.026 * Y - 0.316 * Z))
    upper = (
        upper
        + ball(shoulder, 4.5, 96)
        - fan(shoulder, junction, 45)
        - fan(shoulder, junction, -15)
    )
    upper = spin(cup(spin(upper, a, -roll), a, 3, 1, -1), a, roll) - bore(
        [a, arm_port, arm_line, [20.5, 1, 226], shoulder, junction], 1.63
    )
    lower = rings(
        [
            [159.7, 35, -1, 4.68, 4.68],
            [163, 34.36, -0.87, 4.66, 4.66],
            [171, 32.13, -0.41, 4.24, 4.51],
            [181, 28.95, 0.25, 5.08, 5.29],
            [188, 26.56, 0.79, 5.34, 5.48],
            [192, 25, 1, 5.08, 5.13],
            [195, 24.6, 1, 5.13, 5.13],
        ]
    )
    lower = wrap("forearm", lower)
    lower = endcup(
        spin(cup(spin(lower, b, -roll), b, 3, -1, -1), b, roll), wrist, 2.62
    ) - bore([wrist, fore_line, fore_port, b], 1.62)
    emit("upper_arm", upper.simplify(0.003))
    emit("forearm", lower)
    emit(
        "elbow",
        spin(link(elbow, 3.6, 3, -1, local(arm_port), local(fore_port)), elbow, roll),
    )


def legs(wrap=unchanged, emit=pair):
    a, b = knee + 4.4 * Z, knee - 4.4 * Z
    upper = rings(
        [
            [109, 15, -1, 5.8, 5.86],
            [113, 14.76, -1, 5.78, 6.14],
            [122, 14.42, -0.68, 6.42, 7.35],
            [135, 13.61, -0.52, 8.33, 9.1],
            [150, 12.49, -0.66, 10.23, 10.86],
            [157, 12.02, -0.1, 10.67, 11.55],
            [162, 11.5, 0.28, 10.52, 11.27],
            [167, 11.14, 0.22, 9.54, 10.12],
            [172, 11.06, 0, 8.83, 9.19],
            [177, 10.91, 0, 8.21, 8.31],
            [181, 10.9, 0, 6.5, 6.55],
        ]
    )
    upper = wrap("thigh", upper)
    # Sweep the pelvic opening in thigh coordinates. Keep the spherical
    # surface intact, trimming only the shaft behind the ball.
    for angle in (-15, 0, 12, 24, 36, 43):
        rotation = tm.transformations.rotation_matrix(np.radians(angle), X)[:3, :3]
        upper = union(
            clip(upper, hip - 0.23 * Z, rotation @ (0.365 * X + side * 0.304 * Y - Z))
            for side in [-1, 1]
        )
    upper = upper + ball(hip, 8.55, 96) - fan(hip, fork, 43) - fan(hip, fork, -15)
    upper = cup(upper, a, 3.64, 1, 1) - bore(
        [a, thigh_port, thigh_line, hip, fork], 1.64
    )
    lower = rings(
        [
            [26.8, 17.8, 0, 4.88, 4.92],
            [31, 17.74, 0, 4.84, 4.87],
            [39, 17.6, 0.1, 4.61, 4.96],
            [54, 17.54, 0.35, 5.28, 5.93],
            [69, 17.4, 1.46, 7.27, 7.64],
            [79, 17.18, 1.47, 7.86, 8.27],
            [87, 16.58, 0.91, 7.34, 7.71],
            [97, 15.2, -0.73, 5.72, 6.16],
            [101, 15, -1, 5.8, 5.84],
        ]
    )
    lower = wrap("shin", lower)
    lower = endcup(cup(lower, b, 3.64, -1, 1), ankle, 2.9) - bore(
        [ankle, shin_line, shin_port, b], 1.62
    )
    emit("thigh", upper.simplify(0.003))
    emit("shin", lower)
    emit("knee", link(knee, 4.4, 3.64, 1, thigh_port, shin_port))


# Bias the port toward the back of the cup to keep the elastic inside
# the elbow silhouette in extension.
rear = tm.transformations.rotation_matrix(np.radians(roll), Z)[:3, 1]
arm_port = elbow + 7.94 * Z + 1.85 * rear
fore_port = elbow - 7.94 * Z + 1.85 * rear
arm_line = A([21.95, 1, 216])
fore_line = A([29.6, 0, 179])
thigh_port = knee + 9.72 * Z - 2.56 * Y
shin_port = knee - 9.72 * Z - 2.56 * Y
thigh_line = A([13.15, 0, 141])
shin_line = A([17.0, 1.0, 77])


def tendon(c, a, b):
    return union(swivel(bore([c, a], 1.63), c, t) for t in range(-20, 21, 5)) + bore(
        [c, b], 1.62
    )


def digit(clay, nodes, w=0.48):
    for a, b in itertools.pairwise(nodes):
        v = np.subtract(b[:3], a[:3])
        delta = [g - q for g, q in zip(clay.xyz, a)]
        u = np.clip(sum(g * h for g, h in zip(delta, v)) / (v @ v), 0, 1).astype("f")
        d = np.sqrt(sum((g - h * u) ** 2 for g, h in zip(delta, v)))
        clay.add(d - a[3] - (b[3] - a[3]) * u, w)


hand_pin = wrist + tm.transformations.rotation_matrix(np.radians(-12), Y)[:3, :3] @ [
    1.75,
    -0.45,
    -6.25,
]
foot_pin = ankle + [0, -1.6, -9]


def extremity(m, c, r, p, f, pin_axis=X):
    stub = bore([c, p], r + 0.64)
    base = clip(m + stub, c - 0.19 * Z, -Z)
    for side in [-1, 1]:
        base = clip(base, c - 0.19 * Z, -Z + side * 0.025 * Y)
    return (
        (base + ball(c, r, 96))
        - tendon(c, f, p)
        - rod(p - 11 * pin_axis, p + 11 * pin_axis, 0.78)
    )


def hands(wrap=unchanged, emit=pair, pin_axis=X):
    # A flattened palm and five tapered, individually flexed rays.
    c = Clay([-11, -7, -25], [19, 7, 3], 0.118)
    digit(
        c, [(0, 0, 0, 2.8), (1.8, -0.55, -6.4, 3.23), (3.45, -0.81, -9.17, 2.38)], 1.2
    )
    digit(
        c,
        [(-0.78, -0.36, -8, 2.08), (2.95, -0.74, -9, 2.37), (7.26, -0.53, -8.74, 1.7)],
        1.45,
    )
    digit(
        c,
        [
            (0.75, -0.98, -4.79, 2.32),
            (-1.3, -1.5, -7.2, 1.69),
            (-2.84, -1.91, -10.15, 1.34),
            (-3.82, -1.72, -12.4, 1.03),
            (-4, -1.19, -13.42, 0.91),
        ],
        0.86,
    )
    for i, (x, dx, h) in enumerate(
        [
            (0, 1.78, 19.57),
            (3.12, 8.78, 22.37),
            (6.26, 12.93, 20.59),
            (9.11, 15.66, 16.62),
        ]
    ):
        y = -0.72 + 0.21 * i
        digit(
            c,
            [
                (x - 0.75, y, -8.84, 1.48),
                (x + 0.72, y - 0.27, -11.04 + i * 0.29, 1.26),
                (
                    [0.78, 5.36, 9.04, 12.86][i],
                    y - 0.48,
                    -[15.8, 16.7, 15.8, 13.75][i],
                    1.07,
                ),
                (x + 0.87 * (dx - x), y - 0.11, -h * 0.93, 0.97),
                (dx, y + 0.67 + i * 0.15, -h, 0.85),
            ],
            0.92,
        )
    palm = mesh(c.finish())
    tm.smoothing.filter_laplacian(palm, iterations=4)
    emit(
        "hand",
        extremity(
            wrap("hand", solid(palm).rotate([0, -12, 0]).translate(wrist)),
            wrist,
            2.62,
            hand_pin,
            fore_line,
            pin_axis,
        ),
    )


def feet(wrap=unchanged, emit=pair):
    c = Clay([-12, -25, -2], [13, 11, 30], 0.157)
    c.ell([0, 0, 21.2], [4.79, 4.84, 7.56], 2.0)
    c.ell([0, 0.85, 14.68], [5.89, 6.8, 7.86], 2.58)
    digit(
        c, [(0, -1, 15.58, 5.73), (0.56, -6, 10.24, 5.1), (0.44, -11, 6.64, 4.57)], 3.18
    )
    c.ell([0, -12.6, 5.4], [7.61, 5.76, 4.21], 2.14)
    for i, (x, w, y) in enumerate(
        [
            (-5.5, 2.03, -20.6),
            (-2, 1.65, -20.62),
            (1.08, 1.51, -19.96),
            (3.9, 1.42, -18.93),
            (6.32, 1.23, -17.46),
        ]
    ):
        digit(
            c,
            [
                (x * 0.78, -13.5, 5.09, w + 0.91),
                (x, -16.7 + i * 0.47, 3.63, w + 0.22),
                (x + 0.28, y, w + 0.17 + i * 0.19, w),
            ],
            0.41,
        )
    foot = c.finish().translate(ankle[0] * X)
    foot = foot.translate(-Z * foot.bounding_box()[2])
    emit("foot", extremity(wrap("foot", foot), ankle, 2.9, foot_pin, shin_line))


if __name__ == "__main__":
    for fn in (head, torso, arms, legs, hands, feet):
        if not sys.argv[1:] or fn.__name__ in sys.argv[1:]:
            fn()
