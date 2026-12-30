"""FLAME and ARKit surface correspondences and contact calibration."""

from math import comb

import numba as nb
import numpy as np
from scipy.spatial.transform import Rotation

from ._weights import group
from .kernels import measure_batch, solve_batch
from .rbf import NAMES as channels
from .rbf import ad, base, skin_topology, v

# Refine
BLINK = (8, 9)

JAW, CLOSE = (24, 26)


def contour_topology(points, tri):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edge, inv = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    adj = np.full((len(edge), 2), -1, int)
    adj[inv, (edges[:, 0] > edges[:, 1]).astype(int)] = np.tile(np.arange(len(tri)), 3)
    return points, tri, edge, adj


def openings(pos, channel, step=0.45, topology=skin_topology):
    """Vertical intervals uncovered by the projected skin, with edge derivatives."""
    base, tri, edge, adj = topology
    x, y = pos[:, :2].T
    a, b, c = tri.T
    front = np.r_[(x[b] - x[a]) * (y[c] - y[a]) > (x[c] - x[a]) * (y[b] - y[a]), False]
    sign = front[adj[:, 0]].astype(int) - front[adj[:, 1]]
    use = sign != 0
    a, b = edge[use].T
    if channel == CLOSE:
        samples, lo, hi = np.arange(-31.13, 31.14, step), -100, -30
    else:
        side = 1 if channel == BLINK[0] else -1
        samples, lo, hi = side * np.arange(14.13, 48, step), 9, 33
    i, j = np.nonzero(
        (samples[:, None] >= np.minimum(x[a], x[b])) & (samples[:, None] < np.maximum(x[a], x[b]))
    )
    direction = np.sign(x[b[j]] - x[a[j]]) * sign[use][j]
    a, b = a[j], b[j]
    t = (samples[i] - x[a]) / (x[b] - x[a])
    level = y[a] * (1 - t) + y[b] * t
    order = np.lexsort((level, i))
    # All scans start below the mesh with zero coverage.
    down, up = order[:-1], order[1:]
    gap = (
        (i[down] == i[up])
        & (np.cumsum(direction[order])[:-1] == 0)
        & (level[down] > lo)
        & (level[up] < hi)
    )
    # At oblique angles a ray can exit and re-enter the cropped face at
    # the temple. Count only intervals bounded by actual periocular or lip
    # material in the neutral FLAME topology.
    if channel in BLINK:
        local = (
            (abs(base[:, 0]) < 50) & (abs(base[:, 0]) > 10) & (base[:, 1] > 7) & (base[:, 1] < 35)
        )
    else:
        local = (abs(base[:, 0]) < 32) & (base[:, 1] > -57) & (base[:, 1] < -29)
    rim = local[a] | local[b]
    gap &= rim[up] & rim[down]
    ends = np.stack([up[gap], down[gap]])
    slope = (y[b[ends]] - y[a[ends]]) / (x[b[ends]] - x[a[ends]])
    return level[ends[0]] - level[ends[1]], (a[ends], b[ends], t[ends], slope)


# Etf contours
STEP = 0.25


@nb.njit(parallel=True)
def areas(batch, tri, edges, adj, masks):
    out = np.zeros((len(batch), 3))
    for i in nb.prange(len(batch)):
        q = batch[i]
        front = np.zeros(len(tri) + 1, np.int32)
        for j in range(len(tri)):
            a, b, c = tri[j]
            front[j] = (q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) > (q[c, 0] - q[a, 0]) * (
                q[b, 1] - q[a, 1]
            )
        # One sorted list of oriented crossings per ray.
        n = np.zeros(530, np.int32)
        levels = np.empty((530, 32))
        dirs = np.empty((530, 32), np.int32)
        rims = np.empty((530, 32), np.int32)
        for j in range(len(edges)):
            sign = front[adj[j, 0]] - front[adj[j, 1]]
            if sign == 0:
                continue
            a, b = edges[j]
            if q[a, 0] > q[b, 0]:
                a, b = b, a
                sign = -sign
            x_min, h = q[a, 0], q[b, 0]
            if h <= x_min:
                continue
            for k in range(3):
                start = -31.13 if k == 0 else (14.13 if k == 1 else -47.88)
                count = 250 if k == 0 else 136
                first = max(0, int(np.ceil((x_min - start) / STEP)))
                end = min(count, int(np.ceil((h - start) / STEP)))
                offset = 0 if k == 0 else (250 if k == 1 else 386)
                for u in range(first, end):
                    ray = u + offset
                    y = q[a, 1] + (q[b, 1] - q[a, 1]) * ((start + u * STEP - x_min) / (h - x_min))
                    z = n[ray]
                    if z >= 32:
                        out[i, k] = np.nan
                        continue
                    n[ray] += 1
                    while z > 0 and levels[ray, z - 1] > y:
                        levels[ray, z] = levels[ray, z - 1]
                        dirs[ray, z] = dirs[ray, z - 1]
                        rims[ray, z] = rims[ray, z - 1]
                        z -= 1
                    levels[ray, z] = y
                    dirs[ray, z] = sign
                    rims[ray, z] = masks[k, a] or masks[k, b]
        for ray in range(522):
            k = 0 if ray < 250 else (1 if ray < 386 else 2)
            low = -100 if k == 0 else 9
            high = -30 if k == 0 else 33
            depth = 0
            for z in range(n[ray] - 1):
                depth += dirs[ray, z]
                if (
                    depth == 0
                    and rims[ray, z]
                    and rims[ray, z + 1]
                    and levels[ray, z] > low
                    and levels[ray, z + 1] < high
                ):
                    out[i, k] += STEP * (levels[ray, z + 1] - levels[ray, z])
    return out


# Occlusion
record = {"retries": 0, "lip": 0}


@nb.njit(parallel=True)
def dense_areas(batch, tri, edges, adj, masks):
    out = np.zeros((len(batch), 3))
    for i in nb.prange(len(batch)):
        q = batch[i]
        front = np.zeros(len(tri) + 1, np.int32)
        for j in range(len(tri)):
            a, b, c = tri[j]
            front[j] = (q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) > (q[c, 0] - q[a, 0]) * (
                q[b, 1] - q[a, 1]
            )
        # One sorted list of oriented crossings per ray.
        n = np.zeros(530, np.int32)
        levels = np.empty((530, 192))
        dirs = np.empty((530, 192), np.int32)
        rims = np.empty((530, 192), np.int32)
        for j in range(len(edges)):
            sign = front[adj[j, 0]] - front[adj[j, 1]]
            if sign == 0:
                continue
            a, b = edges[j]
            if q[a, 0] > q[b, 0]:
                a, b = b, a
                sign = -sign
            x_min, h = q[a, 0], q[b, 0]
            if h <= x_min:
                continue
            for k in range(3):
                start = -31.13 if k == 0 else (14.13 if k == 1 else -47.88)
                count = 250 if k == 0 else 136
                first = max(0, int(np.ceil((x_min - start) / STEP)))
                end = min(count, int(np.ceil((h - start) / STEP)))
                offset = 0 if k == 0 else (250 if k == 1 else 386)
                for u in range(first, end):
                    ray = u + offset
                    y = q[a, 1] + (q[b, 1] - q[a, 1]) * ((start + u * STEP - x_min) / (h - x_min))
                    z = n[ray]
                    if z >= 192:
                        out[i, k] = np.nan
                        continue
                    n[ray] += 1
                    while z > 0 and levels[ray, z - 1] > y:
                        levels[ray, z] = levels[ray, z - 1]
                        dirs[ray, z] = dirs[ray, z - 1]
                        rims[ray, z] = rims[ray, z - 1]
                        z -= 1
                    levels[ray, z] = y
                    dirs[ray, z] = sign
                    rims[ray, z] = masks[k, a] or masks[k, b]
        for ray in range(522):
            k = 0 if ray < 250 else (1 if ray < 386 else 2)
            low = -100 if k == 0 else 9
            high = -30 if k == 0 else 33
            depth = 0
            for z in range(n[ray] - 1):
                depth += dirs[ray, z]
                if (
                    depth == 0
                    and rims[ray, z]
                    and rims[ray, z + 1]
                    and levels[ray, z] > low
                    and levels[ray, z + 1] < high
                ):
                    out[i, k] += STEP * (levels[ray, z + 1] - levels[ray, z])
    return out


def measure(q, top, test):
    neutral, tri, edges, adj = top
    x, y, _ = neutral.T
    eye = (abs(x) < 50) & (abs(x) > 10) & (y > 7) & (y < 35)
    mouth = (abs(x) < 32) & (y > -57) & (y < -29)
    q = np.ascontiguousarray(q, dtype=np.float64)
    masks = np.array([mouth, eye, eye])
    result = areas(q, tri, edges, adj, masks)
    retry = np.flatnonzero(~np.isfinite(result).all(1))
    if len(retry):
        if not np.isfinite(q[retry]).all():
            raise ValueError("Nonfinite mesh")
        record["retries"] += len(retry)
        dense = dense_areas(q[retry], tri, edges, adj, masks)
        ok = np.isfinite(result[retry])
        np.testing.assert_allclose(dense[ok], result[retry][ok], atol=1.0e-7)
        result[retry] = dense
    if test:
        for j in range(0, len(q), 121):
            original = [openings(q[j], c, STEP, top)[0].sum() * STEP for c in (CLOSE, 8, 9)]
            np.testing.assert_allclose(original, result[j], atol=0.0001)
    assert np.isfinite(result).all()
    return result


def robust_area(points, top):
    from .kernels import measure_batch

    a, p = measure_batch(points, top)
    bad = np.flatnonzero(~np.isfinite(a))
    if len(bad):
        from .kernels import dense_measure_batch as dense_lips

        record["lip"] += len(bad)
        a[bad], p[bad] = dense_lips(points[bad], top)
        if not np.isfinite(a[bad]).all():
            raise ValueError("Too many contour crossings")
    return a, p


# Jaw mapping
def basis(u, degree):
    t = np.asarray(u, dtype=np.float64)[..., None]
    k = np.arange(1, degree + 1)
    # Omit B_0. Every remaining Bernstein basis function vanishes at 0.
    return np.array([comb(degree, i) for i in k]) * t**k * (1 - t) ** (degree - k)


def design(a, b, degree):
    a, b = np.broadcast_arrays(a, b)
    surface = (basis(a, degree)[..., :, None] * basis(b, degree)[..., None, :]).reshape(
        a.shape + (degree**2,)
    )
    # Smooth, localized features where the directly transferred lips meet.
    contact = a * b * np.exp(-(((a - b - 0.10) / 0.052) ** 2))
    return np.concatenate([surface, contact[..., None] * basis(a, 3)], axis=-1)


class JawMapping:
    def __init__(self, path=None):
        d = group(path or "data/params")
        self.names = d["names"].tolist()
        self.params = d["params100"]
        self.degree = int(d["degree"])
        self.coeff = d["correction"]
        self.jaw = self.names.index("jawOpen")
        self.close = self.names.index("mouthClose")

    def __call__(self, weights, *, correct=True):
        w = np.asarray(weights, dtype=np.float64)
        if not w.ndim or w.shape[-1] != len(self.names) or not np.isfinite(w).all():
            raise ValueError("Expected finite weights in the stored channel order.")
        p = w @ self.params
        if correct:
            a, b = w[..., self.jaw], w[..., self.close]
            if np.any((a < 0) | (a > 1) | (b < 0) | (b > 1)):
                raise ValueError("jawOpen and mouthClose must be in [0, 1].")
            p += design(a, b, self.degree) @ self.coeff
        return p


# Lip mapping
def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def onset(a):
    # C1 transition from the unchanged neutral to the seam calibration.
    t = np.clip(a / 0.05, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 6 * (1.0 + 6.0 * t)


def response(a, b):
    a, b = np.broadcast_arrays(a, b)
    # Limit extrapolation in the overdriven region.
    b = np.minimum(a, b)

    def bern(u, d):
        return np.concatenate([(1 - u[..., None]) ** d, basis(u, d)], axis=-1)

    full = (bern(a, 5)[..., :, None] * bern(b, 5)[..., None, :]).reshape(a.shape + (36,))
    near = bern(a, 4) * np.exp(-(((a - b) / 0.047) ** 2))[..., None]
    return np.concatenate([full, near], axis=-1)


class LipMapping(JawMapping):
    def __init__(self, path=None):
        path = path or "data/params"
        super().__init__(path)
        d = group(path)
        self.lip = d["lip"]

    def __call__(self, weights, *, lock_singles=False, correct=True):
        w = np.asarray(weights, dtype=np.float64)
        previous = super().__call__(w, correct=True)
        if not correct:
            return previous
        a, b = w[..., self.jaw], w[..., self.close]
        c = design(a, b, self.degree) @ self.coeff
        k = onset(a) * smooth(1 - (b - a) / 0.14)
        if lock_singles:
            k = k * smooth(b / 0.06)
        # Limit only the two-channel contribution, never additional actions.
        anchor = a[..., None] * self.params[self.jaw] + b[..., None] * self.params[self.close]
        p = anchor + response(a, b) @ self.lip
        p[..., :100] = np.clip(p[..., :100], -8.0, 8.0)
        p[..., -3:] = np.clip(p[..., -3:], [0.0, -0.15, -0.15], [0.65, 0.15, 0.15])
        return previous + k[..., None] * (p - anchor - c)


# Aperture mapping
APERTURE = "data/runtime"


class ApertureMapping:
    def __init__(self, path=None):
        self.old = LipMapping()
        self.names = self.old.names
        z = group(path or APERTURE)
        self.st = tuple(z["s" + str(j)] for j in range(4))
        self.ft = tuple(z["t" + str(j)] for j in range(4))
        for k in [
            "si",
            "fi",
            "co",
            "dirs",
            "src",
            "delta",
            "face",
            "offset",
            "w",
            "joint",
            "shape",
            "pose",
        ]:
            setattr(self, k, z[k])

    def source(self, w):
        return (w @ self.delta).reshape(len(w), -1, 2) + self.src

    def local(self, p):
        rot = Rotation.from_rotvec(p[:, 100:]).as_matrix() - np.eye(3)
        tr = rot.transpose(0, 2, 1)
        x = p[:, :100]
        s = (x @ self.shape + rot.reshape(len(p), 9) @ self.pose).reshape(len(p), -1, 3)
        q = self.face + s + self.w * ((self.offset + s - (x @ self.joint.T)[:, None, :]) @ tr)
        dir0 = (self.co @ self.shape).reshape(-1, 3)
        d = dir0 + self.w * ((dir0 - self.joint @ self.co) @ tr)
        return np.ascontiguousarray(q[:, :, :2]), np.ascontiguousarray(d[:, :, :2])

    def adjust(self, w, p, diagnose=False):
        a, src = measure_batch(self.source(w), self.st)
        q, d = self.local(p)
        # Preserve isolated channels and the tuned jawOpen x mouthClose pair.
        extra = w[:, 27:49]
        mix = np.sum(extra, axis=1)
        second = mix + w[:, 24] + w[:, 26] - np.maximum.reduce([extra.max(1), w[:, 24], w[:, 26]])
        k = smooth(np.minimum(mix, second) / 0.025)
        # Limit the *change*. The existing multi-channel sum itself can exceed 8.
        lo = np.full(len(p), -6.0)
        hi = -lo
        # Zero projected area alone cannot distinguish shallow from deep contact.
        # Approach the same contact surface from either side, then back off.
        aim = np.maximum(0.08, a)
        # During closure, a tiny lateral opening can dominate the area root
        # while the center deeply overlaps. Estimate contour directions at
        # a virtual slightly open pose before solving for the real contact.
        near = smooth(1 - a / 50.0)
        relaxed = aim + near * 36.0
        u = solve_batch(q, d, self.ft, relaxed, lo, hi)
        band = np.maximum(0, 1 - ((np.arange(320) - 159.5) / 65.0) ** 2)
        desired = src + near[:, None] * band[None, :] * (36.0 / (0.25 * band.sum()))
        anchor = q + u[:, None, None] * d
        _, center = measure_batch(anchor, self.ft)
        # A deeply overlapped pose may have no opening anywhere in the
        # initial interval. Extend only those unreachable contact brackets.
        deep = (a < 1.0) & (u == 0.0) & (center.max(1) == 0.0)
        if deep.any():
            hi[deep] = 10.0
            u[deep] = solve_batch(q[deep], d[deep], self.ft, relaxed[deep], lo[deep], hi[deep])
            anchor[deep] = q[deep] + u[deep, None, None] * d[deep]
            center[deep] = measure_batch(anchor[deep], self.ft)[1]
        tr = (Rotation.from_rotvec(p[:, 100:]).as_matrix() - np.eye(3)).transpose(0, 2, 1)
        fields = []
        jac = []
        for direction in self.dirs:
            g = (direction @ self.shape).reshape(-1, 3)
            f = g + self.w * ((g - self.joint @ direction) @ tr)
            f = np.ascontiguousarray(f[:, :, :2])
            fields.append(f)
            _, probe = measure_batch(anchor + f * 0.25, self.ft)
            jac.append((probe - center) * 4.0)
        J = np.stack(jac, 1).astype(float)
        H = J @ J.transpose(0, 2, 1) * 0.25 + np.diag([2.8, 4.0, 3.0, 1.5])
        rhs = (J @ (desired - center)[:, :, None]) * 0.25
        # Keep the contour adjustment near the iso-area plane.
        area = J.sum(-1, keepdims=True) * 0.25
        H += 0.25 * (area @ area.transpose(0, 2, 1))
        coef = np.linalg.solve(H, rhs)[:, :, 0]
        coef[:, 0] -= 2.8 * near
        coef = np.minimum(np.maximum(coef, -2.5 - 1.5 * near[:, None]), 2.5)
        for j, f in enumerate(fields):
            anchor += coef[:, j, None, None] * f
        final = np.maximum(a, 0.55)
        u2 = solve_batch(anchor, d, self.ft, final, lo - u, hi - u)
        u = np.clip(u + u2 - 0.18 * smooth(1 - a / 0.55), lo, hi) * k
        coef *= k[:, None]
        if not np.isfinite(u).all():
            raise ArithmeticError("Non-finite aperture correction")
        new = p.copy()
        new[:, :100] += u[:, None] * self.co + coef @ self.dirs
        if diagnose:
            old, prior = measure_batch(q, self.ft)
            now, after = measure_batch(self.local(new)[0], self.ft)
            return new, dict(
                source=a,
                old=old,
                new=now,
                u=u,
                contour0=np.abs(prior - src).sum(1) * 0.25,
                contour1=np.abs(after - src).sum(1) * 0.25,
            )
        return new

    def __call__(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        if not w.ndim or w.shape[-1] != 51 or not np.isfinite(w).all():
            raise ValueError("Expected 51 finite input weights")
        flat = w.reshape(-1, 51).clip(0.0, 1.0)
        p = self.old(flat)
        for i in range(0, len(p), 512):
            s = slice(i, i + 512)
            p[s] = self.adjust(flat[s], p[s])
        return p.reshape(w.shape[:-1] + (103,))


# Geometry
NAMES = list(channels)

names = NAMES[:51]

extra = group("data/extra")
target = extra["target"]

ASSET = "data/geometry"

x, y, z = base.T

regions = dict(
    face=np.ones(len(x), bool),
    lip=(abs(x) < 25) & (y < -35) & (y > -54),
    eye=(abs(x) > 14) & (abs(x) < 48) & (y > 10) & (y < 32),
    brow=(abs(x) > 7) & (abs(x) < 49) & (y >= 32) & (y < 54),
    chin=y < -75,
)


def pad(p):
    p = np.asarray(p, dtype=float)
    if p.shape[-1] == 103:
        return p
    if p.shape[-1] != 53:
        raise ValueError("Expected 50/100 expression coefficients then jaw axis-angle.")
    out = np.zeros(p.shape[:-1] + (103,))
    out[..., :50] = p[..., :50]
    out[..., -3:] = p[..., -3:]
    return out


def arkit(w):
    return (w[..., :51] @ ad.reshape(51, -1)).reshape(*w.shape[:-1], len(v), 3)


def forward_mesh(w):
    return (w[..., :51] @ target.reshape(51, -1)).reshape(*w.shape[:-1], len(base), 3)


def rms(x, axis=-1):
    return np.sqrt(np.mean((x * x).sum(-1), axis=axis))


class Geometry:
    def __init__(self):
        d = group(ASSET)
        for k in ("shape", "pose", "offset", "joint", "jaw"):
            setattr(self, k, d[k])
        self.fm = ApertureMapping()
        self.X = self.shape.reshape(100, -1, 3)
        self.P = self.fm.old.params.copy()

    def flame(self, p):
        p = pad(p)
        flat = p.reshape(-1, 103)
        if len(flat) == 0:
            return np.empty(p.shape[:-1] + base.shape)
        rot = Rotation.from_rotvec(flat[:, 100:]).as_matrix() - np.eye(3)
        x = flat[:, :100]
        s = (x @ self.shape + rot.reshape(len(x), 9) @ self.pose).reshape(len(x), -1, 3)
        move = (self.offset + s - (x @ self.joint)[:, None, :]) @ rot.transpose(0, 2, 1)
        return (s + self.jaw * move).reshape(*p.shape[:-1], len(base), 3)

    def areaF(self, q):
        return robust_area(
            np.ascontiguousarray((q[:, self.fm.fi] + base[self.fm.fi])[:, :, :2]), self.fm.ft
        )

    def areaA(self, w):
        return robust_area(self.fm.source(w[:, :51]), self.fm.st)
