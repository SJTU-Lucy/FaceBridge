"""Eye and lip contact corrections."""

from functools import lru_cache

import numpy as np
from numba import njit, prange
from scipy.linalg import null_space

from .decoder import adjust_lips
from .geometry import (
    arkit,
    forward_mesh,
    measure,
    pad,
    regions,
    rms,
    robust_area,
    smooth,
    target,
)
from .kernels import NX, STEP, measure_batch, qp, solve_batch
from .rbf import base, skin_topology, source_topology, v


# Eye pose
@lru_cache(maxsize=1)
def rest():
    return (
        measure(v[None], source_topology, False)[0, 1:],
        measure(base[None], skin_topology, False)[0, 1:],
    )


def lid_a(w):
    return measure(arkit(w) + v, source_topology, False)[:, 1:] / rest()[0]


def lid_f(g, p):
    return measure(g.flame(p) + base, skin_topology, False)[:, 1:] / rest()[1]


# Eye grid
def sample(m, x, index, t, cap, gain=None):
    shift = np.zeros(len(x))
    ids = np.flatnonzero((t > 0.0) & (t < 1.0))
    for j in range(0, len(ids), 128):
        b = ids[j : j + 128]
        v = x[b].copy()
        v[:, index + 8] = t[b]
        eye = lid_a(v)[:, index]
        pose = m.transform(m.prior(v))
        pred = lid_f(m.g, pose)[:, index]
        gate = smooth((eye - 0.015) / 0.145) * smooth((0.95 - eye) / 0.23)
        if getattr(m, "preserve_pairs", False):
            other = np.delete(v[:, :51], index + 8, axis=1)
            gate *= smooth((other.sum(1) - other.max(1) - 0.002) / 0.068)
        step = (
            cap * np.tanh((pred - eye) / cap)
            if gain is None
            else np.clip((pred - eye) * gain, -cap, cap)
        )
        shift[b] = gate * step
    return t + shift


def map_blink(m, w, inverse=False, *, segments=6, gain=1.0):
    # A change in one eyelid can induce a small contralateral response.
    # Condition on the other side exactly as it was at that step.
    u = w.copy()
    cap = 0.425 / segments
    for i in (1, 0) if inverse else (0, 1):
        rows = np.flatnonzero((u[:, 8 + i] > 0.0) & (u[:, 8 + i] < 1.0))
        if not len(rows):
            continue
        x = u[rows]
        z = x[:, i + 8]
        if inverse:
            knot = np.rint(z * segments)
            t = knot / segments
            value = sample(m, x, i, t, cap, gain)
            neighbor = np.clip(knot + np.where(z > value, 1.0, -1.0), 0.0, segments) / segments
            v = sample(m, x, i, neighbor, cap, gain)
            fraction = (z - value) / (v - value)
            result = t + (neighbor - t) * fraction
        else:
            knot = np.floor(z * segments)
            t = knot / segments
            value = sample(m, x, i, t, cap, gain)
            v = sample(m, x, i, (knot + 1.0) / segments, cap, gain)
            result = value + (z - t) * segments * (v - value)
        u[rows, 8 + i] = result.clip(0.0, 1.0)
    return u


def project_eyes(m, w):
    hidden = map_blink(m, w)
    return adjust_lips(m.g, w, m.transform(m.prior(hidden)), m.co)


# Native lids
class NativeEye:
    preserve_pairs = True

    def __init__(self, b, d, full=False):
        self.g = b.g
        self.prior = (
            (b.g.fm if d == 100 else b.low) if full else (b.g.fm.old if d == 100 else b.low.base)
        )
        assert not b.g.fm.delta[8:10].any()

    @staticmethod
    def transform(x):
        return x


def align(b, w, d, inverse=False, *, n=4, k=None, full=None):
    if k is None:
        k = 0.92 if d == 50 else 0.86
    if full is None:
        full = d == 50
    model = NativeEye(b, d, full)
    out = np.asarray(w, float).copy()
    in_motion = ((out[:, 8:10] > 0.0) & (out[:, 8:10] < 1.0)).any(1)
    idx = np.flatnonzero(in_motion)
    for j in range(0, len(idx), 384):
        ids = idx[j : j + 384]
        out[ids, :51] = map_blink(model, out[ids, :51], inverse, segments=n, gain=k)
    return out


# Guard cost
def stats(g, w, p):
    q = g.flame(p) - forward_mesh(w)
    return np.column_stack([rms(q[:, regions[name]]) for name in ["face", "lip", "chin"]])


def distance(g, p, target):
    return abs(robust_area(g.fm.local(pad(p))[0], g.fm.ft)[0] - target)


def value(err, fields, base):
    # Outside the soft region reject the pose altogether. Within it use
    # physical error, plus the local cost of the change and any loss of gap.
    inc = fields - base
    bad = (inc > np.array([0.28, 1.12, 1.20])).any(1)
    e = err * err + 90.0 * np.maximum(err - 0.38, 0.0) ** 2
    score = e + (fields * fields) @ np.array([1.0, 0.38, 0.12])
    score += np.maximum(0.0, inc) ** 2 @ np.array([1.0, 1.0, 0.25])
    score[bad] = np.inf
    return score


def contour_root(g, w, start, candidate, goal):
    """Bracket nearby crossings with the frozen jaw, preserving the mesh budget."""
    from scipy.stats import qmc

    basis = np.pad(g.fm.dirs, ((0, 0), (0, 3)))
    reference = forward_mesh(w[None])[0]
    face = g.flame(candidate[None])[0]
    fields = g.flame(candidate + basis) - face
    a = np.concatenate((fields, (face - reference)[None]))
    blocks = []
    source = stats(g, w[None], start[None])
    for label in ("face", "lip", "chin"):
        pts = a[:, regions[label]].reshape(5, -1)
        blocks.append(pts @ pts.T / regions[label].sum())

    def measures(u):
        x = np.column_stack([u, np.ones(len(u))])
        return np.column_stack([np.sqrt(np.maximum(0.0, ((x @ M) * x).sum(1))) for M in blocks])

    q = g.fm.local(candidate[None])[0]
    delta = (g.fm.local(candidate + basis)[0] - q).reshape(4, -1)

    def measure(u):
        vals = []
        for part in np.array_split(u, max(1, (len(u) + 255) // 256)):
            actual = q + (part @ delta).reshape(-1, q.shape[1], 2)
            vals.append(robust_area(actual, g.fm.ft)[0])
        return np.concatenate(vals) - goal

    u = qmc.Sobol(4, seed=1915, scramble=True).random_base2(7) * 2.0 - 1.0
    rays = np.vstack([u / np.maximum(1.0e-6, np.linalg.norm(u, axis=1, keepdims=True)), np.eye(4)])
    steps = np.array([0.003, 0.01, 0.03, 0.08, 0.22, 0.45, 0.8, 1.3, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0])
    offsets = np.r_[-steps[::-1], 0.0, steps]
    sample = ((rays * [1.0, 0.65, 0.22, 0.48])[:, None] * offsets[:, None]).reshape(-1, 4)
    v = measure(sample)
    lines = v.reshape(len(rays), -1)
    i, j = np.where(lines[:, 1:] * lines[:, :-1] <= 0.0)
    if not len(i):
        return candidate
    indexes = i * len(offsets) + j
    left = sample[indexes].copy()
    right = sample[indexes + 1].copy()
    x = v[indexes]
    y = v[indexes + 1]
    for _ in range(16):
        t = (-x / (y - x + 1.0e-16)).clip(0.14, 0.86)
        mid = left + t[:, None] * (right - left)
        m = measure(mid)
        use = (x * m) > 0.0
        left[use] = mid[use]
        right[~use] = mid[~use]
        x[use] = m[use]
        y[~use] = m[~use]
    proposals = np.vstack([np.zeros((1, 4)), left, right])
    score = value(abs(measure(proposals)), measures(proposals), source)
    return candidate + proposals[int(score.argmin())] @ basis


def replacement(g, w, goal):
    """Constrained solve from the ordinary pose, before any aperture shift."""

    anchor = np.round(w, 4)
    pose = g.fm(anchor)
    area, h = g.areaA(anchor)
    original = g.fm.old(anchor)
    exact = g.fm.old(w)
    out = []
    for i, x in enumerate(anchor):
        z = residual(g, x, pose[i], area[i], h[i], (0.26, 0.95, 1.15))
        if x[22:49].sum() > 0.55 and (area[i] > 25.0 or distance(g, z[None], area[i])[0] > 0.60):
            z = contour_root(g, x, pose[i], z, area[i])
        out.append(exact[i] + (z - original[i]))
    y = np.asarray(out)
    q, d = g.fm.local(y)
    # Refine only the final fraction left over by the rounded auxiliary solve.
    for j in range(2):
        vals = robust_area(np.vstack([q, q + 0.0025 * d, q - 0.0025 * d]), g.fm.ft)[0].reshape(
            3, -1
        )
        slope = (vals[1] - vals[2]) / 0.005
        u = ((goal - vals[0]) * slope / (slope * slope + 0.16)).clip(-0.023, 0.023)
        test = robust_area(q + u[:, None, None] * d, g.fm.ft)[0]
        k = np.flatnonzero(abs(test - goal) < abs(vals[0] - goal))
        y[k, :100] += u[k, None] * g.fm.co
        q[k] += u[k, None, None] * d[k]
    return y


def choose(g, red, w, goal, old, proposed, strength, secondary=True):
    if len(w) > 64:
        return np.vstack(
            [
                choose(
                    g,
                    red,
                    w[i : i + 64],
                    goal[i : i + 64],
                    old[i : i + 64],
                    proposed[i : i + 64],
                    strength[i : i + 64],
                    secondary,
                )
                for i in range(0, len(w), 64)
            ]
        )
    src = stats(g, w, old)
    dst = stats(g, w, proposed)
    err = distance(g, proposed, goal)
    score = value(err, dst, src)
    # Large changes can jump between the two lip folds even when they hit
    # the desired area exactly. Look for the closest 3-D alternative.
    suspect = ((dst - src) > [0.185, 0.52, 0.86]).any(1) | (err > 1.0)
    out = proposed.copy()
    if red is None:
        k = np.flatnonzero(suspect & (strength > 0.999))
        if len(k):
            alt = replacement(g, w[k], goal[k])
            val = value(distance(g, alt, goal[k]), stats(g, w[k], alt), src[k])
            take = val < score[k]
            out[k[take]] = alt[take]
            score[k[take]] = val[take]
    elif secondary:
        start = distance(g, old, goal)
        k = np.flatnonzero(
            suspect & (strength == 1.0) & (w[:, 22:49].sum(1) > 0.25) & (start > 1.0)
        )
        if len(k):
            alt = correct(red, w[k], old[k], wide=True)
            val = value(distance(g, alt, goal[k]), stats(g, w[k], alt), src[k])
            take = val < score[k]
            out[k[take]] = alt[take]
            score[k[take]] = val[take]
    rejected = ~np.isfinite(score)
    out[rejected] = old[rejected]
    return out


# Contact paths
@lru_cache(maxsize=1)
def palette():
    from scipy.stats import qmc

    grid = qmc.Sobol(3, seed=18313, scramble=True).random_base2(7) * 2.0 - 1.0
    regular = (
        np.array(np.meshgrid([-6.0, -3.0, 0.0, 3.0, 6.0], [-3.0, 0.0, 3.0], [-1.5, 0.0, 1.5]))
        .reshape(3, -1)
        .T
    )
    return np.vstack(
        [
            regular,
            grid[:64] * [3.0, 2.0, 0.95],
            grid * [11.0, 8.0, 3.2],
            grid[::2] * [18.0, 13.0, 6.0],
        ]
    )


def offsets(g, red):
    if red is None:
        basis = np.pad(g.fm.dirs, ((0, 0), (0, 3)))
        return palette() @ basis[:3], basis[3]

    return patterns(red)[1], red.co


def roots(g, red, w, source=None):
    vec, co = offsets(g, red)
    initial = (g.fm.old if red is None else red.base)(w[None])[0]
    x = initial + vec
    q = g.fm.local(pad(x))[0]
    d = g.fm.local(pad(x[:1] + co))[0] - q[:1]
    target = float(g.areaA(w[None])[0][0]) if source is None else source
    dr = np.broadcast_to(d, q.shape).copy()
    span = np.full(len(q), 24.0)
    u = solve_batch(q, dr, g.fm.ft, np.full(len(q), target), -span, span)
    err, profile = robust_area(q + u[:, None, None] * d, g.fm.ft)
    return x + u[:, None] * co, abs(err - target), profile


def candidates(g, red, w, old, start, max_count=32):
    """Always keep the pre-existing feasible point, even without a new root."""
    goal, profile = g.areaA(w[None])
    ref = forward_mesh(w[None])
    errors = g.flame(np.vstack([old, start])) - ref
    idx = (regions["face"], regions["lip"], regions["chin"])
    limits = np.array([rms(errors[:1, k])[0] for k in idx]) + np.array([0.277, 1.11, 1.19])
    allposes, gap, profiles = roots(g, red, w, goal[0])
    oldgap = abs(g.areaF(errors + ref)[0] - goal[0])
    keep = np.flatnonzero(gap <= min(0.47, oldgap[0] + 0.001))
    if not len(keep):
        return start[None]
    cloud = allposes[keep]
    costs = []
    for j in range(0, len(cloud), 72):
        part = g.flame(cloud[j : j + 72]) - ref
        costs.append(np.column_stack([rms(part[:, k]) for k in idx]))
    distance = np.vstack(costs)
    width = np.sum(abs(profiles[keep] - profile), axis=1) * 0.25
    value = distance**2 @ np.array([1.0, 0.40, 0.11]) + 0.00011 * width**2 + 0.14 * gap[keep] ** 2
    passed = np.flatnonzero((distance < limits).all(1))
    if not len(passed):
        return start[None]
    best = passed[np.argsort(value[passed])]
    # Preserve distinct nearby basins. A sequence of poses can stay within
    # a single basin even where individual frame costs cross.
    sample = cloud[best]
    if len(sample) > max_count:
        points = g.flame(sample[: max_count * 3])[:, regions["lip"]].reshape(
            min(len(sample), max_count * 3), -1
        )
        points /= np.sqrt(regions["lip"].sum())
        dst = (points * points).sum(1)
        gram = np.maximum(0.0, dst[:, None] + dst[None, :] - 2.0 * points @ points.T)
        ids = [0]
        for _ in range(max_count - 1):
            current = gram[ids].min(0)
            current[ids] = -1.0
            rank = current / (0.30 + np.maximum(0.0, value[best[: len(current)]] - value[best[0]]))
            ids.append(int(rank.argmax()))
        sample = sample[ids]
    return np.vstack([start, sample])


def classify(g, red, w, old, z):
    k = np.flatnonzero((z != old).any(1))
    if not len(k):
        return k
    k = k[(activity(w[k]) >= 1.0) & (w[k, 22:49].sum(1) > 0.3)]
    if not len(k):
        return k
    parts = [k[i : i + 320] for i in range(0, len(k), 320)]
    a = np.concatenate([g.areaA(w[i])[0] for i in parts])
    before = np.concatenate([robust_area(g.fm.local(pad(old[i]))[0], g.fm.ft)[0] for i in parts])
    change = abs(before - a)
    return k[(change > 0.58) & (a > 12.0)]


def links(w):
    # A high-speed jump between unrelated stress frames is not a trajectory.
    return np.linalg.norm(np.diff(w[:, :51], axis=0), axis=1) < 0.42


def select(g, w, samples, weight):
    """Shortest path through a finite collection of candidate meshes."""
    roi = regions["lip"]

    def describe(t):
        p = samples[t]
        mesh = g.flame(p) - forward_mesh(w[t : t + 1])
        face = mesh.reshape(len(p), -1) / np.sqrt(mesh.shape[1])
        lips = mesh[:, roi].reshape(len(p), -1) / np.sqrt(roi.sum())
        flat = np.column_stack([face, lips * 0.625])
        cost = (flat**2).sum(1)
        return flat, cost

    previous, energy = describe(0)
    world = [None]
    for t in range(1, len(w)):
        current, local = describe(t)
        motion = (previous * previous).sum(1)[:, None] + local[None, :] - 2.0 * previous @ current.T
        transition = energy[:, None] + weight * np.maximum(0.0, motion)
        world.append(transition.argmin(0))
        energy = local + transition.min(0)
        energy -= energy.min()
        previous = current
    path = [int(energy.argmin())]
    for back in reversed(world[1:]):
        path.append(int(back[path[-1]]))
    return np.stack([f[k] for f, k in zip(samples, reversed(path))])


def sequence(g, red, w, old, z, weight=15.0, cache=None, *, stable=False, temporal=True):
    if len(w) < 3 and not stable:
        return z
    ephemeral = cache is None
    if ephemeral:
        cache = {}
    active = classify(g, red, w, old, z)
    if not len(active):
        return z
    out = z.copy()
    connected = links(w) if temporal else np.zeros(len(w) - 1, bool)
    for run in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
        if not len(run):
            continue
        breaks = np.flatnonzero(~connected[run[0] : run[-1]]) + 1
        for ids in np.split(run, breaks):
            a, b = int(ids[0]), int(ids[-1]) + 1
            lo = a - int(a > 0 and connected[a - 1])
            hi = b + int(b < len(w) and connected[b - 1])
            if hi - lo < 3 and not stable:
                continue
            choices = []
            for i in range(lo, hi):
                if i < a or i >= b:
                    choices.append(z[i : i + 1])
                else:
                    key = w[i, :51].tobytes()
                    if key not in cache:
                        cache[key] = candidates(g, red, w[i, :51], old[i], z[i])
                    option = cache[key]
                    if stable and len(option) > 1:
                        option = option[1:]
                    choices.append(option)
            out[lo:hi] = select(g, w[lo:hi, :51], choices, weight)
            if ephemeral and len(cache) > 512:
                cache.clear()
    return out


# Contact guard
def activity(w):
    # Protect any individual action and any rig restricted to two controls.
    # Exclude the tongue, which has no surface on the input skin template.
    active = np.sort(w[:, :51], axis=1)[:, :-2].sum(1)
    return smooth((active - 0.02) / 0.12) * smooth(w[:, 22:49].sum(1) / 0.007)


def reduce_gap(red, w, y, a, b):
    """One local scalar solve also covers quiet speech at tiny weights.

    Use the precise same direction that is eliminated by ReducedSurface.
    This leaves all independent coordinates and jaw rotations invariant.
    """
    from .decoder import ramp

    g = red.g
    shift = red.co + ramp(w)[:, None] * red.correction
    q = g.fm.local(pad(y))[0]
    d = g.fm.local(pad(y + shift))[0] - q
    s = np.full(len(w), 24.0)
    u = solve_batch(q, d, g.fm.ft, np.maximum(0.2, a), -s, s)
    u = (u - 0.16 * smooth(1.0 - a / 0.20)) * smooth((abs(a - b) - 0.50) / 0.40)
    u *= activity(w)
    after = measure_batch(q + u[:, None, None] * d, g.fm.ft)[0]
    use = abs(after - a) < abs(b - a)
    out = y.copy()
    out[use] += u[use, None] * shift[use]
    return out


def apply(g, red, w, p, *, secondary=True):
    if len(w) > 320:
        return np.vstack(
            [
                apply(g, red, w[i : i + 320], p[i : i + 320], secondary=secondary)
                for i in range(0, len(w), 320)
            ]
        )
    a = activity(w)
    if not a.any():
        return p
    goal = g.areaA(w)[0]
    measured = measure_batch(g.fm.local(pad(p))[0], g.fm.ft)[0]
    j = np.flatnonzero((a > 0.0) & (abs(goal - measured) > 0.5))
    if not len(j):
        return p
    x = w[j, :51]
    out = p.copy()
    if red is None:
        full = stabilize(g, x, p[j])
        out[j] += a[j, None] * (full - p[j])
    else:
        out[j] = reduce_gap(red, x, p[j], goal[j], measured[j])

    out[j] = choose(g, red, x, goal[j], p[j], out[j], a[j], secondary)
    err = abs(measure_batch(g.fm.local(pad(out[j]))[0], g.fm.ft)[0] - goal[j])
    bad = j[err >= abs(measured[j] - goal[j])]
    out[bad] = p[bad]
    return out


def project(g, red, w, p, *, temporal=True):
    """Apply frame constraints, then compare actual trajectories on folded lips."""
    if red is None:
        return select_path(g, w, p, temporal=temporal)
    corrected = apply(g, red, w, p)
    if corrected is p or not temporal or np.array_equal(corrected, p):
        return corrected

    return sequence(g, red, w, p, corrected, 4.0)


# Fold paths
@lru_cache(maxsize=8)
def rays(level=8):
    from scipy.special import ndtri
    from scipy.stats import qmc

    grid = qmc.Sobol(4, seed=43211, scramble=True).random_base2(level - 1)
    v = np.vstack([np.eye(4), ndtri(grid.clip(1.0e-7, 1.0 - 1.0e-7))])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.vstack([v, -v])


def projected(g, w, start):
    basis = np.pad(g.fm.dirs, ((0, 0), (0, 3)))
    x = g.flame(start[None])[0]
    field = g.flame(start + basis) - x
    target = forward_mesh(w[None])[0]
    delta = x - target
    gram = []
    stack = []
    for key, k in [("face", 1.0), ("lip", 0.39), ("chin", 0.08)]:
        roi = regions[key]
        part = np.concatenate([field[:, roi], delta[None, roi]]).reshape(5, -1) / np.sqrt(roi.sum())
        gram.append(part @ part.T)
        stack.append(part * np.sqrt(k))
    combined = np.column_stack(stack)
    R = combined @ combined.T
    L = np.linalg.cholesky(R[:4, :4])
    center = np.linalg.solve(R[:4, :4], -R[:4, 4])
    return basis, x, field, np.stack(gram), combined, L, center


def intervals(gram, center, vectors, limits=(0.27, 1.09, 1.17)):
    # x + tv lies in the mesh budget iff at²+2bt+c <= 0.
    q = np.r_[center, 1.0]
    vec = np.pad(vectors, ((0, 0), (0, 1)))
    low = np.zeros(len(vec))
    high = np.full(len(vec), np.inf)
    for X, lim in zip(gram, limits):
        terms = vec @ X
        a = np.maximum((terms * vec).sum(1), 1.0e-15)
        b = terms @ q
        c = q @ X @ q - (np.sqrt(X[-1, -1]) + lim) ** 2
        d = b * b - a * c
        h = np.sqrt(np.maximum(0.0, d))
        low = np.maximum(low, (-b - h) / a)
        high = np.minimum(high, np.where(d > 0.0, (-b + h) / a, -1.0))
    return low, high


def crossings(g, xy, D, center, vectors, lo, hi, target, n=12):
    def measure(z):
        table = []
        for j in range(0, len(z), 256):
            part = z[j : j + 256]
            values = xy + (part @ D).reshape(len(part), -1, 2)
            table.append(robust_area(values, g.fm.ft)[0])
        return np.concatenate(table) - target

    grid = np.linspace(0.0, 1.0, n + 1) ** 1.35
    h = lo[:, None] + (hi - lo)[:, None] * grid
    z = center + h[:, :, None] * vectors[:, None]
    f = measure(z.reshape(-1, 4)).reshape(h.shape)
    left, right = np.where(f[:, 1:] * f[:, :-1] <= 0.0)
    if not len(left):
        return np.empty((0, 4)), np.empty(0), np.empty(0)
    # Each crossing is a candidate, even on rays with several lip folds.
    left_values = h[left, right]
    r = h[left, right + 1]
    a = f[left, right]
    b = f[left, right + 1]
    rays = vectors[left]
    initial = np.minimum(abs(a), abs(b))
    for i in range(17):
        keep = np.flatnonzero(np.minimum(abs(a), abs(b)) > 0.00015)
        if not len(keep):
            break
        t = (-a[keep] / (b[keep] - a[keep] + 1.0e-14)).clip(0.12, 0.88)
        x = left_values[keep] + t * (r[keep] - left_values[keep])
        value = measure(center + x[:, None] * rays[keep])
        same = (value * a[keep]) > 0.0
        ml = keep[same]
        mr = keep[~same]
        left_values[ml] = x[same]
        a[ml] = value[same]
        r[mr] = x[~same]
        b[mr] = value[~same]
    h = np.where(abs(a) < abs(b), left_values, r)
    err = np.minimum(abs(a), abs(b))
    return center + h[:, None] * rays, err, initial


def generate(g, w, old, goal, level=8, n=12):
    basis, x, field, gram, stack, L, center = projected(g, w, old)
    vectors = rays(level) @ np.linalg.inv(L)
    lo, hi = intervals(gram, center, vectors)
    ok = hi > lo + 0.0001
    xy = (x + base)[g.fm.fi, :2]
    D = field[:, g.fm.fi, :2].reshape(4, -1)
    if not ok.any():
        return np.empty((0, 4)), stack
    z, err, margin = crossings(g, xy, D, center, vectors[ok], lo[ok], hi[ok], goal, n)
    # A change in occlusion topology may jump past the target. Never
    # treat a sign change alone as a root. Re-evaluate the stored pose
    # and check that a small displacement on either side remains stable.
    valid = (err < 0.002) & (np.max(abs(z), 1) < 60.0)
    ids = np.flatnonzero(valid)
    if len(ids):
        stored = (old + z[ids] @ basis).astype("f").astype(float)
        gap = robust_area(g.fm.local(stored)[0], g.fm.ft)[0]
        stable = abs(gap - goal) < 0.01
        for factor in (1.0 - 2.0e-5, 1.0 + 2.0e-5):
            x1 = center + (z[ids] - center) * factor
            side = xy + (x1 @ D).reshape(len(ids), -1, 2)
            stable &= abs(robust_area(side, g.fm.ft)[0] - goal) < 0.10
        valid[ids] = stable
    if (valid & (margin > 0.09)).sum() >= 4:
        valid &= margin > 0.09
    return z[valid], stack


def in_scope(g, w, p):
    keep = np.flatnonzero((activity(w) >= 1.0) & (w[:, 22:49].sum(1) > 0.30))
    out = np.zeros(len(w), bool)
    goal = np.zeros(len(w))
    for i in range(0, len(keep), 256):
        j = keep[i : i + 256]
        goal[j] = g.areaA(w[j])[0]
        initial = robust_area(g.fm.local(p[j])[0], g.fm.ft)[0]
        out[j] = (goal[j] > 12.0) & (abs(goal[j] - initial) > 0.58)
    return out, goal


def choose_path(cloud, local, adjacent, weight):
    cost = local[0].copy()
    back = []
    x = np.column_stack([cloud[0], np.ones(len(cloud[0]))])
    for i in range(1, len(local)):
        y = np.column_stack([cloud[i], np.ones(len(cloud[i]))])
        drift = local[i - 1][:, None] + local[i][None, :] - 2.0 * (x @ adjacent[i - 1]) @ y.T
        v = cost[:, None] + weight * np.maximum(0.0, drift)
        back.append(v.argmin(0))
        cost = v.min(0) + local[i]
        cost -= cost.min()
        x = y
    path = [int(cost.argmin())]
    for row in reversed(back):
        path.append(int(row[path[-1]]))
    return np.array(path[::-1])


def select_path(g, w, p, *, temporal, weight=10.0):
    """Choose feasible roots in mesh space, keeping memory linear in take length."""

    active, goal = in_scope(g, w, p)
    if not active.any():
        return apply(g, None, w, p)
    options = {}
    lookup = {}
    for j in np.flatnonzero(active):
        key = w[j].tobytes()
        if key not in lookup:
            cloud = generate(g, w[j], p[j], goal[j])[0]
            if len(lookup) >= 512:
                lookup.clear()
            lookup[key] = cloud
        if len(lookup[key]):
            options[j] = lookup[key]
        else:
            active[j] = False
    out = p.copy()
    others = np.flatnonzero(~active)
    if len(others):
        candidate = apply(g, None, w[others], p[others])
        if np.any(candidate != p[others]):
            candidate = sequence(
                g, None, w[others], p[others], candidate, stable=True, temporal=False
            )
        out[others] = candidate
    if not options:
        return out
    basis = np.pad(g.fm.dirs, ((0, 0), (0, 3)))
    inverse = np.linalg.pinv(basis)
    connected = links(w) if temporal else np.zeros(len(w) - 1, bool)
    active_i = np.flatnonzero(active)
    breaks = (np.diff(active_i) > 1) | (~connected[active_i[:-1]])
    for ids in np.split(active_i, np.flatnonzero(breaks) + 1):
        a, b = int(ids[0]), int(ids[-1]) + 1
        lo = a - int(a > 0 and connected[a - 1])
        hi = b + int(b < len(w) and connected[b - 1])
        cloud = []
        local = []
        edges = []
        prev = None
        for i in range(lo, hi):
            stack = projected(g, w[i], p[i])[-3]
            v = options[i] if i in options else (out[i : i + 1] - p[i]) @ inverse
            x = np.column_stack([v, np.ones(len(v))])
            local.append((x * (x @ (stack @ stack.T))).sum(1))
            if prev is not None:
                edges.append(prev @ stack.T)
            prev = stack
            cloud.append(v)
        path = choose_path(cloud, local, edges, weight)
        for i in range(a, b):
            out[i] += cloud[i - lo][path[i - lo]] @ basis
    return out


# Extra lip
@lru_cache(maxsize=1)
def table():
    from scipy.stats import qmc

    samples = qmc.Sobol(4, seed=9124, scramble=True).random_base2(9) * 2.0 - 1.0
    step = np.zeros((45, 4))
    step[:, 3] = np.linspace(-22, 22, 45)
    return np.vstack(
        [step, samples * np.array([11.0, 8.0, 3.0, 9.0]), samples[::3] * [5.0, 4.0, 1.3, 4.0]]
    )


def residual(g, w, p, goal, profile, margins=(0.18, 0.45, 0.95)):
    desired = forward_mesh(w[None])[0]
    original = g.flame(p[None])[0]
    # LBS is affine in expression at a fixed jaw rotation.
    directions = np.pad(g.fm.dirs, ((0, 0), (0, 3)))
    basis = g.flame(p + directions) - original
    lip = regions["lip"]
    chin = regions["chin"]
    stack = np.concatenate([basis, (original - desired)[None]])

    def metric(roi):
        gram = stack[:, roi].reshape(5, -1)
        return gram @ gram.T / np.sum(roi)

    face = metric(regions["face"])
    local = metric(lip)
    jaw = metric(chin)
    gram = face + 0.48 * local + 0.06 * jaw
    # Learn a central pose directly on the specified mesh target, not an
    # amplitude that assumes more positive always means more open.
    reg = np.diag(np.array([0.001, 0.001, 0.015, 0.003]) ** 2)
    mid = np.linalg.solve(gram[:4, :4] + reg, -gram[:4, 4])
    limit = np.array([22.0, 18.0, 7.0, 27.0])
    mid = mid.clip(-limit, limit)
    q = np.ascontiguousarray((original + base)[g.fm.fi, :2])
    fields = basis[:, g.fm.fi, :2].reshape(4, -1)

    def sample(u):
        x = (u @ fields).reshape(-1, len(q), 2) + q
        a, h = robust_area(x, g.fm.ft)
        return a, h.astype(float)

    def value(u, a, h):
        u1 = np.column_stack([u, np.ones(len(u))])

        def norms(R):
            return np.sqrt(np.maximum(0.0, ((u1 @ R) * u1).sum(1)))

        err = abs(a - goal)
        f = norms(face)
        local_norm = norms(local)
        c = norms(jaw)
        diff = abs(h - profile).sum(1) * 0.25
        cost = (
            np.maximum(err - 0.1, 0.0) ** 2
            + 0.07 * err**2
            + 0.62 * local_norm**2
            + 1.25 * f**2
            + 0.09 * c**2
            + 0.0006 * diff**2
            + 0.004 * np.sum((u[:, :2]) ** 2, axis=1)
        )
        # Reject fits that trade a folded or overextended lip for area alone.
        cost[
            (f > np.sqrt(face[4, 4]) + margins[0])
            | (local_norm > np.sqrt(local[4, 4]) + margins[1])
            | (c > np.sqrt(jaw[4, 4]) + margins[2])
        ] = np.inf
        return cost

    seeds = np.vstack([np.zeros(4), mid, table(), mid + table()]).clip(-limit, limit)
    area, h = sample(seeds)
    scores = value(seeds, area, h)
    keep = np.argsort(scores)[:14]
    chosen = int(keep[0])
    solution = seeds[chosen]
    score = scores[chosen]
    err = abs(area[chosen] - goal)
    u = seeds[keep]
    solve = gram[:4, :4] + np.diag([0.005, 0.008, 0.05, 0.008])
    for step in range(11):
        e = np.eye(4) * np.maximum(
            [0.006, 0.006, 0.0015, 0.002], np.array([0.24, 0.24, 0.035, 0.07]) * (0.65**step)
        )
        n = len(u)
        plus = u[:, None, :] + e[None]
        minus = u[:, None, :] - e[None]
        a, h = sample(np.vstack([u, plus.reshape(-1, 4), minus.reshape(-1, 4)]))
        A = a[n:].reshape(2, n, 4)
        H = h[n:].reshape(2, n, 4, -1)
        slope = (A[0] - A[1]) / (2 * np.diag(e))
        J = (H[0] - H[1]) / (2 * np.diag(e)[None, :, None])
        jac = J * 0.03
        L = jac @ jac.transpose(0, 2, 1) + solve
        R = -((u @ gram[:4, :4]) + gram[4, :4]) + (
            0.03 * jac @ (profile - h[:n])[:, :, None]
        ).reshape(n, 4)
        alpha = min(20.0, 0.06 * 2.5**step)
        L += alpha * slope[:, :, None] * slope[:, None, :]
        R += alpha * (goal - a[:n])[:, None] * slope
        delta = np.linalg.solve(L, R[:, :, None])[:, :, 0]
        choices = np.r_[0.0, 0.10, 0.25, 0.50, 0.72, 0.90, 0.98, 1.0, 1.02, 1.15, 1.5]
        trial = np.clip(u[:, None] + delta[:, None] * choices[:, None], -limit, limit).reshape(
            -1, 4
        )
        aa, hh = sample(trial)
        test = value(trial, aa, hh)
        best = np.argmin(test)
        if test[best] < score and abs(aa[best] - goal) < err:
            solution = trial[best]
            score = test[best]
            err = abs(aa[best] - goal)
        cost = (
            alpha * (aa - goal) ** 2
            + np.sum((hh - profile) ** 2, axis=1) * 0.0009
            + np.sum(trial * (trial @ gram[:4, :4] + 2 * gram[4, :4]), axis=1)
        )
        cost[~np.isfinite(test)] = np.inf
        pick = cost.reshape(n, -1).argmin(1) + np.arange(n) * len(choices)
        u = trial[pick]
    # The best basin often lies on a contour transition. Re-bracket it
    # along both signs of all axes. Refuse a small area improvement when
    # the actual mesh or contour would have to move appreciably.
    base_score = score
    best = solution.copy()
    if err > 0.015:
        axes = np.eye(4) * [1.0, 1.0, 0.25, 0.40]
        for it in range(6):
            if err < 0.007:
                break
            size = min(2.0, max(0.01, err * 0.2))
            offsets = (
                size * np.r_[-1.0, -0.5, -0.22, -0.09, -0.025, 0.0, 0.025, 0.09, 0.22, 0.5, 1.0]
            )
            tests = (best + axes[:, None] * offsets[:, None]).reshape(-1, 4).clip(-limit, limit)
            a, h = sample(tests)
            dist = a.reshape(4, -1) - goal
            i, j = np.where(dist[:, :-1] * dist[:, 1:] <= 0.0)
            if len(i):
                k = i * len(offsets) + j
                r = (goal - a[k]) / (a[k + 1] - a[k] + 1.0e-12)
                trial = tests[k] + (tests[k + 1] - tests[k]) * r[:, None]
                tests = np.vstack([tests, trial.clip(-limit, limit)])
                a, h = sample(tests)
            score0 = value(tests, a, h)
            merit = abs(a - goal) ** 2 + 0.0002 * score0
            merit[(score0 > base_score + 0.035) | (abs(a - goal) >= err)] = np.inf
            j = np.argmin(merit)
            if not np.isfinite(merit[j]):
                break
            best = tests[j]
            err = abs(a[j] - goal)
        solution = best
    if err >= abs(area[0] - goal):
        return p
    return p + solution @ directions


def refine(g, w, p):
    p = p.copy()
    a, h = g.areaA(w)
    face = g.fm.local(p)[0]
    old = robust_area(face, g.fm.ft)[0]
    idx = np.flatnonzero((abs(a - old) > 1.0) & (w[:, 22:49].sum(1) > 0.08))
    if not len(idx):
        return p
    # Stabilize the discrete basin choice against float32 file roundoff.
    # Only the auxiliary search is quantized. The entire base response
    # (including the jaw and the input weights) keeps original precision.

    x = w[idx, :51]
    center = np.round(x, 4)
    anchor = single(g, center, g.fm(center))
    area, prof = g.areaA(center)
    pre = g.fm.old(x)
    original = g.fm.old(center)
    for j, i in enumerate(idx):
        z = residual(g, center[j], anchor[j], area[j], prof[j])
        y = pre[j] + (z - original[j])
        # One safeguarded local secant corrects for the small difference
        # between the coarse reference and the requested visible surface.
        xy, d = g.fm.local(y[None])
        probe = np.r_[0.0, -0.0025, 0.0025]
        aa = robust_area(xy + d * probe[:, None, None], g.fm.ft)[0]
        slope = (aa[2] - aa[1]) / 0.005
        u = (a[i] - aa[0]) * slope / (slope * slope + 0.16)
        u = float(np.clip(u, -0.018, 0.018))
        corrected = robust_area(xy + u * d, g.fm.ft)[0][0]
        if abs(corrected - a[i]) < abs(aa[0] - a[i]):
            y[:100] += u * g.fm.co
            aa[0] = corrected
        if abs(aa[0] - a[i]) < abs(old[i] - a[i]):
            p[i] = y
    return p


# Seam
def protected(n, x, q, goal, src, original, low):
    """Refit opening muscles on two poses and compare their actual decoded skin.

    Only oral muscles can be edited. Eyelids, gaze and forehead remain fixed.
    A zero speech pose is a valid competitor, with lateral jaw kept in place.
    """

    from .decoder import Reduced

    if not hasattr(n, "seam_cache"):
        n.seam_cache = {}
    if low not in n.seam_cache:
        dec = Reduced(n.g, frozen=True) if low else n.g.fm
        n.seam_cache[low] = Quiet(n.g, dec if low else None), dec
    prior, decode = n.seam_cache[low]
    g = n.g
    signal = rms(q)

    def loss(val):
        proj = rms(forward_mesh(val) - q)
        loop = rms(g.flame(decode(val)) - q)
        area = g.areaA(val)[0]
        overflow = np.maximum(area - 4.68, 0.0)
        return (
            proj**2
            + loop**2
            + (0.004 * (area - goal)) ** 2
            + 16.0 * (np.maximum(0.0, proj - signal) ** 2 + np.maximum(0.0, loop - signal) ** 2)
            + 0.5 * overflow * overflow
            + 0.00016 * (val[:, 22:49] ** 2).sum(1)
        )

    best = original.copy()
    score = loss(best)

    def propose(trial):
        a = g.areaA(trial)[0]
        repair = np.flatnonzero(a > 4.59)
        if len(repair):
            trial[repair] = n.area_match(trial[repair], goal[repair], np.ones(len(repair)))
        val = loss(trial)
        use = val < score
        best[use] = trial[use]
        score[use] = val[use]

    mute = x.copy()
    mute[:, [24, *range(26, 49)]] = 0.0
    propose(mute.copy())
    mid = x * 0.52 + mute * 0.48
    propose(mid)
    rhs = q.reshape(len(q), -1) @ prior.J.T
    bins = np.arange(51)
    oral = (bins >= 26) & (bins < 49) | (bins == 24)
    for rich in (False, True):
        free = oral[None, :] & ((x > 0.00002) | (bins == 26) | rich)
        # Jaw is free only where it is already moving.
        free[:, 24] &= x[:, 24] > 0.00002
        current = x.copy()
        ridge = 0.088 if rich else 0.022
        r = rhs + ridge * x
        h = prior.H + ridge * np.eye(51)
        lo = np.where(free, 0.0, x)
        hi = np.where(free, np.minimum(1.0, x + 0.14), x)
        for _ in range(2):
            a, jac = grads(g.fm.source(current), g.fm.st)
            J = (jac @ g.fm.delta.T).sum(1) / 4.0
            d = goal - a.sum(1) * 0.25
            H = h[None] + 0.00042 * J[:, :, None] * J[:, None, :]
            v = r - current @ h + 0.00042 * d[:, None] * J
            current = current + box_step(H, v, lo - current, hi - current)
            current = np.clip(current, 0.0, 1.0)
        propose(current)
    return best


def guard(n, w, q, area, indices=None, *, mode=1, low=False):
    if indices is None:
        indices = np.arange(len(w))
    if not len(indices):
        return w
    x = w[indices]
    src = area[indices]
    current = n.g.areaA(x)[0]
    seam = float(n.g.areaA(np.zeros((1, 51)))[0][0])
    # Ignore the small seam caused by the ARKit rest geometry. For
    # expressionless input solving to zero would activate mouthClose.
    active = x[:, 22:49].sum(1)
    motion = rms(q[indices][:, regions["lip"]])
    amount = smooth(motion / 1.1)
    if mode == 2:
        amount = smooth(motion / 0.6)
    if mode == 3:
        amount = smooth((motion - 0.38) / 0.8)
    if mode in (4, 5):
        amount = smooth((motion - 0.56) / 0.75)
    goal = np.maximum(src, seam * (1.0 - amount))
    over = (current > np.maximum(src + 0.18, seam + 0.12)) & (active > 1.0e-6)
    if mode > 1:
        over |= (current > goal + 0.18) & (active > 0.03) & (motion > 0.6)
    under = (current < src - 0.25) & (src > 1.0)
    use = np.flatnonzero((over | under) & (abs(current - src) > 1.0))
    if not len(use):
        return w
    alt = n.area_match(x[use], goal[use], np.ones(len(use)))
    if mode >= 5:
        z = np.flatnonzero((src[use] < 4.48) & (motion[use] < 1.42))
        if len(z):
            j = use[z]
            alt[z] = protected(n, x[j], q[indices[j]], goal[j], src[j], alt[z], low)
    improved = abs(n.g.areaA(alt)[0] - src[use]) < abs(current[use] - src[use])
    after = w.copy()
    after[indices[use[improved]]] = alt[improved]
    return after


# Weak
class Quiet:
    def __init__(self, g, red=None):
        self.g = g
        # Exact derivative at rest, including pose blendshapes and jaw skinning.
        self.L = (g.flame((g.P if red is None else red.P) * 1.0e-6) * 1.0e6).reshape(51, -1)
        D = target.reshape(51, -1)
        w = 1.0 + 0.10 * regions["lip"] + 0.14 * regions["eye"]
        w = np.repeat(w / w.sum(), 3)
        self.J = (D + self.L) * w
        self.H = (D * w) @ D.T + (self.L * w) @ self.L.T
        idx = np.r_[26:49]
        primary = np.setdiff1d(np.arange(51), np.r_[24, idx])
        self.keep = [np.r_[primary, one] for one in idx]
        self.upper = np.r_[0:22, 49:51]
        self.reg = np.full(51, 0.035**2)
        self.reg[10:18] = 0.28**2
        self.H += np.diag(self.reg)

    def weak(self, q):
        rhs = q.reshape(len(q), -1) @ self.J.T
        best = np.zeros((len(q), 51))
        cost = np.zeros(len(q))
        # Compete all local single-oral supports. Other face muscles are free.
        for indices in self.keep:
            H = self.H[np.ix_(indices, indices)]
            z = rhs[:, indices]
            x = qp(H, z, n=80)
            val = np.sum(x * (x @ H - 2 * z), 1)
            accept = val < cost
            best[accept] = 0.0
            best[np.ix_(accept, indices)] = x[accept]
            cost[accept] = val[accept]
        return best

    def choose(self, p, q, w, red=None):
        g = self.g
        cand = self.weak(q)
        area = g.areaF(q)[0]
        aim = np.maximum(0.0, area - 4.0)
        sig = rms(q)

        def cost(v):
            a = rms(forward_mesh(v) - q)
            ret = red(v) if red is not None else g.fm(v)
            b = rms(g.flame(ret) - q)
            # Both templates have a different resting seam. Only penalize
            # speech openings appreciably beyond the neutral seam.
            eye = rms((forward_mesh(v) - q)[:, regions["eye"]])
            speech = np.maximum(0.0, g.areaA(v)[0] - 4.4)
            loss = a * a + b * b + (speech - aim) ** 2 * (0.0055**2) + 0.006 * eye**2
            return loss + 12.0 * (np.maximum(b - sig, 0.0) ** 2 + np.maximum(a - sig, 0.0) ** 2)

        score = cost(w)
        out = w.copy()
        better = np.zeros(len(w), bool)
        choices = [cand]
        if red is not None:
            indices = self.upper
            alt = np.zeros_like(w)
            alt[:, indices] = qp(
                self.H[np.ix_(indices, indices)], q.reshape(len(q), -1) @ self.J[indices].T
            )
            choices.extend([alt, (cand + alt) * 0.5])
        for option in choices:
            val = cost(option)
            better |= val < score
            out[val < score] = option[val < score]
            score = np.minimum(score, val)
        return out, better


# Optional low
def patterns(red):
    if hasattr(red, "_choices"):
        return red._choices
    keep = np.delete(np.arange(51), [24, 26])
    raw = red.P[keep]
    fixed = null_space(raw[:, -3:].T)
    ref = np.pad(red.g.fm.dirs[:3], ((0, 0), (0, 3))) @ red.R
    X = (fixed.T @ raw)[:, :50]
    # Least squares in the physical mesh metric, with a small prior on the
    # weights to avoid excessive cancellation when converting to float32.
    scale = np.sqrt(np.repeat(1.0 + 2.0 * regions["lip"] + regions["chin"], 3))
    F = (red.g.shape[:50] * scale[None]) / np.sqrt(len(base))
    L = X @ F
    U = ref[:, :50] @ F
    coeff = np.linalg.solve(L @ L.T + np.eye(len(X)) * 0.00002, L @ U.T).T @ fixed.T
    stylings = [np.zeros(len(raw))]
    for z, values in zip(
        coeff,
        ([1.0, 2.0, 3.5, 5.0, 7.0, 9.5, 12.0], [2.0, 4.0, 8.0, 12.0], [0.8, 1.6, 2.8, 4.0, 5.5]),
    ):
        for step in values:
            for sign in (-1, 1):
                stylings.append(z * step * sign)
    # Cover combinations of the three shape fields, not just their axes.
    from scipy.stats import qmc

    grid = qmc.Sobol(3, seed=1883, scramble=True).random_base2(8) * 2.0 - 1.0
    stylings.extend((grid * [13.0, 14.0, 4.0]) @ coeff)
    stylings.extend((grid[:96] * [5.0, 7.0, 1.75]) @ coeff)
    # The simultaneous funnel, roll and lower depression controls can
    # collapse the internal seam at high jaw angles. Add physically
    # independent shifts from the existing muscle columns, at fixed jaw.
    physical = fixed @ fixed.T
    for j in range(len(keep)):
        if keep[j] < 22 or keep[j] >= 49:
            continue
        for value in [0.125, 0.25, 0.50, 0.75, 1.0]:
            for sign in [-1.0, 1.0]:
                stylings.append(physical[j] * value * sign)
    for i, j in [
        (27, 28),
        (29, 30),
        (33, 34),
        (35, 36),
        (39, 40),
        (41, 42),
        (43, 44),
        (45, 46),
        (47, 48),
    ]:
        for value in [0.15, 0.35, 0.6, 0.85, 1.0]:
            for sign in [-1.0, 1.0]:
                stylings.append((physical[keep == i][0] + physical[keep == j][0]) * value * sign)

    # Counter-rotate the two lip rolls while controlling the lower edge
    # and the upper rim. Mirror left/right so both sides have equal support.
    def pair(i):
        return physical[keep == i][0] + physical[keep == i + 1][0]

    def axis(i):
        return physical[keep == i][0]

    for sign in (-1.0, 1.0):
        for amount in (0.32, 0.55, 0.78, 1.0):
            for lower in (0.0, 0.25, 0.50):
                for curl in (0.0, 0.4):
                    for upper in (0.0, -0.20, -0.45):
                        v = (
                            axis(41)
                            - axis(42)
                            + lower * pair(33)
                            + curl * axis(39)
                            + upper * pair(47)
                        )
                        for bias in (-0.2, 0.0, 0.2):
                            u = v + bias * (axis(47) - axis(48) + axis(34) - axis(33))
                            stylings.append(u * amount * sign)
    shifts = np.stack(stylings)
    dirs = shifts @ raw
    assert np.max(abs(dirs[:, -3:])) < 1.0e-7
    assert np.max(abs(red.co[-3:])) < 1.0e-7
    red._choices = shifts, dirs
    return red._choices


def project_low(red, w, p, target, profile, budget=(0.18, 0.46, 0.9)):
    g = red.g
    ref = forward_mesh(w[None])[0]
    zero = red.base(w[None])[0]
    dirs = patterns(red)[1]
    u0 = (p - zero) @ red.co / (red.co @ red.co)
    if np.linalg.norm(p - zero - u0 * red.co) > 0.001:
        return p
    # LBS is affine in the expressions at a fixed jaw. Evaluate physical
    # errors by the three exact Gram matrices, reducing transient memory.
    base_pose = np.zeros((51, 53))
    base_pose[:50, :50] = np.eye(50)
    base_pose[:, 50:] = p[-3:]
    mesh = g.flame(base_pose)
    mesh[:50] -= mesh[-1:]
    mesh[-1] -= ref

    def matrix(roi):
        mat = mesh[:, roi].reshape(51, -1)
        return mat @ mat.T / roi.sum()

    metrics = [matrix(regions[tag]) for tag in ("face", "lip", "chin")]
    # Along the line v+s*co the squared errors are quadratic. Discard
    # intervals that violate any of the final shape bounds. Keep one
    # extra grid segment per end, to bracket all the admissible roots.
    poses = zero + dirs
    V = np.column_stack([poses[:, :50], np.ones(len(poses))])
    src = np.r_[p[:50], 1.0]
    co = np.r_[red.co[:50], 0.0]
    grid = np.linspace(-24.0, 24.0, 121)
    grid = grid[abs(grid - u0) <= 19.0]
    active = np.ones((len(poses), len(grid)), bool)
    for margin, M in zip(budget, metrics):
        bound = (np.sqrt(src @ M @ src) + margin) ** 2
        A = co @ M @ co
        B = (V @ M) @ co
        C = np.sum((V @ M) * V, axis=1)
        pos = np.clip(-B[:, None] / A, grid - 0.401, grid + 0.401)
        active &= (C[:, None] + pos * (2 * B[:, None] + A * pos)) <= bound + 1.0e-7
    sel = np.flatnonzero(active.any(1))
    if not len(sel):
        return p
    poses = poses[sel]
    active = active[sel]
    q = g.fm.local(pad(poses))[0]
    delta = g.fm.local(pad(poses[:1] + red.co))[0] - q[:1]

    def sample(k, t):
        return robust_area(q[k] + delta * t[:, None, None], g.fm.ft)

    aidx, gidx = np.nonzero(active)
    area = np.full(active.shape, np.nan)
    for i in range(0, len(aidx), 448):
        sl = slice(i, i + 448)
        area[aidx[sl], gidx[sl]] = sample(aidx[sl], grid[gidx[sl]])[0]
    signed = area - target
    k, j = np.nonzero(signed[:, :-1] * signed[:, 1:] < 0.0)
    coarse = np.nanargmin(abs(signed), axis=1)
    which = np.arange(len(q))
    candidates = [(which, grid[coarse])]
    if len(k):
        x, y = grid[j], grid[j + 1]
        lo, hi = signed[k, j], signed[k, j + 1]
        for it in range(14):
            ratio = (-lo / (hi - lo + 1.0e-10)).clip(0.08, 0.92)
            mid = x + (y - x) * ratio
            d = sample(k, mid)[0] - target
            change = d * lo > 0.0
            x, lo = np.where(change, mid, x), np.where(change, d, lo)
            y, hi = np.where(change, y, mid), np.where(change, hi, d)
        candidates.append((k, np.where(abs(lo) < abs(hi), x, y)))
    t, u = [np.concatenate(part) for part in zip(*candidates)]
    values = np.vstack([p, poses[t] + u[:, None] * red.co])
    U = np.column_stack([values[:, :50], np.ones(len(values))])
    face, lip, chin = [np.sqrt(np.maximum(0.0, np.sum((U @ G) * U, axis=1))) for G in metrics]
    a, h = [
        np.concatenate(col)
        for col in zip(
            *[
                robust_area(g.fm.local(pad(values[i : i + 200]))[0], g.fm.ft)
                for i in range(0, len(values), 200)
            ]
        )
    ]
    diff = abs(h - profile).sum(1) * 0.25
    err = abs(a - target)
    score = err**2 + face**2 + 0.38 * lip**2 + 0.15 * chin**2 + 0.00012 * diff**2
    score += 100.0 * np.maximum(err - 0.25, 0.0) ** 2
    bad = (
        (face > face[0] + budget[0])
        | (lip > lip[0] + budget[1])
        | (chin > chin[0] + budget[2])
        | (err > err[0])
    )
    score[bad] = np.inf
    return values[np.argmin(score)]


def correct(red, w, y, wide=False):
    if len(w) > 384:
        return np.vstack(
            [correct(red, w[i : i + 384], y[i : i + 384], wide) for i in range(0, len(y), 384)]
        )
    out = y.copy()
    target, profile = red.g.areaA(w)
    old = robust_area(red.g.fm.local(pad(y))[0], red.g.fm.ft)[0]
    ids = np.flatnonzero((w[:, 22:49].sum(1) > 0.25) & (abs(old - target) > 1.0))
    for j in ids:
        out[j] = project_low(red, w[j, :51], y[j], target[j], profile[j])
        if wide:
            a = robust_area(red.g.fm.local(pad(out[j : j + 1]))[0], red.g.fm.ft)[0][0]
            if abs(a - target[j]) > 1.0:
                alt = project_low(red, w[j, :51], y[j], target[j], profile[j], (0.263, 1.03, 1.16))
                a1 = robust_area(red.g.fm.local(pad(alt[None]))[0], red.g.fm.ft)[0][0]
                if abs(a1 - target[j]) < abs(a - target[j]):
                    out[j] = alt
    return out


# Optional lips
def single(g, w, p):
    if p.shape[1] != 103:
        raise ValueError("The optional 100-D projection expects 103 columns")
    if len(w) > 384:
        return np.vstack([single(g, w[i : i + 384], p[i : i + 384]) for i in range(0, len(w), 384)])
    q, d = g.fm.local(p)
    goal = g.areaA(w)[0]
    raw = measure_batch(q, g.fm.ft)[0]
    e = w[:, 22:49].sum(1)
    # No auxiliary motion for pure gaze, brow or nose. Preserve the slight
    # difference between the two neutral meshes outside speech.
    gate = smooth(e / 0.007) * smooth((abs(raw - goal) - 0.50) / 0.40)
    idx = np.flatnonzero(gate > 0.0)
    if not len(idx):
        return p
    tgt = goal[idx]
    x = q[idx]
    direction = d[idx]
    width = np.full(len(x), 24.0)
    u = solve_batch(x, direction, g.fm.ft, np.maximum(0.16, tgt), -width, width)
    u -= 0.14 * smooth(1 - tgt / 0.16)
    u *= gate[idx]
    new = measure_batch(x + u[:, None, None] * direction, g.fm.ft)[0]
    good = abs(new - tgt) < abs(raw[idx] - tgt)
    y = p.copy()
    y[idx[good], :100] += u[good, None] * g.fm.co
    return y


def stabilize(g, w, p):
    if len(w) > 384:
        return np.vstack(
            [stabilize(g, w[i : i + 384], p[i : i + 384]) for i in range(0, len(w), 384)]
        )
    y = single(g, w, p)
    return refine(g, w, y)


# Profile fit
@njit
def edge_gradient(q, top, profile, gradient, capacity=32):
    tri, edges, adj, masks = top
    front = np.empty(len(tri) + 1, np.int32)
    front[-1] = 0
    for j in range(len(tri)):
        a, b, c = tri[j]
        front[j] = (q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) > (q[c, 0] - q[a, 0]) * (
            q[b, 1] - q[a, 1]
        )
    n = np.zeros(NX, np.int32)
    levels = np.empty((NX, capacity))
    dirs = np.empty((NX, capacity), np.int32)
    rims = np.empty((NX, capacity), np.int32)
    idx = np.empty((NX, capacity), np.int32)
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
        first = max(0, int(np.ceil((x_min + 39.875) * 4)))
        end = min(NX, int(np.ceil((h + 39.875) * 4)))
        for ray in range(first, end):
            y = q[a, 1] + (q[b, 1] - q[a, 1]) * ((ray * STEP - 39.875 - x_min) / (h - x_min))
            z = n[ray]
            if z >= capacity:
                return np.nan
            n[ray] += 1
            while z > 0 and levels[ray, z - 1] > y:
                levels[ray, z] = levels[ray, z - 1]
                dirs[ray, z] = dirs[ray, z - 1]
                rims[ray, z] = rims[ray, z - 1]
                idx[ray, z] = idx[ray, z - 1]
                z -= 1
            idx[ray, z] = j
            levels[ray, z] = y
            dirs[ray, z] = sign
            rims[ray, z] = masks[a] or masks[b]
    area = 0.0
    for ray in range(NX):
        depth = 0
        gap = 0.0
        for z in range(n[ray] - 1):
            depth += dirs[ray, z]
            if depth == 0 and rims[ray, z] and rims[ray, z + 1]:
                gap += levels[ray, z + 1] - levels[ray, z]
                for k in range(2):
                    sgn = 1.0 if k == 1 else -1.0
                    a, b = edges[idx[ray, z + k]]
                    den = q[b, 0] - q[a, 0]
                    slope = (q[b, 1] - q[a, 1]) / den
                    slope = min(3.5, max(-3.5, slope))
                    t = (ray * STEP - 39.875 - q[a, 0]) / den
                    bin = ray // 16
                    gradient[bin, a * 2] -= slope * sgn * (1 - t)
                    gradient[bin, a * 2 + 1] += sgn * (1 - t)
                    gradient[bin, b * 2] -= slope * sgn * t
                    gradient[bin, b * 2 + 1] += sgn * t
        profile[ray] = gap
        area += gap
    return area * STEP


@njit(parallel=True)
def grads(q, top):
    out = np.empty((len(q), 320))
    grad = np.zeros((len(q), 20, q.shape[1] * 2))
    for i in prange(len(q)):
        area = edge_gradient(q[i], top, out[i], grad[i])
        if not np.isfinite(area):
            # Keep the same verified surface profile on crowded folds.
            # A failed pass returns before touching the gradient.
            area = edge_gradient(q[i], top, out[i], grad[i], 192)
            if not np.isfinite(area):
                out[i, :] = 0.0
                grad[i, :, :] = 0.0
    return out, grad


@njit(parallel=True)
def varied_qp(h, rhs, initial, n):
    result = initial.copy()
    for i in prange(len(h)):
        H = h[i]
        q = result[i]
        r = rhs[i].copy()
        for k in range(51):
            if q[k] != 0:
                for j in range(51):
                    r[j] -= H[k, j] * q[k]
        for sweep in range(n):
            biggest = 0.0
            for k in range(51):
                if r[k] < 0 and q[k] == 0.0 or r[k] > 0 and q[k] == 1.0:
                    continue
                y = max(0.0, min(1.0, q[k] + r[k] / H[k, k]))
                d = y - q[k]
                if d != 0.0:
                    q[k] = y
                    biggest = max(biggest, abs(d))
                    for j in range(51):
                        r[j] -= d * H[k, j]
            if biggest < 1.0e-6:
                break
    return result


# Polish
@njit(parallel=True)
def box_step(H, r, lo, hi):
    result = np.zeros_like(r)
    for i in prange(len(r)):
        active = np.flatnonzero(lo[i] != hi[i])
        g = r[i].copy()
        x = result[i]
        h = H[i]
        for k in range(100):
            peak = 0.0
            for j in active:
                temp = max(lo[i, j], min(hi[i, j], x[j] + g[j] / h[j, j]))
                delta = temp - x[j]
                if delta != 0.0:
                    peak = max(peak, abs(delta))
                    for idx in active:
                        g[idx] -= h[j, idx] * delta
                    x[j] = temp
            if peak < 5.0e-7:
                break
    return result
