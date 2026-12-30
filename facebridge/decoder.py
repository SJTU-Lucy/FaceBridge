"""FLAME expression decoders and jaw pressure constraints."""

from functools import lru_cache

import numpy as np
from numba import njit, prange
from scipy.linalg import solveh_banded
from scipy.special import expit

from ._weights import group
from .geometry import pad, regions, smooth
from .kernels import measure_batch, scan, solve_batch


# Calibrated
def polynomial(w):
    return np.column_stack([w, w[:, 24] ** 2])


# Compression


def features(p, w, mode):
    if mode == "pose":
        return p
    if mode == "controls":
        return w[:, :51]
    if mode == "speech":
        return np.column_stack([p, w[:, 22:49]])
    if mode == "full":
        return np.column_stack([p, w[:, :51]])
    if mode == "jaw":
        return np.column_stack([p[:, -3:], w[:, 22:49]])
    raise ValueError(mode)


class Fit:
    def __init__(self, file):
        data = group(file)
        self.mode = str(data["mode"])
        self.mean = data["mean"].astype(float)
        self.stdev = data["stdev"].astype(float)
        self.layers = []
        self.co = data["co"].astype(float) if "co" in data else None
        while f"W{len(self.layers)}" in data:
            j = len(self.layers)
            self.layers.append((data[f"W{j}"].astype(float), data[f"b{j}"].astype(float)))

    def __call__(self, y, w):
        if self.co is not None:
            offset = y @ self.co / (self.co @ self.co)
            y = y - offset[:, None] * self.co
        a = features(y, w, self.mode)
        z = (a - self.mean) / self.stdev
        for i, (W, b) in enumerate(self.layers):
            z = z @ W + b
            if i + 1 < len(self.layers):
                z = np.tanh(z)
        return offset - z[:, 0] if self.co is not None else z[:, 0]


def compression_smooth(x):
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def proposed(y, w, area, models, band=(0.095, 0.31), scale=1.0, bias=0.0):
    if not len(y):
        return np.empty(0)
    p = np.mean([est(y, w) for est in models], axis=0) * scale + bias
    # Taper near contact, where the visible gap once again disambiguates pressure.
    lo, hi = band[:2]
    if len(band) >= 4:
        # Some compressed postures leave a minute visible slit near a corner.
        # Strong evidence of compression can retain its influence up to the
        # closed-mouth tolerance. Openings at or above that remain untouched.
        strength = compression_smooth((p - 3.0) / 5.0) * compression_smooth(
            (-y[:, -3] + 0.03) / 0.14
        )
        lo = lo + (band[2] - lo) * strength
        hi = hi + (band[3] - hi) * strength
    gate = compression_smooth((hi - area) / (hi - lo)) * compression_smooth(
        w[:, 22:49].sum(1) / 0.12
    )
    if len(band) == 5:
        # A variable-width taper and an optional upper limit on pressure.
        return p.clip(0.0, band[4]) * gate
    return p.clip(0.0, 32.0) * gate


def apply(m, w, y, area, models, band=(0.095, 0.31), scale=1.0, bias=0.0):
    ok = (area < band[min(3, len(band) - 1)]) & (w[:, 22:49].sum(1) > 0.0001)
    if not ok.any():
        return y
    out = y.copy()
    amt = proposed(y[ok], w[ok], area[ok], models, band, scale, bias)
    out[ok] -= amt[:, None] * m.co
    return out


@lru_cache(maxsize=1)
def control():
    import json

    spec = json.loads(group("closure/policy")["value"].item())
    models = [Fit(f"closure/models/{key}") for key in spec["models"]]
    return models, tuple(spec["band"]), float(spec["scale"]), float(spec["bias"])


# Capture shape
SCATTER = "closure/scatter"


@lru_cache(maxsize=1)
def metric():
    z = group(SCATTER)
    return z["mu"], z["v"], z["V"]


@lru_cache(maxsize=1)
def chosen():
    import json

    spec = json.loads(group("closure/policy")["value"].item())
    return tuple(spec["envelope"]) if spec.get("envelope") else None


def transform(m, p, settings, inverse=False):
    """Radial monotone piecewise quadratic in 52 independent coordinates.

    The continuous derivative ranges from 1 to slope and is never zero.
    Undoing the transform does not require the original pose or any angles.
    """
    free, threshold, slope, floor, width = settings
    mu, v, V = metric()
    T = V[:, free:]
    a = (p @ m.F - mu) @ T
    length = np.sqrt((a * a / (v[free:] + floor * floor)).sum(1))
    selected = length > threshold
    if not selected.any():
        return p
    r = length[selected]
    t = r - threshold
    if not inverse:
        delta = (slope - 1.0) * np.where(t > width, t - 0.5 * width, 0.5 * t * t / width)
    else:
        q = np.sqrt(np.maximum(0.0, 1.0 - 2.0 * (1.0 - slope) * t / width))
        delta = (
            np.where(
                t > 0.5 * width * (1.0 + slope),
                (t - 0.5 * width * (1.0 - slope)) / slope,
                2.0 * t / (1.0 + q),
            )
            - t
        )
    out = p.copy()
    out[selected] += ((delta / r)[:, None] * a[selected]) @ (T.T @ m.G)
    return out


# Contact root
@njit(cache=True)
def crossing(q, d, top, goal):
    # The signed separation response is locally increasing. Keep the best
    # physical position even if occlusion causes a discontinuous silhouette.
    memory = np.empty(1)
    work = np.empty_like(q)
    err = scan(q, top, memory, False) - goal
    if not np.isfinite(err):
        raise ArithmeticError("Invalid lip surface")
    if abs(err) <= 0.00010:
        return 0.0
    best = 0.0
    dist = abs(err)
    lo = -12.0 if err > 0.0 else 0.0
    hi = 12.0 if err < 0.0 else 0.0
    t = 0.0
    slope = 37.0
    for j in range(25):
        step = -err / slope
        if err < 0.0 and goal + err < 0.02:
            step = max(step, 0.34 * (1.5 ** min(j, 4)))
        c = max(lo, min(hi, t + step))
        if c <= lo + 1.0e-10 and lo > -12.0 or c >= hi - 1.0e-10 and hi < 12.0:
            c = (lo + hi) * 0.5
        if abs(c - t) < 2.0e-10:
            if dist > 0.03 and abs(c) > 11.99:
                if c < 0.0:
                    lo = -24.0
                else:
                    hi = 24.0
                continue
            break
        for k in range(len(work)):
            work[k, 0] = q[k, 0] + c * d[k, 0]
            work[k, 1] = q[k, 1] + c * d[k, 1]
        new = scan(work, top, memory, False) - goal
        if not np.isfinite(new):
            break
        if abs(new) < dist:
            best = c
            dist = abs(new)
        if dist < 0.00010:
            break
        if new < 0.0:
            lo = c
        else:
            hi = c
        slope = min(110.0, max(0.65, (new - err) / (c - t)))
        t, err = c, new
    return best


@njit(parallel=True, cache=True)
def batch(q, d, top, area):
    out = np.empty(len(q))
    for i in prange(len(q)):
        out[i] = crossing(q[i], d[i], top, area[i])
    return out


def accurate(g, w, p, co, floor=0.20):
    a = g.areaA(w)[0]
    q, d = g.fm.local(pad(p))
    if p.shape[1] == 53:
        d = g.fm.local(pad(p + co))[0] - q
    u = batch(q, d, g.fm.ft, np.maximum(floor, a))
    # The closed-lip pressure tapers continuously around contact.
    coeff = (u - 0.16 * smooth(1.0 - a / floor)) * smooth(w[:, 22:49].sum(1) / 0.12)
    return p + coeff[:, None] * co


@njit(cache=True)
def local_search(q, d, top, goal, initial):
    # Never change the originating solution branch if a jaw pose has
    # several local roots. Only search the immediate contact neighbourhood.
    if goal <= 0.20:
        return initial
    out = np.empty(1)
    trial = np.empty_like(q)
    t, win = initial, initial
    lo, hi = initial - 0.016, initial + 0.016
    slope = 37.0
    dist = 1.0e9
    prev, err = 0.0, 0.0
    for it in range(7):
        for k in range(len(q)):
            trial[k, 0] = q[k, 0] + t * d[k, 0]
            trial[k, 1] = q[k, 1] + t * d[k, 1]
        val = scan(trial, top, out, False) - goal
        if not np.isfinite(val):
            break
        if it == 0 and abs(val) > 0.025:
            return initial
        if abs(val) < dist:
            win = t
            dist = abs(val)
        if dist < 0.00010:
            break
        if val < 0.0:
            lo = t
        else:
            hi = t
        if it and abs(t - prev) > 1.0e-10:
            slope = min(110.0, max(0.25, (val - err) / (t - prev)))
        prev, err = t, val
        t = min(hi, max(lo, t - val / slope))
        if abs(t - prev) < 2.0e-10:
            break
    taper = min(1.0, (goal - 0.20) / 0.55)
    return initial + (win - initial) * taper * taper * (3.0 - 2.0 * taper)


@njit(parallel=True, cache=True)
def sharpen(q, d, top, areas, u):
    r = u.copy()
    for i in prange(len(q)):
        r[i] = local_search(q[i], d[i], top, areas[i], u[i])
    return r


# Pressure time
def edge_weights(w):
    change = np.linalg.norm(np.diff(w, axis=0), axis=1)
    x = np.clip((1.00 - change) / 0.50, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def level(m, y, measure):
    if measure == "pose":
        return y @ m.co / (m.co @ m.co)
    if measure == "none":
        return np.zeros(len(y))
    from .geometry import regions

    # Dynamic pose is linear in expression at fixed jaw. Compute the
    # reference direction and displacement in the same mesh units.
    direction = m.g.flame(m.co[None])[0]
    if measure == "lip":
        direction[~regions["lip"]] = 0.0
    elif measure == "mixed":
        direction[regions["lip"]] *= 1.56
    elif measure != "face":
        raise ValueError(measure)
    denom = (m.g.flame(m.co[None])[0] * direction).sum()
    out = np.empty(len(y))
    for i in range(0, len(y), 160):
        sl = slice(i, i + 160)
        out[sl] = np.einsum("ijk,jk->i", m.g.flame(y[sl]), direction) / denom
    return out


def system(edge, l1, l2):
    # Upper bound constraints and disconnections at jumps are exact.
    n = len(edge) + 1
    h = np.zeros((3, n))
    h[0] = 1.0
    a = l1 * edge
    h[0, :-1] += a
    h[0, 1:] += a
    h[1, :-1] -= a
    b = l2 * np.minimum(edge[:-1], edge[1:])
    h[0, :-2] += b
    h[0, 1:-1] += 4 * b
    h[0, 2:] += b
    h[1, :-2] -= 2 * b
    h[1, 1:-1] -= 2 * b
    h[2, :-2] += b
    return h


def mul(h, x):
    r = h[0] * x
    for k in (1, 2):
        r[k:] += h[k, :-k] * x[:-k]
        r[:-k] += h[k, :-k] * x[k:]
    return r


def minimize(h, rhs, bound):
    x = bound.copy()
    blocked = bound <= 0.0
    for _ in range(32):
        b = h.copy()
        fixed = x * blocked
        y = rhs - mul(h, fixed)
        y[blocked] = x[blocked]
        b[0, blocked] = 1.0
        for k in (1, 2):
            b[k, :-k][blocked[:-k] | blocked[k:]] = 0.0
        raw = solveh_banded(b, y, lower=True, check_finite=False)
        x = np.clip(raw, 0.0, bound)
        grad = mul(h, x) - rhs
        prev = blocked
        blocked = (
            (bound <= 0.0) | ((x == 0.0) & (grad >= -1.0e-9)) | ((x == bound) & (grad <= 1.0e-9))
        )
        if np.array_equal(blocked, prev):
            return x
    # Monotone projected coordinate descent for degenerate active sets.
    for _ in range(160):
        old = x.copy()
        for i in range(3):
            s = slice(i, None, 3)
            x[s] = np.clip(x[s] + (rhs - mul(h, x))[s] / h[0, s], 0.0, bound[s])
        if abs(x - old).max() < 1.0e-8:
            break
    return x


def pressure(w, maximum, z, *, l1=1.0, l2=4.0, scale=1.0, steps=32):
    if len(w) < 2 or not (maximum > 0.0).any():
        return maximum
    h = system(edge_weights(w), l1, l2)
    rhs = maximum + scale * (mul(h, z) - z)
    real = minimize(h, rhs, maximum)
    fraction = real / np.maximum(maximum, 1.0e-12)
    return np.rint(fraction * steps) * maximum / steps if steps else real


# Signed contact


@lru_cache(maxsize=12)
def predictor(d, key):
    head = "plus_" if key.startswith("plus_") else ""
    return Fit(f"authored/contact/models/{head}{d}_{key[len(head) :]}")


def estimate(m, w, y, keys, area=None, scale=1.0, bias=0.0, limit=10.0, interval=(0.05, 0.36)):
    if len(w) > 512:
        return np.concatenate(
            [
                estimate(
                    m,
                    w[i : i + 512],
                    y[i : i + 512],
                    keys,
                    None if area is None else area[i : i + 512],
                    scale,
                    bias,
                    limit,
                    interval,
                )
                for i in range(0, len(w), 512)
            ]
        )
    a = m.g.areaA(w)[0] if area is None else area
    lo, hi = interval
    level = compression_smooth((hi - a) / (hi - lo)) * compression_smooth(w[:, 22:49].sum(1) / 0.12)
    active = level > 0.0
    amount = np.zeros(len(a))
    if active.any():
        estimates = [predictor(m.dim, k)(y[active], w[active]) for k in keys]
        amount[active] = level[active] * np.clip(scale * np.mean(estimates, 0) + bias, 0.0, limit)
    return amount


def move(m, w, y, keys, *, temporal=False, timing=None, **kwargs):
    amount = estimate(m, w, y, keys, **kwargs)
    if temporal and len(w) > 1 and timing and amount.max() > 0.0:
        opt = timing.copy()
        z = level(m, y, opt.pop("measure"))
        amount = pressure(w, amount, z, **opt)
    return y - amount[:, None] * m.co


def policy(d):
    """Fixed from the synthetic development set, independent of file origin."""
    if d not in (50, 100):
        raise ValueError(d)
    return dict(
        keys=("full", "plus_full", "plus_plane_full", "plus_plane_speech"),
        scale=0.9,
        timing=dict(measure="lip", l1=3.0, l2=12.0, steps=32),
    )


# Motion
def adjust_lips(g, w, p, co, refine_contact=False, pressure=None, *, target_area=None):
    a = g.areaA(w)[0] if target_area is None else target_area
    q, d = g.fm.local(pad(p))
    if p.shape[1] == 53:
        d = g.fm.local(pad(p + co))[0] - q
    bound = np.full(len(w), 12.0)
    u = solve_batch(q, d, g.fm.ft, np.maximum(0.20, a), -bound, bound)
    # Extreme targets can need a larger displacement along the lip-separation
    # direction. Select only physically closer solutions after remeasurement.
    edge = abs(u) > 11.98
    if edge.any():
        k = np.flatnonzero(edge)
        span = np.full(len(k), 24.0)
        v = solve_batch(q[k], d[k], g.fm.ft, np.maximum(0.20, a[k]), -span, span)

        def err(t):
            return abs(measure_batch(q[k] + t[:, None, None] * d[k], g.fm.ft)[0] - a[k])

        u[k] = np.where(err(v) < err(u[k]), v, u[k])
    if refine_contact:
        u = sharpen(q, d, g.fm.ft, a, u)
    coeff = (u - 0.16 * smooth(1.0 - a / 0.20)) * smooth(w[:, 22:49].sum(1) / 0.12)
    y = p + coeff[:, None] * co
    if pressure is not None:
        y = apply(pressure, w, y, a, *control())
    return y


class Motion:
    def __init__(self, g, dim, tag="motion"):
        self.g = g
        self.dim = dim
        data = group(f"data/{tag}_{dim}")
        model = {k: data[k].astype(float) for k in data}
        self.F = model["F"]
        self.G = model["G"]
        self.co = model["co"]
        self.low = dim == 50
        self.C = model.get("C")
        self.layers = []
        i = 0
        while f"{i}_keep" in model:
            a = {key.split("_", 1)[1]: v for key, v in model.items() if key.startswith(f"{i}_")}
            a["keep"] = a["keep"].astype(int)
            a["out"] = a["out"].astype(int)
            self.layers.append(a)
            i += 1
        assert np.max(abs(self.co @ self.F)) < 1.0e-8
        assert np.max(abs(self.G @ self.F - np.eye(dim + 2))) < 1.0e-8

    def prior(self, w):
        return polynomial(w) @ self.C if self.low else self.g.fm.old(w)

    def transform(self, p, inverse=False):
        envelope = getattr(self, "envelope", None)
        if envelope and inverse:
            p = transform(self, p, envelope, True)
        z0 = p @ self.F
        z = z0.copy()
        for layer in reversed(self.layers) if inverse else self.layers:
            h = (z[:, layer["keep"]] - layer["mean"]) @ layer["A"]
            h = 4.0 * np.tanh(h / 4.0)
            for i in range(3):
                h = h @ layer["W" + str(i)] + layer["b" + str(i)]
                if i != 2:
                    h *= expit(h)
            # The taper is a function only of the unchanged coordinates.
            # It prevents a non-zero fixed offset at an entirely neutral frame.
            gate = smooth(np.linalg.norm(z[:, layer["keep"]], axis=1) / 0.14)
            z[:, layer["out"]] += (-1.0 if inverse else 1.0) * h * layer["scale"] * gate[:, None]
        result = p + (z - z0) @ self.G
        if envelope and not inverse:
            result = transform(self, result, envelope)
        return result

    def __call__(self, w):
        a = w[:, :51]
        if getattr(self, "eyelids", False):
            from .contact import project_eyes as project

            return project(self, a)
        pred = self.transform(self.prior(a))
        if hasattr(self, "contact_floor"):
            return accurate(self.g, a, pred, self.co, self.contact_floor)
        return adjust_lips(
            self.g,
            a,
            pred,
            self.co,
            getattr(self, "pin_contact", False),
            self if getattr(self, "pressure", False) else None,
        )


# Reduced
def ramp(w):
    """Group sums are invariant to the secondary lip displacement."""
    x = np.column_stack([w[:, 27:49:2].sum(1), w[:, 28:49:2].sum(1), w[:, 22:27].sum(1)])
    e = x.sum(1)
    return smooth((0.19 - e) / 0.07) * smooth((e - x.max(1)) / 0.015)


class Reduced:
    def __init__(self, g, *, frozen=False):
        self.g = g
        self.frozen = frozen
        S = g.shape[:50]
        W = S * np.repeat(1.0 + 1.5 * regions["lip"] + 0.3 * regions["eye"], 3)
        R = np.zeros((103, 53))
        R[:100, :50] = np.linalg.solve(W @ S.T, W @ g.shape.T).T
        R[100:, 50:] = np.eye(3)
        self.R = R
        self.co = np.pad(g.fm.co, (0, 3)) @ R
        self.P = g.P @ R
        if not frozen:
            self.z = group("data/soft_lip")["value"]
            self.correction = self.z @ self.P
            assert abs(self.correction[-3:]).max() < 1.0e-9
            assert (
                not self.z[[24, 26]].any()
                and max(
                    abs(self.z[27:49:2].sum()), abs(self.z[28:49:2].sum()), abs(self.z[22:27].sum())
                )
                < 1.0e-9
            )

    def base(self, w):
        return self.g.fm.old(w) @ self.R

    def __call__(self, w, *, previous=False):
        g = self.g
        p = self.base(w)
        area = g.areaA(w)[0]
        q = g.fm.local(pad(p))[0]
        previous = previous or self.frozen
        co = self.co
        low = w[:, 22:49].sum(1) < 0.19
        if not previous and low.any():
            co = np.broadcast_to(self.co, p.shape).copy()
            co[low] += ramp(w[low])[:, None] * self.correction
        d = g.fm.local(pad(p + co))[0] - q
        extent = np.full(len(w), 9.0)
        u = solve_batch(q, d, g.fm.ft, np.maximum(0.20, area), -extent, extent)
        gate = smooth(w[:, 22:49].sum(1) / 0.12)
        if not previous:
            # The canonical interval can saturate on e.g. a fully open
            # jaw combined with opposed lip movements.
            extreme = np.flatnonzero(np.abs(u) > 8.95)
            if len(extreme):
                s = np.full(len(extreme), 24.0)
                candidate = solve_batch(
                    q[extreme], d[extreme], g.fm.ft, np.maximum(0.20, area[extreme]), -s, s
                )

                def gap(x):
                    return np.abs(
                        measure_batch(q[extreme] + x[:, None, None] * d[extreme], g.fm.ft)[0]
                        - area[extreme]
                    )

                u[extreme] = np.where(gap(candidate) < gap(u[extreme]), candidate, u[extreme])
            # Use the accepted second-action criterion on low-amplitude
            # combinations. A clearly open mouth also needs a short ramp,
            # even when the only active control is the jaw itself.
            lips = w[:, 27:49]
            mix = lips.sum(1)
            other = mix + w[:, 24] + w[:, 26] - np.maximum.reduce([lips.max(1), w[:, 24], w[:, 26]])
            gate = np.maximum(gate, smooth(np.minimum(mix, other) / 0.025))
            visible = smooth((area - 4.31) / 1.05)
            gate = np.maximum(gate, visible * smooth(w[:, 22:49].sum(1) / 0.007))
        u = (u - 0.16 * smooth(1 - area / 0.20)) * gate
        return p + u[:, None] * co
