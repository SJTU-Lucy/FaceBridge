"""Contour measurement and bounded numerical solvers."""

import numba as nb
import numpy as np
from numba import njit, prange

# Aperture
# Columns span 80 mm, uniformly sampled. No height cut on moving vertices.
NX = 320
STEP = 0.25


@njit(cache=True)
def scan(q, top, profile, store):
    # Keep the original fast path. Deeply folded, opposing lip movements
    # can have more than 32 crossings on a ray in a solver trial. Recompute
    # that trial at full density instead of propagating a NaN into the pose.
    area = _crossings(q, top, profile, store, 32)
    if np.isfinite(area):
        return area
    return _crossings(q, top, profile, store, 192)


@njit(cache=True)
def _crossings(q, top, profile, store, capacity):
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
                z -= 1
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
        if store:
            profile[ray] = gap
        area += gap
    return area * STEP


@njit(parallel=True, cache=True)
def measure_batch(q, top):
    a = np.empty(len(q))
    profiles = np.empty((len(q), NX), np.float32)
    for i in prange(len(q)):
        a[i] = scan(q[i], top, profiles[i], True)
    return a, profiles


@njit(cache=True)
def search(q, d, top, t, low, high, out):
    # Monotone local response, safeguarded secants + bracketing.
    val = scan(q, top, out, False)
    if not np.isfinite(val + t):
        return np.nan
    if abs(val - t) < 0.01:
        return 0.0
    work = np.empty_like(q)
    if val < t:
        lo = 0.0
        hi = high
    else:
        lo = low
        hi = 0.0
    u = 0.0
    best = 0.0
    error = abs(val - t)
    slope = 36.0
    for it in range(19):
        step = (t - val) / slope
        if val < 0.05 and t > val:
            step = max(step, 0.36 * (1.55 ** min(it, 4)))
        z = min(hi, max(lo, u + step))
        if z <= lo + 1e-7 and lo > low or z >= hi - 1e-7 and hi < high:
            z = 0.5 * (hi + lo)
        if abs(z - u) < 1.0e-7:
            break
        for j in range(len(q)):
            for k in range(2):
                work[j, k] = q[j, k] + z * d[j, k]
        f = scan(work, top, out, False)
        if not np.isfinite(f):
            return np.nan
        if abs(f - t) < error:
            best = z
            error = abs(f - t)
        if error < 0.015:
            break
        if f < t:
            lo = z
        else:
            hi = z
        slope = min(80.0, max(3.0, (f - val) / (z - u)))
        u = z
        val = f
    return best


@njit(parallel=True, cache=True)
def solve_batch(q, d, top, target, lo, hi):
    co = np.empty(len(q))
    for i in prange(len(q)):
        buf = np.empty(1)
        co[i] = search(q[i], d[i], top, target[i], lo[i], hi[i], buf)
    return co


@nb.njit(parallel=True, cache=True)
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


def eye_measure(q, top):
    neutral, tri, edges, adj = top
    x, y, _ = neutral.T
    eye = (abs(x) < 50) & (abs(x) > 10) & (y > 7) & (y < 35)
    masks = np.array([(abs(x) < 32) & (y > -57) & (y < -29), eye, eye])
    result = dense_areas(np.ascontiguousarray(q, dtype=np.float64), tri, edges, adj, masks)[:, 1:]
    if not np.isfinite(result).all():
        raise ValueError("Invalid eye contours")
    return result


# Dense
LIMIT = 192


@njit
def dense_scan(q, top, profile, store):
    tri, edges, adj, masks = top
    front = np.empty(len(tri) + 1, np.int32)
    front[-1] = 0
    for j in range(len(tri)):
        a, b, c = tri[j]
        front[j] = (q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) > (q[c, 0] - q[a, 0]) * (
            q[b, 1] - q[a, 1]
        )
    n = np.zeros(NX, np.int32)
    levels = np.empty((NX, LIMIT))
    dirs = np.empty((NX, LIMIT), np.int32)
    rims = np.empty((NX, LIMIT), np.int32)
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
            if z >= LIMIT:
                return np.nan
            n[ray] += 1
            while z > 0 and levels[ray, z - 1] > y:
                levels[ray, z] = levels[ray, z - 1]
                dirs[ray, z] = dirs[ray, z - 1]
                rims[ray, z] = rims[ray, z - 1]
                z -= 1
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
        if store:
            profile[ray] = gap
        area += gap
    return area * STEP


@njit(parallel=True)
def dense_measure_batch(q, top):
    a = np.empty(len(q))
    profiles = np.empty((len(q), NX), np.float32)
    for i in prange(len(q)):
        a[i] = dense_scan(q[i], top, profiles[i], True)
    return a, profiles


@njit(parallel=True)
def boxfit(H, rhs, initial, iterations, tol):
    # Exact coordinate minimizers, maintained negative gradient.
    out = initial.copy()
    n = H.shape[0]
    for t in prange(len(out)):
        q = out[t]
        g = rhs[t].copy()
        for k in range(n):
            if q[k] != 0:
                for h in range(n):
                    g[h] -= H[k, h] * q[k]
        for sweep in range(iterations):
            delta = 0.0
            for k in range(n):
                if (g[k] < 0.0 and q[k] <= 0.0) or (g[k] > 0.0 and q[k] >= 1.0):
                    continue
                value = min(1.0, max(0.0, q[k] + g[k] / H[k, k]))
                change = value - q[k]
                if change != 0.0:
                    delta = max(delta, abs(change))
                    q[k] = value
                    for h in range(n):
                        g[h] -= change * H[k, h]
            if delta < tol:
                break
    return out


def qp(H, rhs, start=None, n=90, tol=1e-7):
    return boxfit(
        np.ascontiguousarray(H, dtype=float),
        np.ascontiguousarray(rhs, dtype=float),
        np.zeros(rhs.shape) if start is None else np.ascontiguousarray(start, dtype=float),
        n,
        tol,
    )
