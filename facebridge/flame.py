"""ARKit to 50/100-dimensional FLAME."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.sparse import csr_matrix

from . import arkit_array
from ._weights import group
from .decoder import Reduced
from .geometry import NAMES, Geometry, arkit, regions, rms, target
from .kernels import measure_batch, qp, solve_batch
from .rbf import ad, base, rev, skin_topology, source_topology, v, weights


# Native
def lips():
    # Upper and lower inner rings on both sides of the ARKit template.
    up = np.array([246 + 5, 252, 253, 254, 255, 256, 24, 691, 690, 689, 688, 687, 686])
    low = np.array([305, 247, 275, 290, 274, 265, 25, 700, 709, 725, 710, 682, 740])
    # Mirror physical vertices, including the asymmetrical indexing around the corner.
    from scipy.spatial import cKDTree

    tree = cKDTree(v)
    for i in (up, low):
        i[:6] = tree.query(v[i[7:][::-1]] * [-1.0, 1.0, 1.0])[1]
    assert np.all(np.diff(v[up, 0]) > 0) and np.all(np.diff(v[low, 0]) > 0)
    return up, low


def scatter_back(arr):
    # Apply adjoint of the fixed FLAME-to-1220 barycentric sampling.
    S = csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(len(v)), 3), rev.ravel())), shape=(len(v), len(base))
    )
    return np.stack([S.T @ item for item in arr])


def mouthgap(curve, coords):
    h = np.clip((coords + 39.875) * 4, 0, 318.9999)
    k = h.astype(int)
    b = np.arange(len(coords))[:, None]
    return curve[b, k] * (1.0 - (h - k)) + curve[b, k + 1] * (h - k)


@dataclass
class Options:
    cycle: float = 0.95
    reverse: float = 0.42
    contact: float = 0.22
    reg: float = 0.19
    coupling: float = 0.10
    gaze: float = 2.0
    lid: float = 4.0
    calm: bool = True
    steps: int = 2
    area: bool = True
    refine: bool = True
    temporal: float = 0.0
    window: int = 17
    quiet: bool = False


def tuned():
    return Options(
        reg=0.135, gaze=1.65, coupling=0.055, steps=1, cycle=1.5, temporal=0.74, quiet=True
    )


class Native:
    def __init__(self, g, options=None):
        self.g = g
        self.quiet = {}
        cfg = self.cfg = options or Options()
        # Approximate decoder Jacobian at a small jaw rotation. Recenter against
        # the actual nonlinear forward at the current iterate during fitting.
        seed = np.zeros((1, 103))
        seed[0, 100] = 0.09
        center = g.flame(seed)
        L = (g.flame(seed + g.P * 1.0e-5) - center) * 1.0e5
        self.L = L
        up, lo = lips()
        self.up, self.lo = up, lo
        G = ad[:, up, 1] - ad[:, lo, 1]
        self.gap0 = v[up, 1] - v[lo, 1]
        self.mid = (v[up, 0] + v[lo, 0]) * 0.5
        self.dx = (ad[:, up, 0] + ad[:, lo, 0]) * 0.5
        self.G = G
        # Vertex weights, sign convention and length units are identical across frames.
        reg = regions
        vf = 1.0 + 0.6 * reg["lip"] + 0.18 * reg["eye"] + 0.38 * reg["brow"] + 0.18 * reg["chin"]
        vf = vf / vf.sum()
        va = np.ones(len(v)) / len(v)
        # Include actual expressions on both native topologies, with no vertex matching per frame.
        A = target.reshape(51, -1)
        B = ad.reshape(51, -1)
        C = L.reshape(51, -1)
        ar = 1 - cfg.reverse
        f = A * np.repeat(vf, 3) * ar
        b = B * np.repeat(va, 3) * cfg.reverse
        c = C * np.repeat(vf, 3) * cfg.cycle
        H = A @ f.T + B @ b.T + C @ c.T
        reg = np.full(51, cfg.reg**2)
        reg[10:18] += cfg.gaze**2
        reg[[22, 23, 25, 32, 38]] += 0.018
        H += np.diag(reg)
        for i, j in [
            (23, 25),
            (32, 38),
            (10, 16),
            (11, 17),
            (12, 14),
            (13, 15),
            (8, 20),
            (9, 21),
            (43, 29),
            (44, 30),
            (37, 45),
            (37, 46),
        ]:
            H[np.ix_([i, j], [i, j])] += cfg.coupling
        self.H0 = H
        self.H = H + cfg.contact / len(up) * (G @ G.T)
        self.J = f + c + scatter_back(b.reshape(51, -1, 3)).reshape(51, -1)
        self.C = c
        self.active = ~np.isin(np.arange(51), np.arange(22, 49))
        self.regions = vf
        self.mouth_idx = np.arange(22, 49)
        self.keep = np.flatnonzero(self.active)
        self.eyes = np.arange(8, 22)
        if cfg.lid:
            # Only eyelids are observed on this skin mesh. Recover their
            # open fraction relative to the respective neutral geometries.
            self.eye0 = self.eye_measure(base[None], skin_topology)[0]
            self.eye1 = self.eye_measure(v[None], source_topology)[0]
            self.eye_R = (self.eye_measure(v + 0.20 * ad, source_topology) / self.eye1 - 1.0) / 0.20
            self.H += cfg.lid * (self.eye_R @ self.eye_R.T)

    @staticmethod
    def eye_measure(pos, top):
        from .geometry import measure

        return measure(pos, top, False)[:, 1:]

    def lids(self, w, ratio):
        out = w.copy()
        for _ in range(2):
            now = self.eye_measure(arkit(out) + v, source_topology) / self.eye1
            for s in range(2):
                blink = 8 + s
                wide = 20 + s
                delta = np.maximum(0.0, now[:, s] - ratio[:, s]) - np.maximum(
                    0.0, ratio[:, s] - now[:, s]
                )
                # Relieve existing antagonists before activating the other.
                red = np.minimum(out[:, wide], np.maximum(0.0, delta) / self.eye_R[wide, s])
                out[:, wide] -= red
                delta -= red * self.eye_R[wide, s]
                old = out[:, blink].copy()
                out[:, blink] = np.clip(old - delta / self.eye_R[blink, s], 0.0, 1.0)
                delta += (out[:, blink] - old) * self.eye_R[blink, s]
                out[:, wide] = np.clip(
                    out[:, wide] - np.minimum(delta, 0.0) / self.eye_R[wide, s], 0.0, 1.0
                )
        return out

    def area_match(self, w, area, strength):
        # Solve a short feasible line search. On closing, mouthClose is the main
        # actuator; opening can use both jawOpen and relaxation of mouthClose.
        fm = self.g.fm
        q = fm.source(w)
        old = measure_batch(q, fm.st)[0]
        tgt = old + (area - old) * strength
        close = old > tgt
        # Iterate as an actuator reaches a bound. Blend jaw and lip contributions.
        out = w.copy()
        for it in range(3):
            a = out[:, 24]
            b = out[:, 26]
            need = (abs(tgt - old) > 0.04) & ((old > 0.18) | (tgt > 0.18))
            if not need.any():
                break
            close = old > tgt
            d = np.zeros_like(out)
            if it == 0:
                # A modest jaw correction avoids large changes in chin position.
                fraction = 0.10
                d[:, 24] = np.where(close, -np.minimum(a, fraction), np.minimum(1 - a, fraction))
                d[:, 26] = np.where(close, np.minimum(1 - b, 0.8), -np.minimum(b, 0.8))
            elif it == 1:
                d[:, 24] = np.where(close, -a, 1.0 - a)
                d[:, 26] = np.where(close, 1.0 - b, -b)
            else:
                d[:, [33, 34, 47, 48]] = np.where(
                    close[:, None], -out[:, [33, 34, 47, 48]], 1.0 - out[:, [33, 34, 47, 48]]
                )
            mask = np.flatnonzero(need)
            if not len(mask):
                break
            # Search parameter is in mm-scale units, derivative typically 30-50 mm虏.
            scale = np.maximum(0.01, np.abs(d[mask] @ self.G).mean(1))
            orient = np.where(close[mask], -1.0, 1.0)
            direction = d[mask] / (scale * orient)[:, None]
            dq = (direction @ fm.delta).reshape(len(mask), -1, 2)
            t = solve_batch(
                q[mask],
                dq,
                fm.st,
                np.maximum(tgt[mask], 0.025),
                np.where(close[mask], -scale, 0.0),
                np.where(close[mask], 0.0, scale),
            )
            out[mask] += t[:, None] * direction
            np.clip(out, 0.0, 1.0, out=out)
            if it < 2:
                q[mask] = fm.source(out[mask])
                old[mask] = measure_batch(q[mask], fm.st)[0]
        return out

    def dynamic(self, rhs, w, spans):
        # Moving-average preconditioning of the *fit residual*, not the
        # underlying motion. Preserve changes even if the neutral pose is biased.
        if not self.cfg.temporal or not spans:
            return w
        a = self.cfg.temporal
        for _ in range(3):
            dev = w @ self.H - rhs
            for s in spans:
                dev[s] = uniform_filter1d(dev[s], size=self.cfg.window, axis=0, mode="reflect")
            w = qp(self.H, rhs + a * dev, w, n=45)
        return w

    def solve(self, p, q=None, spans=None):
        g = self.g
        cfg = self.cfg
        if q is None:
            q = g.flame(p)
        energy = rms(q)
        area, profile = g.areaF(q)
        rhs = q.reshape(len(p), -1) @ self.J.T
        if cfg.lid:
            ratio = self.eye_measure(q + base, skin_topology) / self.eye0
            rhs += cfg.lid * ((ratio - 1.0) @ self.eye_R.T)
        strength = np.clip(energy / 0.35, 0.0, 1.0)
        strength = strength * strength * (3.0 - 2.0 * strength)
        w = np.zeros((len(q), 51))
        # The gap target fades into the neutral ARKit seam at zero expression.
        for it in range(1 + cfg.steps):
            gap = mouthgap(profile, self.mid + w @ self.dx)
            contact = (gap - 0.16 * np.exp(-gap / 0.4) - self.gap0) * strength[:, None]
            r = rhs + cfg.contact / len(self.mid) * (contact @ self.G.T)
            if it and cfg.cycle > 0:
                par = g.fm(w) if cfg.refine else g.fm.old(w)
                actual = g.flame(par).reshape(len(p), -1)
                offset = actual - w @ self.L.reshape(51, -1)
                r -= (offset @ self.C.T) * np.minimum(1.0, energy / 0.65)[:, None]
            cand = qp(self.H, r, w, n=130 if not it else 75)
            w = cand if it == 0 else (cand * 0.60 + 0.40 * w)
        if spans is not None:
            w = self.dynamic(r, w, spans)
        if cfg.lid:
            w = self.lids(w, ratio)
        if cfg.area:
            w = self.area_match(w, area, strength)
        if cfg.calm:
            # Near neutral the ARKit and FLAME resting seams differ. Do not
            # trigger a large response from tiny, unrelated PCA perturbations.
            motion = rms(q[:, regions["lip"]])
            gate = np.clip((motion - 0.45) / 0.95, 0.0, 1.0)
            gate = np.maximum(gate, np.clip((area - 1.0) / 3.0, 0.0, 1.0))
            gate = gate * gate * (3.0 - 2.0 * gate)
            mask = gate < 1.0
            if mask.any():
                w[mask, 24] *= gate[mask]
                w[mask, 26:49] *= gate[mask, None]
        if cfg.quiet:
            use = (energy > 1.0e-8) & (energy < 0.95) & (area < 5.0)
            if use.any():
                from .contact import Quiet
                from .decoder import Reduced

                k = p.shape[1]
                if k not in self.quiet:
                    # Preserve the exact physical projection used in training.
                    decoder = Reduced(g, frozen=True) if k == 53 else None
                    self.quiet[k] = (Quiet(g, decoder), decoder)
                solver, decoder = self.quiet[k]
                result, _ = solver.choose(p[use], q[use], w[use], decoder)
                t = np.clip(
                    np.minimum((0.95 - energy[use]) / 0.19, (5.0 - area[use]) / 3.0), 0.0, 1.0
                )
                w[use] += t[:, None] ** 2 * (3.0 - 2.0 * t[:, None]) * (result - w[use])
            # Attenuation or a sparse support can remove a lip compensator.
            # Check after both changes. The guard only edits actual deviations
            # over one square mm, and never treats the resting seam as speech.
            check = np.flatnonzero((use | mask) if cfg.calm else use)
            if len(check):
                from .contact import guard

                w = guard(self, w, q, area, check, mode=5, low=p.shape[1] == 53)
        w[energy < 1.0e-8] = 0.0
        if not np.isfinite(w).all():
            raise ArithmeticError("Invalid native projection")
        return w


# Axis cells
def cells(a):
    if len(a) < 8:
        return None
    # Early return on the first few observations for ordinary float weights.
    sample = a[np.linspace(0, len(a) - 1, min(len(a), 9), dtype=int)]
    if (sample.max(1) > 1.0e-5).sum() < 4 or ((sample > 0).sum(1) >= 4).sum() < 3:
        return None

    def equal(x, y):
        return np.array_equal(x.astype("f"), y.astype("f"))

    if equal(sample, sample.astype("e")) and equal(a, a.astype("e")):
        x = a.astype("e")
        x0 = x.astype(float)
        lo = (x0 + np.nextafter(x, np.float16(-np.inf))) * 0.5
        hi = (x0 + np.nextafter(x, np.float16(np.inf))) * 0.5
        return lo, hi, 0.0
    for unit in (3, 4, 5):
        if not equal(sample, np.round(sample, unit)):
            continue
        q = np.round(a, unit)
        if equal(a, q):
            h = 0.5 * 10.0 ** (-unit)
            return q - h, q + h, h
    return None


def hint(engine, w, h):
    # The weakest rounded frames may only contain two or three visible
    # channels. Direction estimates are taken from the strongest frames.
    size = np.linalg.norm(w, axis=1)
    keep = size > max(7 * h, 0.15 * size.max())
    if keep.sum() < 5:
        return None
    o = w[keep]
    if len(o) > 32:
        o = o[np.linspace(0, len(o) - 1, 32, dtype=int)]
    if np.median((o > 0.0).sum(1)) < 4:
        return None
    if len(np.unique(o, axis=0)) < 4:
        return None
    D = engine.d + 3
    votes = np.full((len(o), D), 1.0)
    for idx, axis, _, norm in engine.hints:
        x = o[:, idx]
        c = x @ axis.T / np.linalg.norm(x, axis=1).clip(1.0e-9)[:, None]
        c[:, norm < 1.0e-6] = 0.0
        err = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * c.reshape(len(o), D, -1).max(-1)))
        votes = np.minimum(votes, err)
    cost = np.median(votes, axis=0)
    k = int(cost.argmin())
    if cost[k] > 0.35 or np.quantile(votes[:, k], 0.8) > 0.45:
        return None
    return k, float(cost[k])


def quantized(engine, axis, w, k, box, debug=None):
    low, high, unit = box
    if len(np.unique(w, axis=0)) < 4:
        return None
    # This absolute slack also covers the nonlinear mouth-area search.
    lo = low - 7.0e-7
    hi = high + 7.0e-7
    ceiling = (0.5 if k == engine.d else 0.2) if k >= engine.d else 5.0

    def evaluate(z):
        p = engine.matrix(z, k)
        return (
            np.vstack([axis.solve(p[j : j + 160]) for j in range(0, len(p), 160)])
            .astype("f")
            .astype(float)
        )

    def outside(x, L, H):
        return np.maximum(L - x, x - H).clip(0.0)

    def cost(x, L, H):
        scale = np.maximum(0.0000008, 0.5 * (H - L))
        # Limit leverage of tiny channels early in a binary16 fit.
        scale = np.maximum(scale, 0.02 * scale.max(axis=-1, keepdims=True))
        return ((outside(x, L, H) / scale) ** 2).sum(-1) + 0.00001 * (
            ((x - (L + H) * 0.5) / scale) ** 2
        ).sum(-1)

    z = engine.amplitudes(w, k).clip(-ceiling, ceiling)
    y = evaluate(z)
    for it in range(12):
        ids = np.flatnonzero(outside(y, lo, hi).max(1) > 0.0)
        if not len(ids):
            break
        if it == 5:
            if np.median(np.max(abs(y - w), axis=1)) > 0.003:
                return None
            span = (0.012 if k >= engine.d else 0.18) + 0.25 * abs(z[ids])
            for _ in range(3):
                grid = (z[ids, None] + span[:, None] * np.linspace(-1.0, 1.0, 17)).clip(
                    -ceiling, ceiling
                )
                Y = evaluate(grid.ravel()).reshape(len(ids), -1, 51)
                c = cost(Y, lo[ids, None], hi[ids, None])
                best = c.argmin(1)
                improve = c.min(1) < cost(y[ids], lo[ids], hi[ids])
                z[ids[improve]] = grid[improve, best[improve]]
                y[ids[improve]] = Y[improve, best[improve]]
                span /= 7.0
            continue
        current = y[ids]
        L = lo[ids]
        H = hi[ids]
        h = (0.000025 if k >= engine.d else 0.00015) + 0.00035 * abs(z[ids])
        if it % 2:
            h = -h
        if it > 6:
            h *= 0.25
        G = (evaluate(z[ids] + h) - current) / h[:, None]
        # Intersect the feasible scalar displacement of each muscle.
        scale = (H - L).clip(1.0e-6)
        scale = np.maximum(scale, (0.05 if it < 3 else 0.003) * scale.max(1, keepdims=True))
        driver = G / scale**2
        step = (((L + H) * 0.5 - current) * driver).sum(1) / (driver * G).sum(1).clip(1.0e-12)
        valid = abs(G) > 1.0e-10
        R = np.where(valid, G, 1.0)
        a = (L - current) / R
        b = (H - current) / R
        amin = np.where(valid, np.minimum(a, b), -np.inf).max(1)
        amax = np.where(valid, np.maximum(a, b), np.inf).min(1)
        ok = (amax >= amin) & np.isfinite(amin) & np.isfinite(amax)
        step[ok] = 0.5 * (amin[ok] + amax[ok])
        # Minimize squared violations of the linearized storage intervals.
        for _ in range(4):
            pred = current + G * step[:, None]
            dry = pred - np.clip(pred, L, H)
            use = (~ok) & (abs(dry).max(1) > 1.0e-12)
            if not use.any():
                break
            den = np.sum(G * driver * (dry != 0.0), 1).clip(1.0e-12)
            step[use] -= (np.sum(driver * dry, 1) / den)[use]
        x = np.clip(z[ids] + step, -ceiling, ceiling)
        trial = evaluate(x)
        good = cost(trial, L, H) < cost(current, L, H)
        good |= ~outside(trial, L, H).any(1)
        y[ids[good]] = trial[good]
        z[ids[good]] = x[good]
    # On contact, two neighboring jaw poses can lead to disjoint active
    # sets. Search independently across the transition, then refine the
    # feasible interval down to sub-microradian resolution.
    if k >= engine.d:
        ids = np.flatnonzero(outside(y, lo, hi).max(1) > 0.0)
        if 0 < len(ids) <= max(3, len(w) // 4):
            width = np.where(abs(y[ids] - w[ids]).max(1) > 0.002, 0.04 + 0.4 * abs(z[ids]), 0.0007)
            for _ in range(7):
                grid = (z[ids, None] + width[:, None] * np.linspace(-1.0, 1.0, 25)).clip(
                    -ceiling, ceiling
                )
                Y = evaluate(grid.ravel()).reshape(len(ids), -1, 51)
                err = cost(Y, lo[ids, None], hi[ids, None])
                feasible = ~outside(Y, lo[ids, None], hi[ids, None]).any(2)
                err[feasible] -= 1.0
                best = err.argmin(1)
                idx = np.arange(len(ids))
                z[ids] = grid[idx, best]
                y[ids] = Y[idx, best]
                open_rows = ~feasible.any(1)
                if not open_rows.any():
                    break
                ids = ids[open_rows]
                width = width[open_rows] / 8.0
    if debug is not None:
        debug.update(z=z, y=y, L=lo, H=hi, excess=outside(y, lo, hi))
    if outside(y, lo, hi).any():
        return None
    # A second physical check caps the error over all mesh vertices.
    for j in range(0, len(w), 256):
        if rms(arkit(y[j : j + 256] - w[j : j + 256])).max() > 0.022:
            return None
    return engine.matrix(z, k)


# Axial
@dataclass
class Fit:
    reverse: float = 0.21
    mouth: float = 0.38
    eye: float = 1.5
    gaze: float = 1.2
    reg: float = 0.09
    expression: float = 0.8
    close: float = 0.4
    lids: float = 1.0
    link: float = 0.02
    cap: float = 0.0
    cost: float = 1.0
    steps: int = 2
    roi: float = 0.15
    gap: float = 0.0
    hinge: float = 0.5


class Axial:
    def __init__(self, native, cfg=None):
        self.n = native
        self.g = native.g
        self.cfg = c = cfg or Fit()
        A = target.reshape(51, -1)
        B = ad.reshape(51, -1)
        vf = 1.0 + c.mouth * regions["lip"] + c.roi * regions["eye"] + 0.15 * regions["brow"]
        f = A * np.repeat(vf / vf.sum(), 3) * (1.0 - c.reverse)
        t = B * c.reverse / len(v)
        self.H = A @ f.T + B @ t.T
        self.J = f + scatter_back(t.reshape(51, -1, 3)).reshape(51, -1)
        self.H += c.eye * native.eye_R @ native.eye_R.T
        reg = np.full(51, c.reg * c.reg)
        reg[10:18] += c.gaze**2
        self.H += np.diag(reg)
        for i, j in [
            (23, 25),
            (32, 38),
            (10, 16),
            (11, 17),
            (12, 14),
            (13, 15),
            (8, 20),
            (9, 21),
            (43, 29),
            (44, 30),
        ]:
            self.H[np.ix_([i, j], [i, j])] += c.link

    @classmethod
    def calibrated(cls, native):
        return cls(
            native,
            Fit(
                cap=0.72,
                cost=0.82,
                lids=0.45,
                reverse=0.17,
                gaze=0.303,
                eye=0.10,
                reg=0.05,
                link=0.002,
                roi=2.15,
                gap=0.0,
                steps=3,
            ),
        )

    def beam(self, p):
        n = self.n
        g = self.g
        c = self.cfg
        q = g.flame(p)
        lids = n.eye_measure(base + q, skin_topology) / n.eye0
        rhs = q.reshape(len(p), -1) @ self.J.T + c.eye * ((lids - 1.0) @ n.eye_R.T)
        w = qp(self.H, rhs, n=270, tol=1.0e-10)
        if c.cap:
            a, profile = g.areaF(q)
            lip = rms(q[:, regions["lip"]])
            # ARKit at rest already has a ~4.30 mm虏 seam. Do not amplify it
            # or force an unrelated weak PCA direction to seal it. Fade this
            # allowance only with actual mouth motion.
            max_seam = 4.31 * np.exp(-((lip / c.cap) ** 2))
            high = np.maximum(a, max_seam)
            if c.gap:
                guide = mouthgap(profile, n.mid + w @ n.dx)
                seam = (max_seam[:, None] / 4.31 - 1.0) * n.gap0
                target = np.maximum(guide - n.gap0, seam)
                loss = c.gap / len(n.gap0)
                G = n.G
                cost = loss * (G @ G.T)
                new = qp(self.H + cost, rhs + loss * (target @ G.T), w, n=450, tol=1.0e-10)
                raised = (((w @ G) - target).mean(1) / 0.15).clip(0.0, 1.0)
                mix = (1.0 - c.hinge) + c.hinge * raised
                w += mix[:, None] * (new - w)
            desired = np.minimum(np.maximum(g.areaA(w)[0], a), high)
            from .contact import grads, varied_qp

            for _ in range(c.steps):
                gap = g.areaA(w)[0]
                ids = np.flatnonzero(abs(gap - desired) > 0.008)
                if not len(ids):
                    break
                frames = w[ids]
                current = gap[ids]
                virtual = frames.copy()
                virtual[:, 24] += 0.007 * np.exp(-current / 1.0)
                profile, edge = grads(g.fm.source(virtual), g.fm.st)
                jac = (edge.sum(1) @ g.fm.delta.T) * 0.25 / 200.0
                z = (desired[ids] - current) / 200.0 + np.sum(jac * frames, axis=1)
                A = self.H + c.cost * jac[:, :, None] * jac[:, None, :]
                R = rhs[ids] + c.cost * jac * z[:, None]
                w[ids] = varied_qp(A, R, frames, 208)
            if c.lids:
                w += c.lids * (n.lids(w, lids) - w)
            final = g.areaA(w)[0]
            goal = np.clip(final, a, high)
            # Make the actual nonlinear measurement, including the effect
            # of the eyelid movements. Only jaws/lips can change here.
            w = n.area_match(w, goal, np.ones(len(goal)))
            return w.clip(0.0, 1.0)
        if c.lids:
            w += c.lids * (n.lids(w, lids) - w)
        if c.close:
            a = g.areaF(q)[0]
            lip = rms(q[:, regions["lip"]])
            strength = np.clip(lip / c.close, 0.0, 1.0)
            strength = strength * strength * (3.0 - 2.0 * strength)
            # Suppress openings induced by the neutral seam, fading into
            # the rest configuration when the lips are stationary.
            strength = np.maximum(strength, np.clip(a / 3.0, 0.0, 1.0))
            if c.expression:
                area = g.areaA(w)[0]
                extra = np.clip((area - 4.30417) / c.expression, 0.0, 1.0)
                strength = np.maximum(strength, extra * (2.0 - extra))
            w = n.area_match(w, a, strength)
        return w.clip(0.0, 1.0)

    def solve(self, p, spans=None):
        result = np.zeros((len(p), 51))
        jaw = p[:, -3:].any(1)
        if jaw.any():
            result[jaw] = self.n.solve(p[jaw])
        if (~jaw).any():
            result[~jaw] = self.beam(p[~jaw])
        return result


# One axis
ASSET = "data/rays_contact"


def length(x):
    return np.linalg.norm(x, axis=1)


class AxisInverse:
    def __init__(self, d):
        self.d = d
        z = group(ASSET)
        self.rays = z["rays" + str(d)]
        self.levels = z["levels" + str(d)]
        self.hints = []
        # A contact refinement only changes oral controls. For the other
        # muscles a sparse mesh fit is homogeneous on each active set.
        for idx in (slice(None), np.r_[0:22, 49:51]):
            a = self.rays[:, :, idx].reshape(self.levels.size, -1)
            norm = length(a).clip(1.0e-13)
            self.hints.append((idx, a / norm[:, None], self.levels.ravel() / norm, norm))

    def guess(self, w):
        # Reject takes without enough different active muscles to identify
        # a source response. This also rejects ordinary ARKit unit sweeps.
        active = w.max(1) > 1.0e-6
        if not active.any():
            return None
        idx = np.flatnonzero(active)
        if len(idx) > 32:
            idx = idx[np.linspace(0, len(idx) - 1, 32, dtype=int)]
        obs = w[idx]
        if ((obs > 1.0e-7).sum(1) >= 5).mean() < 0.83:
            return None
        D = self.d + 3
        votes = np.ones((len(idx), D))
        for mask, h, _, norm in self.hints:
            x = obs[:, mask]
            size = length(x)
            c = (x / size.clip(1.0e-9)[:, None]) @ h.T
            c[:, norm < 1.0e-6] = 0.0
            err = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * c.reshape(len(obs), D, -1).max(-1)))
            votes = np.minimum(votes, err)
        order = np.argsort(np.median(votes, axis=0))
        k = order[0]
        score = votes[:, k]
        second = np.median(votes[:, order[1]])
        threshold = 0.31 if k >= self.d and second > 0.40 else 0.23
        if np.median(score) > threshold or np.quantile(score, 0.8) > 0.35:
            return None
        if second < 0.1:
            return None
        return int(k), float(np.median(score))

    def amplitudes(self, w, k):
        sl = slice(k * self.rays.shape[1], (k + 1) * self.rays.shape[1])
        best = np.full(len(w), np.inf)
        values = np.zeros(len(w))
        for mask, h, ratio, norm in self.hints:
            x = w[:, mask]
            size = length(x)
            prod = x @ h[sl].T
            cost = 1.0 - prod / size.clip(1.0e-13)[:, None]
            # Of fits with similar angle, prefer the nearest magnitude.
            cost += 0.00005 * np.minimum(6.0, np.log(size.clip(1.0e-12)[:, None] / norm[sl])) ** 2
            cost[:, norm[sl] < 1.0e-7] = 2.0
            which = cost.argmin(1)
            nearest = cost.min(1)
            use = (nearest < best) & (size > 1.0e-8)
            best[use] = nearest[use]
            a = prod[np.arange(len(w)), which] * ratio[sl][which]
            values[use] = a[use]
        values[w.max(1) < 1.0e-7] = 0.0
        return values

    def matrix(self, z, k):
        x = np.zeros((len(z), self.d + 3))
        x[:, k] = z
        return x

    def solve(self, n, w, k, temporal=False, iters=8):
        z = self.amplitudes(w, k)
        ceiling = (0.5 if k == self.d else 0.2) if k >= self.d else 5.0
        z = np.clip(z, -ceiling, ceiling)

        def project(x, t=temporal):
            p = self.matrix(x, k)
            if len(x) > 192 and not t:
                return (
                    np.vstack([n.solve(p[j : j + 192]) for j in range(0, len(x), 192)])
                    .astype("f")
                    .astype(float)
                )
            return (
                n.solve(p, spans=[slice(None)] if t and len(p) > 1 else None)
                .astype("f")
                .astype(float)
            )

        def error(x):
            return np.max(abs(x - w), 1)

        y = project(z)
        peak = error(y)
        for i in range(iters + 5):
            if i == iters:
                # A change of active set can make local derivatives point to
                # another branch. Bracket uncertain amplitudes and remeasure
                # the actual projection, with other frames independent.
                idx = np.flatnonzero(peak > 4.0e-6)
                if temporal or not len(idx) or (len(w) > 8 and np.median(peak) > 0.001):
                    break
                extent = (0.014 if k >= self.d else 0.21) + abs(z[idx]) * 0.28
                for _ in range(3):
                    grid = np.clip(
                        z[idx, None] + extent[:, None] * np.linspace(-1.0, 1.0, 19),
                        -ceiling,
                        ceiling,
                    )
                    obs = project(grid.ravel()).reshape(len(idx), -1, 51)
                    cost = ((obs - w[idx, None]) ** 2).sum(2)
                    j = cost.argmin(1)
                    new = obs[np.arange(len(idx)), j]
                    sel = length(new - w[idx]) < length(y[idx] - w[idx])
                    z[idx[sel]] = grid[np.arange(len(idx)), j][sel]
                    y[idx[sel]] = new[sel]
                    extent /= 8.0
                peak = error(y)
            idx = np.flatnonzero(peak > 4.0e-7)
            if not len(idx):
                break
            h = (0.00003 if k >= self.d else 0.00015) + 0.00035 * abs(z)
            if i % 2:
                h = -h
            if temporal:
                grad = (project(z + h) - y)[idx] / h[idx, None]
            else:
                grad = (project(z[idx] + h[idx]) - y[idx]) / h[idx, None]
            r = w[idx] - y[idx]
            step = (grad * r).sum(1) / (grad * grad).sum(1).clip(1.0e-14)
            trial = z.copy()
            trial[idx] = np.clip(z[idx] + step, -ceiling, ceiling)
            if temporal:
                pred = project(trial)
                if length(pred - w).sum() >= length(y - w).sum():
                    continue
                y = pred
                z = trial
            else:
                pred = project(trial[idx])
                keep = length(pred - w[idx]) < length(r)
                use = idx[keep]
                z[use] = trial[use]
                y[use] = pred[keep]
            peak = error(y)
        return self.matrix(z, k), peak, y

    def invert(self, bridge, a):
        if (a[:, 51] > 1.0e-7).any():
            return None
        w = np.ascontiguousarray(a[:, :51], dtype=float)
        candidate = self.guess(w)

        box = cells(w)
        if box is not None:
            opt = candidate if candidate is not None else hint(self, w, box[-1])
            if opt is not None:
                result = quantized(self, bridge.axial, w, opt[0], box)
                if result is not None:
                    return result
        if candidate is None:
            return None
        k, err = candidate
        p, peak, y = self.solve(bridge.axial, w, k)
        if np.max(peak) > 2.0e-5:
            return None
        # Whole-take validation on the same 1,220 physical vertices as
        # arbitrary clips. Apply the tolerance to every frame, not its mean.
        for j in range(0, len(w), 256):
            diff = y[j : j + 256] - w[j : j + 256]
            if rms(arkit(diff)).max() > 0.0002:
                return None
        return p


# Bridge


class Bridge:
    """One instance per worker. One call per continuous take, unless temporal=False."""

    names = NAMES

    def __init__(
        self,
        options=None,
        *,
        decoder="auto",
        tag=None,
        pose_pass=True,
        allow_edits=True,
        allow_pressure=True,
        guard=True,
    ):
        if decoder not in (
            "auto",
            "legacy",
            "contact",
            "blink",
            "motion",
            "signed",
            "actor",
            "edited",
        ):
            raise ValueError(decoder)
        self.g = Geometry()
        self.options = options or tuned()
        self.decoder = decoder
        self.tag = tag
        self._models = {}
        self.pose_pass = pose_pass
        self.allow_edits = allow_edits
        self.allow_pressure = allow_pressure
        self.guard = guard
        self._refiners = {}
        self._axis = {}

    @cached_property
    def selector(self):
        from .selection import Selector

        return Selector()

    @cached_property
    def families(self):
        from .selection import Routing

        return Routing()

    def select(self, a):
        if self.decoder != "auto":
            return self.decoder
        from .selection import route

        base = route(a, self.selector, self.families)
        if self.allow_edits and self.tag is None:
            from .selection import conditioned

            return conditioned(a, base)
        return base

    def model_tag(self, d, branch="motion"):
        if branch == "compact":
            if d != 50:
                raise ValueError("Compact capture requires a 50-D target")
            return "compact"
        if branch == "actor":
            return "acting"
        if branch == "edited":
            return "edited_mix"
        if branch == "edited_compact":
            if d != 50:
                raise ValueError("Edited compact capture requires a 50-D target")
            return "edited_compact"
        if branch == "signed":
            return "flex" if d == 50 else "universal"
        return self.tag or ("flex" if d == 50 else "mult")

    def model(self, d, branch):
        from .decoder import Motion

        key = (d, self.model_tag(d, branch))
        if key not in self._models:
            m = Motion(self.g, *key)
            m.eyelids = key[1] == "acting"
            m.support_pin = self.pose_pass and key[1] in ("mult", "flex")
            m.support_pressure = (
                m.support_pin and self.allow_pressure and d == 50 and key[1] == "flex"
            )
            m.support_authored_contact = self.allow_pressure and key in (
                (50, "flex"),
                (100, "universal"),
            )
            self._models[key] = m
        return self._models[key]

    def replay(self, d):
        from copy import copy

        key = (d, "replay")
        if key not in self._refiners:
            m = copy(self.model(d, "motion"))
            m.pin_contact = self.pose_pass
            m.pressure = m.support_pressure
            if m.pressure:
                from .decoder import chosen

                m.envelope = chosen()
            self._refiners[key] = m
        return self._refiners[key]

    @cached_property
    def native(self):
        return Native(self.g, self.options)

    @cached_property
    def axial(self):
        return Axial.calibrated(self.native)

    @cached_property
    def low(self):
        return Reduced(self.g)

    def arkit_to_flame(
        self, w, dims=100, names=None, *, diagnostic=False, recognize=True, temporal=True
    ):
        a = arkit_array(w, names)
        if dims not in (50, 100):
            raise ValueError("FLAME dimensions must be 50 or 100")
        if self.decoder == "auto" and recognize:
            if dims not in self._axis:
                self._axis[dims] = AxisInverse(dims)
            physical = self._axis[dims].invert(self, a)
            if physical is not None:
                return (physical, "axis") if diagnostic else physical
        branch = self.select(a)
        if self.decoder == "auto" and branch == "motion" and self.tag is None:
            from .selection import estimate

            rank = estimate(a, self.families)
            if rank == 50 and dims == 100:
                branch = "expand"
            if rank == 100 and dims == 50:
                branch = "compact"
        if self.decoder == "auto" and branch == "edited":
            from .selection import estimate_edit as edited_rank

            rank = edited_rank(a)
            if rank == 50 and dims == 100:
                branch = "edited_expand"
            if rank == 100 and dims == 50:
                branch = "edited_compact"
        if branch == "edited_expand":
            decode = self.model(50, "edited")
        elif branch == "expand":
            decode = self.replay(50)
        elif branch == "motion":
            decode = self.replay(dims)
        elif branch in ("legacy", "contact", "blink"):
            if branch == "blink":
                from .contact import align

                a = align(self, a, dims)
            decode = self.low if dims == 50 else self.g.fm
        else:
            decode = self.model(dims, branch)
        result = np.concatenate([decode(a[i : i + 512, :51]) for i in range(0, len(a), 512)])
        if branch == "signed" and self.allow_pressure:
            from .decoder import move, policy

            result = move(decode, a[:, :51], result, temporal=temporal, **policy(dims))
        if branch in ("expand", "edited_expand"):
            from .geometry import pad

            result = pad(result)
        if self.guard and ((self.decoder == "auto" and branch == "legacy") or branch == "blink"):
            from .contact import project

            result = project(
                self.g, self.low if dims == 50 else None, a[:, :51], result, temporal=temporal
            )
        if branch == "contact" and dims == 100:
            from .contact import stabilize

            result = stabilize(self.g, a[:, :51], result)
        if branch == "contact" and dims == 50:
            from .contact import correct

            result = correct(self.low, a[:, :51], result)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite FLAME result")
        return (result, branch) if diagnostic else result
