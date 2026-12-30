"""FLAME descriptors, 4725-frame RBF inference and oral/eyelid refinement."""

from contextlib import contextmanager

import numba
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from .kernels import eye_measure, measure_batch, solve_batch

# Geometry
from . import NAMES, WEIGHTS
from ._weights import group

_data = group("data/geometry")
base, v, ad, rev, weights = (_data[k] for k in ("base", "v", "ad", "rev", "weights"))
skin_topology = (base,) + tuple(_data["f" + str(i)] for i in range(3))
source_topology = (v,) + tuple(_data["a" + str(i)] for i in range(3))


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


def backward_mesh(q):
    return (q[..., rev, :] * weights[..., None]).sum(-2)


class Geometry:
    def __init__(self):
        for k in ("shape", "pose", "offset", "joint", "jaw", "src", "delta", "fi", "G"):
            setattr(self, k, _data[k])
        self.ft = tuple(_data["ft" + str(i)] for i in range(4))
        self.st = tuple(_data["st" + str(i)] for i in range(4))
        self.eye0 = eye_measure(base[None], skin_topology)[0]
        self.eye1 = eye_measure(v[None], source_topology)[0]
        self.eye_R = (eye_measure(v + 0.20 * ad, source_topology) / self.eye1 - 1.0) / 0.20

    def source(self, w):
        return (w @ self.delta).reshape(len(w), -1, 2) + self.src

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
        return measure_batch(
            np.ascontiguousarray((q[:, self.fi] + base[self.fi])[:, :, :2]), self.ft
        )

    def areaA(self, w):
        return measure_batch(self.source(w[:, :51]), self.st)

    def lids(self, w, ratio):
        out = w.copy()
        for _ in range(2):
            now = eye_measure(arkit(out) + v, source_topology) / self.eye1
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
        fm = self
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
            # Search parameter is in mm-scale units, derivative typically 30-50 mm².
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


# Optimize
# Preserve gaze, brows, cheeks, nose, tongue, jaw translation, smile and frown.
MOUTH = np.array([24, 26, 31, 33, 34, 35, 36, 37, 39, 40, 41, 42, 45, 46, 47, 48])
SCALE = np.array(
    [
        0.042,
        0.060,
        0.035,
        0.090,
        0.052,
        0.032,
        0.032,
        0.038,
        0.048,
        0.045,
        0.051,
        0.050,
        0.045,
        0.045,
        0.075,
        0.075,
    ]
)
SCALE[4] = SCALE[3]
LID = [8, 9, 20, 21]


def profile(x):
    # Bin adjacent 0.25 mm rays; keep asymmetric changes while reducing noise close to the corners.
    return x.reshape(len(x), 40, 8).mean(2, dtype=float)[:, 4:-4]


class Joint:
    def __init__(self):
        self.g = Geometry()

        x, y, z = v.T
        self.lip = (abs(x) < 25) & (y < -35) & (y > -54)
        self.mask = (abs(x) < 32) & (y < -27) & (y > -62)
        self.lipD = ad[MOUTH][:, self.mask].reshape(len(MOUTH), -1) * SCALE[:, None]
        self.whole = ad[MOUTH].reshape(len(MOUTH), -1) * SCALE[:, None]

    def refine(self, p, prior, fps):
        g = self.g
        q = g.flame(p)
        area, pf = g.areaF(q)
        ratio = eye_measure(q + base, skin_topology) / g.eye0
        seed = prior[:, :51].copy()
        # Derive both the local target and desired aperture from FLAME, from the source mesh.
        B = self.lipD
        count = self.mask.sum()
        weights = np.tile([0.075, 0.16, 0.065], count)
        diff = (backward_mesh(q) - arkit(seed))[:, self.mask].reshape(len(q), -1)
        # Resist fitting slow reconstruction offsets. Give the changing lip motion more weight.
        change = diff - gaussian_filter1d(diff, 0.145 * fps, axis=0, mode="nearest")
        rhs0 = ((diff + 0.94 * change) * weights) @ B.T / count
        K = (
            np.eye(len(MOUTH)) * 0.15
            + 0.57 * B @ B.T / count
            + 0.50 * self.whole @ self.whole.T / len(v)
        )
        K += (B * weights) @ B.T / count
        # Smooth corrections, rather than the expression itself, with explicit shot boundaries.
        S = (0.34 * K + 0.18 * np.eye(len(MOUTH))) * (fps / 30) ** 2
        T = (0.17 * K + 0.07 * np.eye(len(MOUTH))) * (fps / 30) ** 4
        bounds = list(
            zip((-seed[:, MOUTH] / SCALE).ravel(), ((1 - seed[:, MOUTH]) / SCALE).ravel())
        )
        u = np.zeros((len(q), len(MOUTH)))
        w = seed.copy()
        target_gap = profile(pf)
        for step in range(4):
            a, gap = g.areaA(w)
            # Local Gauss-Newton model using the actual visible lip contours.
            y = np.column_stack([profile(gap), a / 40.0])
            target_y = np.column_stack([target_gap, area / 40.0])
            J = np.empty((len(q), len(MOUTH), y.shape[1]))
            for j, k in enumerate(MOUTH):
                direction = np.where(w[:, k] > 0.5, -0.065, 0.065)
                test = w.copy()
                test[:, k] += direction * SCALE[j]
                at, pt = g.areaA(test)
                J[:, j, :] = (np.column_stack([profile(pt), at / 40.0]) - y) / direction[:, None]
            # The visual prior dominates non-contact shape. The area constraint acts on the whole seam.
            conf = np.full(y.shape, 0.68 / target_gap.shape[1])
            conf[:, -1] = 5.0 + step * 2.0
            residual = target_y - y + np.einsum("tf,tfr->tr", u, J)
            rhs = rhs0 + np.einsum("tr,tfr->tf", conf * residual, J)
            H = K + np.matmul(J * conf[:, None], J.transpose(0, 2, 1))

            def obj(z):
                b = z.reshape(u.shape)
                grad = np.einsum("tij,tj->ti", H, b)
                value = 0.5 * (b * grad).sum() - (rhs * b).sum()
                grad -= rhs
                for d, C in [(1, S), (2, T)]:
                    delta = np.diff(b, d, axis=0)
                    t = delta @ C
                    value += 0.5 * (delta * t).sum()
                    if d == 1:
                        grad[1:] += t
                        grad[:-1] -= t
                    else:
                        grad[2:] += t
                        grad[1:-1] -= 2 * t
                        grad[:-2] += t
                return value, grad.ravel()

            sol = minimize(
                obj,
                u.ravel(),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options=dict(maxiter=100, ftol=2e-9, gtol=1e-6),
            )
            if not np.isfinite(sol.fun) or sol.status not in (0, 1):
                raise RuntimeError(sol.message)
            u = 0.20 * u + 0.80 * sol.x.reshape(u.shape)
            w[:, MOUTH] = np.clip(seed[:, MOUTH] + u * SCALE, 0, 1)
        # Match each eye relative to its own neutral, relax antagonists before adding blink/wide.
        for _ in range(2):
            w = g.lids(w, ratio)
        # Correct the small nonlinear remainder including narrow contact states.
        w = g.area_match(w, area, 1.0)
        out = np.column_stack((w, prior[:, 51]))
        keep = np.setdiff1d(np.arange(52), [*MOUTH, *LID])
        assert np.array_equal(out[:, keep], prior[:, keep]) and 0 <= out.min() <= out.max() <= 1
        return out


def features(model, p):
    # Fixed scaling in mm. No test-fitted PCA, whitening or normalization across subjects.
    p = pad(p)
    q = model.g.flame(p)
    a, prof = model.g.areaF(q)
    eye = eye_measure(q + base, skin_topology) / model.g.eye0
    s = p.copy()
    s[:, -3:] = 0
    expr = model.g.flame(s)
    x, y, z = base.T
    mouth = (abs(x) < 32) & (y < -27) & (y > -62)
    lid = (abs(x) > 11) & (abs(x) < 48) & (y > 8) & (y < 33)
    brow = (abs(x) < 52) & (y >= 33) & (y < 55)

    def part(m, pos, scale):
        return pos[:, m].reshape(len(q), -1) / (scale * np.sqrt(m.sum()))

    gaps = profile(prof) / np.sqrt(32)
    low = np.column_stack(
        [
            part(mouth, q, 5),
            part(mouth, expr, 3),
            gaps / 7,
            a / 650,
            p[:, -3:] / [0.26, 0.075, 0.075],
        ]
    )
    high = np.column_stack([part(lid, q, 1.6), part(brow, q, 2.1), (eye - 1) / 0.42])
    central = part((abs(x) < 48) & (y >= -27) & (y <= 8), q, 2)
    geom = [
        np.column_stack([low, 0.33 * central, 0.12 * high]),
        np.column_stack([high, 0.22 * central, 0.07 * low]),
    ]
    return geom


# Model
_UPPER = np.r_[0:5, 6:22]
GROUPS = (np.setdiff1d(np.arange(52), _UPPER), _UPPER)
DEFAULT = WEIGHTS / "flame_to_arkit.npz"


@contextmanager
def cpu_limits():
    previous = numba.get_num_threads()
    numba.set_num_threads(min(4, previous))
    try:
        with threadpool_limits(limits=2, user_api="blas"):
            yield
    finally:
        numba.set_num_threads(previous)


def parameters(exp, jaw=None):
    x = np.atleast_2d(np.asarray(exp, dtype=np.float64))
    if x.ndim != 2 or not len(x) or x.shape[1] not in (50, 53, 100, 103):
        raise ValueError("Expected nonempty T x (50, 53, 100 or 103) FLAME array")
    if jaw is not None:
        jaw = np.atleast_2d(np.asarray(jaw, dtype=np.float64))
        if jaw.shape != (len(x), 3):
            raise ValueError("Jaw must have three axis-angle components per frame")
    if x.shape[1] in (50, 100):
        x = np.column_stack([x, jaw if jaw is not None else np.zeros((len(x), 3))])
    elif jaw is not None and not np.allclose(x[:, -3:], jaw):
        raise ValueError("Packed and explicit jaw rotations disagree")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite expression or jaw")
    return np.ascontiguousarray(x)


class Converter:
    """Reuse one converter for multiple clips. One call per continuous shot."""

    names = NAMES

    def __init__(self, model=DEFAULT):
        with np.load(model, allow_pickle=False) as f:
            if int(f["format"]) != 1 or tuple(f["names"]) != NAMES:
                raise ValueError("Incompatible model or channel order")
            self.training_frames = int(f["frames"])
            self.kernels = [
                tuple(
                    f[str(i) + name]
                    for name in ("projection", "centers", "norm", "scale", "alpha", "bias")
                )
                for i in range(2)
            ]
        with cpu_limits():
            self.joint = Joint()

    def _predict(self, p, fps):
        y = np.empty((len(p), 52))
        for start in range(0, len(p), 256):
            sl = slice(start, start + 256)
            parts = features(self.joint, p[sl])
            for x, cols, kernel in zip(parts, GROUPS, self.kernels):
                projection, centers, norm, scale, alpha, bias = kernel
                # Keep the full norm, including components outside the fitted span.
                cross = (x @ projection) @ centers.T
                distances = np.maximum(0.0, (x * x).sum(1)[:, None] + norm - 2 * cross)
                y[sl, cols] = bias + np.exp(-distances / scale) @ alpha
        return gaussian_filter1d(y.clip(0.0, 1.0), 0.013 * fps, axis=0, mode="nearest").clip(
            0.0, 1.0
        )

    def convert(self, exp, jaw=None, *, fps, refine=True, return_direct=False):
        """Return T x 52 weights. If return_direct, return (result, prior)."""
        p = parameters(exp, jaw)
        fps = float(fps)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("A positive source FPS is required")
        with cpu_limits():
            prior = self._predict(p, fps)
            result = prior.copy()
            if refine:
                # Use context at long-sequence boundaries, without repeating frames.
                halo = min(128, max(24, int(np.ceil(fps))))
                for start in range(0, len(p), 512):
                    end = min(len(p), start + 512)
                    a, b = max(0, start - halo), min(len(p), end + halo)
                    block = self.joint.refine(p[a:b], prior[a:b], fps)
                    result[start:end] = block[start - a : end - a]
        if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
            raise ArithmeticError("Invalid ARKit prediction")
        return (result, prior) if return_direct else result
