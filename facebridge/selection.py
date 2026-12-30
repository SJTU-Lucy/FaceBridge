"""Sequence-level selection of a calibrated decoder."""

from functools import lru_cache

import numba as nb
import numpy as np
from scipy.special import expit, softmax

from ._weights import group

# Selector
PATH = "data/domain"

MIN_FRACTION = 0.75


def inputs(w):
    # Include both amplitude and the activation pattern of each muscle.
    a = np.clip(w[:, :51].astype("d"), 0.0, 1.0)
    return np.column_stack([a, np.tanh(a * 32.0)])


class Selector:
    def __init__(self):
        m = group(PATH)
        for k in m:
            setattr(self, k, m[k].astype(float))

    def probability(self, w):
        x = inputs(w)
        for i in range(3):
            x = x @ getattr(self, f"W{i}") + getattr(self, f"b{i}")
            if i < 2:
                x *= expit(x)
        return expit(x[:, 0])

    def fraction(self, w):
        # A continuous take uses one model, regardless of temporary closures.
        # Do not infer the native capture distribution from a single weak pose.
        support = (w[:, :51] > 0.0002).sum(1)
        active = (w[:, :51].sum(1) > 0.5) & (support > 7)
        if not active.any():
            return 0.0
        return float(np.mean(self.probability(w[active]) > 0.985))

    def choose(self, w):
        return self.fraction(w) >= MIN_FRACTION


# Routing
FILE = "data/families"

TYPES = ["arkit", "actor", "captured50", "captured100", "procedural"]


class Routing:
    def __init__(self):
        z = group(FILE)
        self.layers = [
            (z["W" + str(i)].astype(float), z["b" + str(i)].astype(float)) for i in range(3)
        ]

    def probability(self, w):
        a = inputs(w)
        for i, (W, b) in enumerate(self.layers):
            a = a @ W + b
            if i < 2:
                a *= expit(a)
        return softmax(a, axis=1)

    def confidence(self, w):
        active = ((w[:, :51] > 0.0002).sum(1) > 7) & (w[:, :51].sum(1) > 0.5)
        if not active.any():
            return np.zeros(len(TYPES))
        prob = self.probability(w[active])
        return (prob > 0.975).mean(0)

    @staticmethod
    def resolve(w, z):
        # Broad, rapidly varying acting poses may include frames resembling
        # ordinary tracking data. A stronger fraction is needed for quiet
        # clips. One-dimensional sweeps must stay on the base mapping.
        if z[1] < 0.20 and z[4] < 0.60:
            return "default"
        active = ((w[:, :51] > 0.0002).sum(1) > 7) & (w[:, :51].sum(1) > 0.5)
        a = w[active, :51].astype(float)
        if len(a) < 8:
            return "default"
        s = np.linalg.svd(a, compute_uv=False)
        rest = np.sum(s[2:] ** 2) / np.sum(s**2)
        if z[1] > 0.72 or (z[1] >= 0.20 and rest > 0.05):
            return "actor"
        if z[4] > 0.85 and rest > 0.0006 or z[4] >= 0.60 and rest > 0.05:
            return "signed"
        return "default"

    def choose(self, w):
        return self.resolve(w, self.confidence(w))

    def actor(self, w):
        return self.choose(w) == "actor"

    def synthetic(self, w):
        return self.choose(w) == "signed"


# Pose prior
POSE_PATH = "data/pose_prior"


def features(w):
    a = np.array(w[:, :51], dtype="f", copy=True)
    np.clip(a, 0.0, 1.0, out=a)
    scale = np.linalg.norm(a, axis=1, keepdims=True).clip(min=0.006)
    mag = np.tanh(10.0 * a)
    on = np.tanh(1800.0 * a)
    normalized = a / scale
    i = np.r_[
        0,
        3,
        6,
        8,
        10,
        12,
        14,
        16,
        18,
        20,
        27,
        29,
        33,
        35,
        39,
        41,
        43,
        45,
        47,
        49,
        8,
        9,
        10,
        11,
        12,
        13,
        23,
        32,
        43,
        44,
        24,
        11,
        10,
        12,
        14,
        33,
        34,
    ]
    j = np.r_[
        1,
        4,
        7,
        9,
        11,
        13,
        15,
        17,
        19,
        21,
        28,
        30,
        34,
        36,
        40,
        42,
        44,
        46,
        48,
        50,
        20,
        21,
        16,
        17,
        14,
        15,
        25,
        38,
        29,
        30,
        26,
        14,
        15,
        16,
        10,
        47,
        48,
    ]
    x, y = normalized[:, i], normalized[:, j]
    symmetry = (x - y) / (x + y + 0.01)
    overlap = np.minimum(x, y) / (np.maximum(x, y) + 0.008)
    # Include low-activation shape and within-region concentration.
    pooled = []
    for j in [slice(None), slice(0, 8), slice(8, 22), slice(10, 18), slice(22, 27), slice(27, 49)]:
        pt = normalized[:, j]
        pooled.extend((on[:, j].mean(1), mag[:, j].mean(1), pt.max(1), np.sum(pt * pt, axis=1)))
    u = np.column_stack(pooled)
    return np.column_stack(
        (
            on - 0.45,
            mag,
            normalized * 2.0,
            symmetry,
            overlap,
            np.sqrt(np.maximum(0.0, x * y)) * 2.0,
            (u - 0.35) * 2.0,
            np.log1p(scale),
        )
    ).astype("f", copy=False)


class Pose:
    def __init__(self, path=POSE_PATH):
        data = group(path)
        self.layers = [(data[f"W{k}"], data[f"b{k}"]) for k in range(3)]

    def probability(self, a):
        z = features(a)
        for j, (W, b) in enumerate(self.layers):
            z = z @ W + b
            if j < 2:
                np.maximum(z, 0, out=z)
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)


# Rig prior


RIG_MODEL = "short/rig_prior/calibration"


def rig_inputs(weights):
    v = np.clip(weights[:, :51], 0.0, 1.0).astype("f")
    v = np.where(v < 0.0002, 0.0, v)
    total = np.maximum(0.01, v.sum(1, keepdims=True))
    mag = v / total
    parts = [v, mag]
    i = np.r_[
        0,
        3,
        6,
        8,
        10,
        12,
        14,
        16,
        18,
        20,
        27,
        29,
        33,
        35,
        39,
        41,
        43,
        45,
        47,
        49,
        8,
        9,
        10,
        11,
        12,
        13,
        23,
        32,
        43,
        44,
        24,
        11,
        10,
        12,
        14,
        33,
        34,
    ]
    j = np.r_[
        1,
        4,
        7,
        9,
        11,
        13,
        15,
        17,
        19,
        21,
        28,
        30,
        34,
        36,
        40,
        42,
        44,
        46,
        48,
        50,
        20,
        21,
        16,
        17,
        14,
        15,
        25,
        38,
        29,
        30,
        26,
        14,
        15,
        16,
        10,
        47,
        48,
    ]
    a, b = mag[:, i], mag[:, j]
    parts += [abs(a - b) / (a + b + 0.001), np.minimum(a, b)]
    movement = []
    for pair in (v[:, :10], v[:, 10:18], v[:, 18:22], v[:, 22:27], v[:, 27:49], v):
        d = np.sort(pair, axis=1)
        for t in [0.0002, 0.002, 0.014, 0.09]:
            movement.append((pair > t).mean(1))
        mass = np.maximum(0.002, pair.sum(1))
        movement.extend(
            (
                np.linalg.norm(pair, axis=1) / mass,
                d[:, -2] / mass,
                d[:, -1] / mass,
                np.square(d).sum(1),
                np.mean(np.sqrt(d), axis=1),
            )
        )
    return np.column_stack([*parts, np.column_stack(movement)]).astype("f", copy=False)


@nb.njit(cache=True)
def evaluate(x, base, feature, threshold, left, right, leaf):
    out = np.empty(len(x), np.float64)
    for row in range(len(x)):
        total = base
        for tree in range(len(feature)):
            i = 0
            while feature[tree, i] >= 0:
                k = feature[tree, i]
                i = left[tree, i] if x[row, k] <= threshold[tree, i] else right[tree, i]
            total += leaf[tree, i]
        out[row] = total
    return out


@lru_cache(maxsize=3)
def load(path=RIG_MODEL):
    z = group(path)
    return float(z["base"]), z["feature"], z["threshold"], z["lt"], z["gt"], z["leaf"]


def confidence(w, path=RIG_MODEL):
    raw = evaluate(rig_inputs(w), *load(path))
    return 1.0 / (1.0 + np.exp(-raw))


# Rig consensus
def pool(u, v):
    # Agreement between two independently fitted views. Disagreement in
    # either direction is treated conservatively for isolated poses.
    den = np.sqrt(np.maximum(0.0, u * v))
    score = den / (den + np.sqrt(np.maximum(0.0, (1.0 - u) * (1.0 - v))) + 1.0e-15)
    support = (np.minimum(u, v) > 0.75) & (np.maximum(u, v) > 0.999)
    return score, support


def rig_observations(active, u, v):
    q, confirmed = pool(u, v)
    return np.column_stack([np.ones(len(q)), active * q, active * (q > 0.90), active * confirmed])


def voting(x, active):
    u = np.zeros(len(x))
    v = np.zeros_like(u)
    j = np.flatnonzero(active)
    if len(j):
        a = x[j, :51]
        u[j] = confidence(a)
        r = np.flatnonzero(u[j] > 0.025)
        if len(r):
            v[j[r]] = confidence(a[r], "short/rig_prior/supplement")
    return rig_observations(active, u, v)


def supplement(label, active, votes):
    n = active
    length, total, strong, confirmed = votes.T
    mean = total / np.maximum(1.0, n)
    yes = strong / np.maximum(1.0, n)
    # Keep explicit capture and signed evidence intact. Only reconsider
    # the default mapping with strong evidence
    # across the active portion of a short window.
    good = (
        (mean > 0.998)
        | (confirmed == n)
        | ((n >= 4) & (mean > 0.95) & (yes >= 0.75))
        | ((n >= 8) & (mean > 0.86) & (yes >= 0.70))
    )
    return np.where((label == 0) & (length <= 64) & (n > 0.70 * length) & good, 1, label)


# Rank controls
def estimate(a, families, details=False):
    a = np.asarray(a)[:, :51]
    v = a[((a > 0.0002).sum(1) > 7) & (a.sum(1) > 0.5)]
    cue = np.zeros(5)
    family = np.zeros(5)
    mean = np.zeros(5)
    for j in range(0, len(v), 1536):
        x = v[j : j + 1536]
        cue += support().probability(x).sum(0)
        values = families.probability(x)
        family += (values > 0.975).sum(0)
        mean += values.sum(0)
    cue /= max(1, len(v))
    family /= max(1, len(v))
    mean /= max(1, len(v))
    low = cue[2] > 0.55 and family[2] > 0.25
    high = cue[3] > 0.55 and family[3] > 0.25
    # In short clips agreement can be diffuse. A confident vote together
    # with unopposed support from the independent detector is sufficient.
    if not (low or high):
        low = cue[2] > 0.93 and mean[2] > 0.25 and mean[3] < 0.02
        high = cue[3] > 0.93 and mean[3] > 0.25 and mean[2] < 0.02
    rank = 50 if low else 100 if high else None
    if details:
        return rank, dict(
            cue50=cue[2],
            cue100=cue[3],
            votes50=family[2],
            votes100=family[3],
            mean50=mean[2],
            mean100=mean[3],
        )
    return rank


# Short model
MODEL = "data/short_support"


def short_features(w):
    a = w[:, :51].astype("f").clip(0.0, 1.0)
    act = np.tanh(a * 3.0e3)
    mag = np.tanh(a * 17.0)
    p = a / (np.mean(a, axis=1, keepdims=True) + 0.035)
    # Contralateral amplitudes and antagonistic motion at brows, eyes and lips.
    i = np.r_[
        0,
        3,
        6,
        8,
        10,
        12,
        14,
        16,
        18,
        20,
        27,
        29,
        33,
        35,
        39,
        41,
        43,
        45,
        47,
        49,
        8,
        9,
        10,
        11,
        12,
        13,
        23,
        32,
        43,
        44,
        24,
    ]
    j = np.r_[
        1,
        4,
        7,
        9,
        11,
        13,
        15,
        17,
        19,
        21,
        28,
        30,
        34,
        36,
        40,
        42,
        44,
        46,
        48,
        50,
        20,
        21,
        16,
        17,
        14,
        15,
        25,
        38,
        29,
        30,
        26,
    ]
    x, y = a[:, i], a[:, j]
    pooling = [slice(0, 8), slice(8, 22), slice(10, 18), slice(22, 27), slice(27, 49), slice(0, 51)]
    z = np.column_stack([(u[:, s].mean(1) - 0.5) * 3.0 for u in [act, mag] for s in pooling])
    return np.column_stack(
        [act, mag, p * 0.34, z, np.tanh(6.0 * abs(x - y)), np.tanh(28.0 * np.minimum(x, y))]
    ).astype("f")


class Support:
    def __init__(self):
        z = group(MODEL)
        self.layers = [(z["W" + str(i)], z["b" + str(i)]) for i in range(3)]

    def predict(self, x):
        for j, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if j < 2:
                x = x.clip(min=0.0)
        p = np.exp((x - x.max(1, keepdims=True)).astype("d"))
        return p / p.sum(1, keepdims=True)

    def probability(self, w):
        return self.predict(short_features(w))


# Edit cues
EDIT_FILE = "edits/activation"


@lru_cache(maxsize=1)
def model():
    return Pose(EDIT_FILE)


def notes(w):
    active = (w[:, :51] > 0.0002).sum(1) > 7
    q = model().probability(w[:, :51])
    return (
        np.column_stack(
            [
                np.ones(len(w)),
                q[:, 2],
                q[:, 3],
                q[:, 4],
                q[:, 2] + q[:, 3] > 0.70,
                q[:, :2].sum(1) > 0.8,
            ]
        )
        * active[:, None]
    )


def choose(v):
    n = v[:, 0]
    _, a, b, other, votes, capture = (v / n.clip(min=1.0)[:, None]).T
    # Short snippets of an ordinary take can look atypical. A conservative
    # decision is made only with sufficient continuous evidence.
    reliable = (n >= 32) & (other < 0.06) & (votes >= 0.78) & (capture < 0.08)
    d = np.zeros(len(n), np.int16)
    d[reliable & (a > 0.922)] = 50
    d[reliable & (b > 0.75)] = 100
    return d


def edit_evidence(w):
    v = np.zeros((1, 6))
    for j in range(0, len(w), 1536):
        v += notes(w[j : j + 1536]).sum(0, keepdims=True)
    return v


def estimate_edit(w):
    return 0 if len(w) < 32 else int(choose(edit_evidence(w))[0])


def adjust(label, votes):
    """Avoid replacing an ordinary 50-D capture on the edit classifier alone.

    Require a signed-control match for the 50-D branch. A D5-like editable
    sequence can resemble a motion take, but not a native ARKit or actor take.
    Input codes 0..3 are legacy, actor, motion and signed respectively.
    """
    old = np.asarray(label)
    origin = choose(votes)
    # An edit detector can confuse a brief burst of raw capture with a
    # re-scaled take. Require two windows of support to overrule capture.
    use = ((old == 3) & (origin != 0)) | ((old == 2) & (votes[:, 0] >= 64) & (origin == 100))
    return np.where(use, 4, old)


def conditioned(w, base):
    if base not in ("signed", "motion") or len(w) < 32:
        return base
    code = 2 if base == "motion" else 3
    if adjust(np.array([code]), edit_evidence(w))[0] == 4:
        return "edited"
    return base


# Route
LABELS = ["legacy", "actor", "motion", "signed", "edited"]


@lru_cache(maxsize=1)
def support():
    return Support()


@lru_cache(maxsize=1)
def pose_model():
    return Pose()


def evidence(a, selector, families, *, edits=False, short=False):
    w = a[:, :51]
    active = ((w > 0.0002).sum(1) > 7) & (w.sum(1) > 0.5)
    # Sum the votes in chunks to bound allocations for recordings and DCC exports.
    p = np.zeros((len(a), (29 if edits else 23) + (4 if short else 0)), np.float64)
    for i in range(0, len(w), 1536):
        sl = slice(i, i + 1536)
        v = w[sl]
        cue = support().probability(v)
        family = families.probability(v)
        m = selector.probability(v)
        p[sl, :9] = observations(active[sl], m, family, cue)
        p[sl, 9:23] = details(m, family, cue, pose_model().probability(v), (v > 0.0002).sum(1))
        if edits:
            p[sl, 23:29] = notes(v)
        if short:
            p[sl, -4:] = voting(v, active[sl])
    return p


def observations(active, m, family, cue):
    actor = cue[:, 1]
    procedural = cue[:, 4]
    captured = cue[:, 2:4].sum(1)
    return (
        np.column_stack(
            [
                np.ones(len(active)),
                m > 0.985,
                family[:, 1] > 0.975,
                family[:, 4] > 0.975,
                actor,
                procedural,
                captured,
                cue[:, 0],
                (procedural > 0.999) & (family[:, 4] > 0.999),
            ]
        )
        * active[:, None]
    )


def main_vote(votes):
    """Conservative in isolation, stronger cross-checks for ambiguous channels."""
    n, prior, rig, proc, a, s, f, native, both = (votes[:, i] for i in range(votes.shape[1]))
    denom = np.maximum(n, 1)
    prior, rig, proc, a, s, f, native, both = [
        v / denom for v in (prior, rig, proc, a, s, f, native, both)
    ]
    ok = n >= 8
    # The two independently fitted detectors must agree before switching
    # a strong capture match to a more general signed expression basis.
    general = (s > 0.70) & (proc >= 0.60) & ok
    general |= (~ok) & (both > 0.8)
    short = (~ok) & (a > 0.90)
    short |= (n >= 3) & (a > 0.65) & (rig > 0.2)
    long = ok & ((a > 0.54) | ((a > 0.22) & (rig >= 0.20)) | ((a > 0.08) & (rig > 0.72)))
    capture = (prior >= MIN_FRACTION) & (native < 0.25) & (a < 0.90)
    capture |= (f > 0.99) & ((n >= 3) | (prior > 0.20))
    capture |= (f > 0.9999) & (n >= 1)
    # Tie break with the geometric family only if the activations are
    # unlikely on a native track. A single negative cue cannot override
    # a complete coherent clip.
    labels = np.zeros(len(votes), np.int8)
    labels[capture] = 2
    labels[general] = 3
    labels[short | long] = 1
    labels[native > 0.55] = 0
    return labels


def details(m, family, cue, pose, count):
    supported = count > 7
    return (
        np.column_stack(
            [
                np.ones(len(m)),
                m,
                family[:, 0],
                family[:, 1],
                family[:, 2] + family[:, 3],
                family[:, 4],
                cue[:, 0],
                cue[:, 1],
                cue[:, 2] + cue[:, 3],
                cue[:, 4],
                pose[:, :4],
            ]
        )
        * supported[:, None]
    )


def reconcile(start, notes):
    # Complement the high-amplitude classifier with one trained on independent poses.
    n = notes[:, 0]
    _, prior, raw, rig, cap, proc, old, a, f, s, q, r, m, h = (notes / n.clip(min=1.0)[:, None]).T
    y = start.copy()
    # Preserve strong capture and actor agreement, especially on full sequences.
    confident = ((start == 2) & ((f > 0.30) | (cap > 0.20))) | ((start == 1) & (a > 0.6))
    take = (n >= 8) & (start != 0) & ((a > 0.60) | (s > 0.60) | (f > 0.60))
    # A third vote resolves only ambiguous poses. Avoid changing a confidently
    # native interpretation without support from non-native motion features.
    capture = (m > 0.60) & (cap + f + prior > 0.28)
    capture |= (m > 0.25) & (cap + f > 1.4)
    y[capture & (old < 0.30)] = 2
    y[(r > 0.62) & (rig + a > 0.39) & (old < 0.08)] = 1
    likely = (h > 0.76) & (proc + s > 1.0)
    likely |= (h > 0.97) & (proc + s > 0.36)
    y[likely & (old < 0.25) & ((q < 0.005) | (start != 0) | (n >= 3))] = 3
    # Some natural takes are split between actor and authored expression
    # votes. Require several samples and agreement against native controls.
    ambiguous = (n >= 6) & (y == 0) & (old < 0.10) & (q < 0.22) & (f + cap < 0.08)
    y[ambiguous & (a > 0.25) & (r > 0.22) & (rig > 0.10)] = 1
    y[confident | take] = start[confident | take]
    y[(n < 3) & (q > 0.90)] = 0
    y[(n == 1) & (q > 0.5) & (raw > 0.5)] = 0
    y[n == 0] = 0
    return y


def resolve(votes):
    y = main_vote(votes[:, :9])
    if votes.shape[1] == 9:
        return y
    y = reconcile(y, votes[:, 9:23])
    if votes.shape[1] in (27, 33):
        y = supplement(y, votes[:, 0], votes[:, -4:])
    if votes.shape[1] in (29, 33):
        y = adjust(y, votes[:, 23:29])
    return y


def route(w, selector, families):
    if not np.any((w[:, :51] > 0.0002).sum(1) > 7):
        return "legacy"
    votes = evidence(w, selector, families, short=len(w) <= 64).sum(0, keepdims=True)
    return LABELS[resolve(votes)[0]]
