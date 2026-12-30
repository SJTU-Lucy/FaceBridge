"""In-memory expression conversion. Each call handles one continuous take."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "NAMES",
    "RIG_NAMES",
    "rig_matrix",
    "sample",
    "flame_to_arkit",
    "arkit_to_flame",
    "arkit_to_rig",
    "rig_to_arkit",
    "flame_to_rig",
    "rig_to_flame",
]

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
RIG_NAMES = tuple(json.loads((WEIGHTS.parent / "parameters.json").read_text(encoding="utf-8"))["rig"]["names"])

NAMES = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)


def sample(source, number=1):
    """Load one bundled NPZ. The returned dictionary always includes source fps."""
    if source not in ("flame", "arkit", "rig") or number not in (1, 2, 3):
        raise ValueError("Use flame, arkit or rig and a sample number from 1 to 3")
    filename = f"{number:02d}.npz"
    if source == "flame":
        filename = ("01_F62_100D.npz", "02_F64_50D.npz", "03_F71_50D.npz")[number - 1]
    path = WEIGHTS.parent / "samples" / source / filename
    with np.load(path, allow_pickle=False) as z:
        fields = {k: z[k] for k in z.files if k != "fps"}
        fps = int(z["fps"])
    if source == "rig":
        return {"curves": dict(zip(RIG_NAMES, rig_matrix(fields).T)), "fps": fps}
    return {**fields, "fps": fps}


def array(x, columns):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None]
    if a.ndim != 2 or a.shape[1] not in columns or not len(a) or not np.isfinite(a).all():
        raise ValueError(f"Expected finite, non-empty series with {columns} columns")
    return a


def arkit_array(w, names=None):
    w = array(w, (51, 52))
    if names is not None:
        keys = [name.strip().lower() for name in names]
        expect = [name.lower() for name in NAMES[: w.shape[1]]]
        if sorted(keys) != sorted(expect):
            raise ValueError("Missing or duplicate ARKit channels")
        w = w[:, [keys.index(k) for k in expect]]
    w = np.clip(w, 0.0, 1.0)
    return np.pad(w, ((0, 0), (0, 1))) if w.shape[1] == 51 else w


def _key(name):
    return name.strip().casefold().replace(".", "_")


def rig_matrix(curves):
    """Pack a full Rig dictionary or validate a matrix in RIG_NAMES order."""
    if not hasattr(curves, "items"):
        return array(curves, (len(RIG_NAMES),))
    tracks = {}
    for name, values in curves.items():
        key = _key(name)
        if key == "fps":
            continue
        if key in tracks:
            raise ValueError(f"Duplicate Rig input {name}")
        tracks[key] = np.atleast_1d(np.asarray(values, dtype=float))
    missing = [name for name in RIG_NAMES if _key(name) not in tracks]
    if missing or len(tracks) != len(RIG_NAMES):
        detail = f"missing {missing[0]}" if missing else "unexpected extra controls"
        raise ValueError(f"Expected all {len(RIG_NAMES)} Rig controls ({detail})")
    values = [tracks[_key(name)] for name in RIG_NAMES]
    if any(v.ndim != 1 or v.size != values[0].size for v in values):
        raise ValueError("Expected one-dimensional Rig tracks of equal length")
    return array(np.column_stack(values), (len(RIG_NAMES),))


@lru_cache(maxsize=1)
def _forward():
    from .rbf import Converter

    return Converter()


@lru_cache(maxsize=1)
def _reverse():
    from .flame import Bridge

    return Bridge()


def flame_to_arkit(exp, jaw=None, *, fps=30):
    """T x 50/100 expression + T x 3 jaw (axis-angle radians) -> T x 52."""
    return _forward().convert(exp, jaw, fps=fps)


def arkit_to_flame(weights, *, dims=100, names=None):
    """T x 51/52 -> (T x dims expression, T x 3 jaw)."""
    from .rbf import cpu_limits

    with cpu_limits():
        p = _reverse().arkit_to_flame(weights, dims=dims, names=names)
    return p[:, :-3].copy(), p[:, -3:].copy()


def arkit_to_rig(weights, *, names=None, remap=None):
    """T x 51/52 -> all 251 MetaHuman tracks in RIG_NAMES order."""
    from .remap import mapping

    return mapping(remap).forward(arkit_array(weights, names))


def rig_to_arkit(curves, *, remap=None):
    """Full Rig dictionary or T x 251 matrix in RIG_NAMES order -> T x 52."""
    from .remap import mapping

    return mapping(remap).inverse(rig_matrix(curves))


def flame_to_rig(exp, jaw=None, *, fps=30, remap=None):
    """FLAME expression and jaw -> all 251 MetaHuman tracks via ARKit."""
    return arkit_to_rig(flame_to_arkit(exp, jaw, fps=fps), remap=remap)


def rig_to_flame(curves, *, dims=100, remap=None):
    """Full Rig dictionary or T x 251 matrix -> (expression, jaw) via ARKit."""
    return arkit_to_flame(rig_to_arkit(curves, remap=remap), dims=dims)
