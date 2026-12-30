"""Read a named group of inference arrays without loading unrelated decoders."""

from functools import lru_cache

import numpy as np

from . import WEIGHTS


@lru_cache(maxsize=None)
def group(key):
    prefix = key + "/"
    archive = (
        "features.npz"
        if prefix in {"data/geometry/", "data/extra/", "data/runtime/"}
        else "arkit_to_flame.npz"
    )
    path = WEIGHTS / archive
    if archive == "features.npz" and not path.is_file():
        raise FileNotFoundError(
            "Missing weights/features.npz. Follow the template setup in README.md "
            "and run python build_features.py from the project root."
        )
    with np.load(path, allow_pickle=False) as z:
        arrays = {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}
    if not arrays:
        raise KeyError(f"Missing {prefix} in {archive}")
    return arrays
