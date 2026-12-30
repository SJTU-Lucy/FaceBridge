"""Build FaceBridge's local feature cache from two user-supplied templates."""

import argparse
import hashlib
import io
import os
import pickle
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
WEIGHTS = ROOT / "weights"
ARK_HASH = "85355cb6b3321477e0219c4a9af14f64a021e92537cb42520ff20de1f86c89ee"
FLAME_HASH = "efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b"

MEMBER = "resources/binary_resources/inhouse_arkit.npz"


def checked(raw, digest, name):
    actual = hashlib.sha256(raw).hexdigest()
    if actual != digest:
        raise ValueError(
            f"{name} does not match the supported release. See README.md. "
            f"Expected SHA-256 {digest}, got {actual}."
        )
    return raw


def unitalker(path):
    if path.is_dir():
        path = path / MEMBER if (path / MEMBER).is_file() else path / "resources.zip"
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            with archive.open(MEMBER) as stream:
                raw = stream.read(2_000_000)
    else:
        raw = path.read_bytes()
    checked(raw, ARK_HASH, "inhouse_arkit.npz")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in ("meanshape", "blendshape", "faces")}


class _Ch:
    """Read the array field from this fixed historical FLAME release without Chumpy."""


class _FlameFile(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("chumpy.ch", "Ch"):
            return _Ch
        if module == "scipy.sparse.csc":
            module = "scipy.sparse"
        return super().find_class(module, name)


def topology(tri):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    unique, rev = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    adj = np.full((len(unique), 2), -1, np.int32)
    adj[rev.ravel(), (edges[:, 0] > edges[:, 1]).astype(int)] = np.tile(np.arange(len(tri)), 3)
    return tri, unique, adj


def patch(points, tri):
    x, y = points[:, :2].T
    valid = (abs(x) < 45) & (y > -68) & (y < -19)
    idx = np.flatnonzero(valid)
    face = np.searchsorted(idx, tri[valid[tri].all(1)])
    mouth = (abs(x) < 32) & (y > -57) & (y < -29)
    return idx, (*topology(face), mouth[idx])


def build(file, u):
    # Unpickle only the exact trusted FLAME 2020 release after SHA-256 verification.
    raw = checked(file.read_bytes(), FLAME_HASH, file.name)
    model = _FlameFile(io.BytesIO(raw), encoding="latin1").load()
    with np.load(WEIGHTS / "registration.npz", allow_pickle=False) as z:
        fit = dict(z)
    ids = fit["ids"]

    def dbl(x):
        return x.astype(np.float32).astype(np.float64)

    v = dbl(model["v_template"]) * 1000
    b = dbl(model["shapedirs"].x[:, :, 300:400]) * 1000
    j = dbl(model["J_regressor"].toarray()[2])
    joint = np.einsum("i,ijk->jk", j, b)
    pose = dbl(model["posedirs"][ids, :, 9:18]).transpose(2, 0, 1) * 1000
    ft = model["f"].astype(np.int64)
    ft = np.searchsorted(ids, ft[np.isin(ft, ids).all(1)])
    base = v[ids]
    offset = base - np.einsum("i,ij->j", j, v)
    jaw = dbl(model["weights"][ids, 2:3])
    neutral = u["meanshape"] * 1000
    ad = u["blendshape"][fit["order"]] * 1000
    si, st = patch(neutral, u["faces"])
    fi, tt = patch(base, ft)
    common = dict(src=neutral[si, :2], delta=ad[:, si, :2].reshape(51, -1), fi=fi)

    def fields(key, seq):
        return {key + str(i): x for i, x in enumerate(seq)}

    geometry = dict(
        base=base,
        v=neutral,
        ad=ad,
        rev=fit["rev"],
        weights=fit["weights"],
        G=fit["G"],
        shape=b[ids].reshape(-1, 100).T.copy(),
        pose=pose.reshape(9, -1).copy(),
        offset=offset,
        jaw=jaw,
        joint=joint.T.copy(),
        **common,
        **fields("st", st),
        **fields("ft", tt),
        **fields("f", topology(ft)),
        **fields("a", topology(u["faces"])),
    )
    mouth = dict(
        co=fit["co"],
        dirs=fit["dirs"],
        si=si,
        face=base[fi],
        offset=offset[fi],
        w=jaw[fi],
        joint=joint,
        shape=b[ids[fi]].reshape(-1, 100).T.copy(),
        pose=pose[:, fi].reshape(9, -1),
        **common,
        **fields("s", st),
        **fields("t", tt),
    )
    mapped = np.einsum("bnkc,nk->bnc", ad[:, fit["fw_idx"]], fit["fw_weights"])
    groups = {
        "geometry": geometry,
        "runtime": mouth,
        "extra": {"target": (mapped / 1000) * 1000},
    }
    return {
        f"data/{key}/{field}": value
        for key, arrays in groups.items()
        for field, value in arrays.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flame",
        type=Path,
        default=ASSETS / "FLAME2020" / "generic_model.pkl",
        help="FLAME 2020 generic_model.pkl",
    )
    parser.add_argument(
        "--unitalker",
        type=Path,
        default=ASSETS / "UniTalker",
        help="UniTalker checkout, resources.zip or inhouse_arkit.npz",
    )
    args = parser.parse_args()
    if not args.flame.is_file():
        parser.error(f"Missing FLAME 2020 model at {args.flame}. See README.md or pass --flame.")
    target = WEIGHTS / "features.npz"
    try:
        arrays = build(args.flame, unitalker(args.unitalker))
        with tempfile.TemporaryDirectory(dir=WEIGHTS) as temp:
            file = Path(temp) / target.name
            np.savez_compressed(file, **arrays)
            os.replace(file, target)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        parser.error(f"{e} Check the FLAME and UniTalker paths and versions in README.md.")
    print(f"Saved {len(arrays)} feature arrays to {target}")


if __name__ == "__main__":
    main()
