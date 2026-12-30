"""Read an external ARKitRemap checkout only when Rig parameters are requested."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import NAMES, RIG_NAMES, _key

DEFAULT = Path(__file__).resolve().parents[1] / "ARKitRemap"


def _json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Point remap= to the ARKitRemap repo root.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mapping(path=None):
    return _load(Path(path or DEFAULT).expanduser().resolve())


@lru_cache(maxsize=2)
def _load(root):
    return _Mapping(root)


class _Mapping:
    def __init__(self, root):
        pose = root / "dev/solve/data"
        table = _json(pose / "pa_mapping.json")
        rules = _json(pose / "abp_runtime_rules.json")
        self.graph = _json(root / "uassets/RM_MHA_to_ARKit.json")
        inputs = {_key(k) for k in self.graph["inputs"]}
        self.inputs = {_key(k): i for i, k in enumerate(RIG_NAMES) if _key(k) in inputs}
        self.lips = rules["mouthCloseRule"]["writtenTo"]

        def face(entry):
            return {_key(k): v for k, v in entry.items() if _key(k).startswith("ctrl_expressions_")}

        rest = face(table["raw"]["Default"]["curves"])
        poses = {_key(k): face(v) for k, v in table["adjusted"].items()}
        rows = [poses[_key(name)] if name != "mouthClose" else {} for name in NAMES]
        # The pose table also contains tongueRollDown, absent from the MHA export.
        keys = sorted(set(rest).union(*rows).intersection(map(_key, RIG_NAMES)))
        self.names = keys
        self.rest = np.array([rest.get(k, 0.0) for k in keys])
        self.matrix = np.array([[row.get(k, 0.0) for k in keys] for row in rows])

    def forward(self, w):
        y = w @ self.matrix + self.rest
        mapped = dict(zip(self.names, y.T))
        jaw = w[:, NAMES.index("jawOpen")]
        close = w[:, NAMES.index("mouthClose")]
        ratio = np.divide(close, jaw, out=np.zeros_like(jaw), where=jaw > 1e-8)
        for name in self.lips:
            mapped[_key(name)] = ratio.clip(0.0, 1.0)
        return {k: mapped[_key(k)] if _key(k) in mapped else np.zeros(len(w)) for k in RIG_NAMES}

    def inverse(self, curves):
        tracks = {k: curves[:, i] for k, i in self.inputs.items()}
        zero = np.zeros(len(curves))
        graph = self.graph

        @lru_cache(None)
        def resolve(name):
            node = graph["features"].get(name)
            if node is None:
                return tracks.get(_key(name), zero)
            args = [resolve(k) for k in node["input_features"]]
            params = node["params"]
            if node["type"] == "sdk":
                return np.interp(args[0], params["in_val"], params["out_val"])
            if node["type"] == "weighted_sum":
                return sum((a * b for a, b in zip(args, params["weights"])), zero)
            raise ValueError(f"Unsupported ARKitRemap operator {node['type']}")

        outputs = {_key(k): v for k, v in graph["outputs"].items()}
        return np.column_stack([resolve(outputs[_key(k)]) for k in NAMES]).clip(0.0, 1.0)
