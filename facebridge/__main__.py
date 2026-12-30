"""Convert the bundled samples, one continuous take per file."""

import argparse
from pathlib import Path

import numpy as np

from . import NAMES, sample, arkit_to_flame, arkit_to_rig, flame_to_arkit, rig_to_arkit


def run(source, number, destinations, out, dims, remap):
    take = sample(source, number)
    fps = take["fps"]
    if source == "flame":
        w = flame_to_arkit(**take)
    elif source == "rig":
        w = rig_to_arkit(take["curves"], remap=remap)
    else:
        # Packaged ARKit examples always follow the published NAMES order.
        if tuple(take["names"]) != NAMES:
            raise ValueError("The example ARKit channel order has changed")
        w = take["weights"]
    folder = out / source / f"{number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    for dest in destinations:
        if dest == "flame":
            exp, jaw = arkit_to_flame(w, dims=dims)
            arrays = dict(exp=exp, jaw=jaw)
        elif dest == "rig":
            arrays = arkit_to_rig(w, remap=remap)
        else:
            arrays = dict(weights=w, names=NAMES)
        path = folder / f"{dest}.npz"
        np.savez_compressed(path, fps=fps, **arrays)
        print(f"{source}/{number:02d} -> {path}   ({len(w)} frames at {fps} fps)", flush=True)


def main():
    formats = ("flame", "arkit", "rig")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", choices=formats)
    parser.add_argument("--to", choices=formats)
    parser.add_argument("--sample", type=int, choices=(1, 2, 3))
    parser.add_argument("--dims", type=int, choices=(50, 100), default=100)
    parser.add_argument("--remap", type=Path, help="Path to the ARKitRemap checkout")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.source and args.source == args.to:
        parser.error("Source and destination must differ")
    try:
        for source in [args.source] if args.source else formats:
            destinations = [f for f in formats if f != source and (not args.to or f == args.to)]
            if destinations:
                for number in [args.sample] if args.sample else (1, 2, 3):
                    run(source, number, destinations, args.out, args.dims, args.remap)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
