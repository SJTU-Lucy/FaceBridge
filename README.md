# FaceBridge

Convert facial expression sequences between **FLAME**, **ARKit52** and **MetaHuman Rig** on the CPU. Pass NumPy arrays in, get per-frame parameters out. All six directions run offline after setup.

[![Animated comparison of FLAME, ARKit52 and MetaHuman Rig. Click to watch all nine examples with sound.](media/preview.webp)](https://cdn.jsdelivr.net/gh/SJTU-Lucy/FaceBridge@main/media/facebridge.mp4)

**[Watch the full video with sound](https://cdn.jsdelivr.net/gh/SJTU-Lucy/FaceBridge@main/media/facebridge.mp4)** · 9 examples · 44 seconds · 1080p · [Download MP4](https://raw.githubusercontent.com/SJTU-Lucy/FaceBridge/main/media/facebridge.mp4)

The blue tag marks the input. The other two columns use the converted parameters. FLAME and ARKit use untextured meshes. Unreal Engine renders the Rig curves on Emanuel. The movie starts with FLAME at 0:00, ARKit52 at 0:15 and Rig at 0:27. The audio is for comparison only.

## How it works

| Direction | Method |
| --- | --- |
| FLAME → ARKit52 | Two radial basis function (RBF) regressors predict upper and lower face motion from local geometry. A refinement step adjusts lip openings and eyelids over time. |
| ARKit52 → FLAME | A sequence-level selector chooses a fitted decoder for 50 or 100 expression coefficients. The decoder estimates the jaw rotation and corrects mouth opening, lip contact and eyelid motion. |
| ARKit52 → Rig | The ARKitRemap pose table combines neutral-relative control deltas. Four lip controls use the clipped ratio of mouthClose to jawOpen, with zero at a closed jaw. |
| Rig → ARKit52 | FaceBridge evaluates ARKitRemap's weighted sums and piecewise curves, then clamps the 52 outputs to [0, 1]. |
| FLAME ↔ Rig | Both directions pass through ARKit52 using the same functions as above. |

We fitted the RBF model on 4,725 frames. To create the targets, we mapped Rig curves estimated by MetaHuman Animator to ARKit52 and refined them against the original FLAME meshes. Inference requires no rendering or MetaHuman Animator installation.

The conversion preserves the frame count. Pass one continuous take per call. The formats have different expressive ranges, so a round trip can change the motion. The Rig path uses the external tables without character-specific skin or DNA fitting. The converter handles facial expressions only. It does not estimate head motion, identity, camera parameters or audio.

## Setup

Run the commands from the **FaceBridge repository root**, the folder containing `build_features.py` and `requirements.txt`. All paths below are relative to that folder. Use Python 3.10.

```bash
python -m pip install -r requirements.txt
```

FaceBridge includes the fitted weights, vertex registration and nine sample clips. You only need the external files listed below. No training datasets, textures, PyTorch, GPU or Unreal Engine installation are required.

| Conversion | Steps |
| --- | --- |
| FLAME ↔ ARKit52 | 1–3 · Get both templates and build the features |
| ARKit52 ↔ MetaHuman Rig | 4 only · Get the ARKitRemap tables |
| FLAME ↔ MetaHuman Rig or all nine examples | 1–4 · Complete the full setup |

Use the [file layout at the end of this README](#third-party-file-layout) to check your folders. The download links below work without Git.

### 1. Copy the FLAME 2020 model

1. Sign in or register on the [FLAME downloads page](https://flame.is.tue.mpg.de/download.php). Review the [model license](https://flame.is.tue.mpg.de/modellicense.html) and download **FLAME 2020**.
2. Extract the download and locate the neutral model named `generic_model.pkl`. The male and female models and other FLAME releases use different data.
3. Create `assets/FLAME2020/` in FaceBridge. Copy **only the original `generic_model.pkl`** into it. The final path must be `assets/FLAME2020/generic_model.pkl`.

### 2. Download the UniTalker ARKit template

Create `assets/UniTalker/` and save [UniTalker’s resources.zip](https://raw.githubusercontent.com/X-niper/UniTalker/21481130f126f950e646c828d7984984b1168feb/resources.zip) as **`assets/UniTalker/resources.zip`**. Leave this ZIP compressed. FaceBridge reads one file inside it, `resources/binary_resources/inhouse_arkit.npz`.

If you already extracted the ZIP, you can use `assets/UniTalker/resources/binary_resources/inhouse_arkit.npz` instead. Either layout works. You can skip UniTalker’s checkpoints, datasets and Python dependencies.

### 3. Generate the local feature file

With both templates in place, run this command once from the FaceBridge root.

```bash
python build_features.py
```

The script verifies both templates, reads the bundled `weights/registration.npz` and writes **`weights/features.npz`**. A successful run prints `Saved 49 feature arrays` followed by the output path. The two fitted model files stay unchanged.

### 4. Extract the ARKitRemap tables

1. [Download the tested ARKitRemap ZIP](https://github.com/Dylanyz/ARKitRemap/archive/e867469b2258e868a8a581c8976376070b9046eb.zip) and **extract it**.
2. Open the extracted folder and locate the directory containing `dev/`, `uassets/`, `LICENSE` and `NOTICE`. Rename that directory to `ARKitRemap` and move it directly into the FaceBridge root, alongside `build_features.py`.
3. Check that the three files below are in place. If you see `ARKitRemap/ARKitRemap-<commit>/dev/`, move the inner folder’s contents up one level.

| File path from the FaceBridge root | Purpose |
| --- | --- |
| `ARKitRemap/dev/solve/data/pa_mapping.json` | Maps ARKit poses to Rig controls |
| `ARKitRemap/dev/solve/data/abp_runtime_rules.json` | Defines how jaw opening and lip closure interact |
| `ARKitRemap/uassets/RM_MHA_to_ARKit.json` | Maps Rig controls back to ARKit52 |

Keep the upstream `LICENSE` and `NOTICE` with the checkout. FaceBridge reads the JSON files directly. There is no ARKitRemap installation or build step. For a checkout elsewhere, pass its root with `--remap PATH` on the command line or `remap=path` in Python.

## Try the samples

```bash
python -m facebridge
```

The default command converts all nine samples into the two other formats. It writes **18 NPZ files** under `results/<input>/<number>/`, including the original fps. The first run may take longer while Numba compiles numerical kernels. Repeating a command replaces its outputs. Use `--out` to keep separate runs.

See [Output files and parameter names](#output-files-and-parameter-names) for the array layout and [parameters.json](parameters.json) for the complete channel lists.

| Input | 01 | 02 | 03 |
| --- | --- | --- | --- |
| FLAME | [F62 · **100D**](samples/flame/01_F62_100D.npz) · 30 fps | [F64 · **50D**](samples/flame/02_F64_50D.npz) · 25 fps | [F71 · **50D**](samples/flame/03_F71_50D.npz) · 25 fps |
| ARKit52 | [Full-face expression](samples/arkit/01.npz) · 30 fps | [Emphatic speech](samples/arkit/02.npz) · 60 fps | [Soft articulation](samples/arkit/03.npz) · 60 fps |
| Rig | [Conversational speech](samples/rig/01.npz) · 30 fps | [Anger](samples/rig/02.npz) · 25 fps | [Surprise](samples/rig/03.npz) · 25 fps |

The first 15 seconds of the demo show F62, F64 and F71 in that order. **100D** and **50D** count the expression coefficients in `exp`. Each file stores the three jaw rotation values separately in `jaw`.

All three FLAME examples were part of the 4,725 frames used to fit the RBF model. Use separate clips to evaluate generalization.

To run a single example or request a 50D output, use these commands.

```bash
python -m facebridge --from flame --sample 1 --to arkit
python -m facebridge --from arkit --sample 2 --to flame --dims 50 --out results_50
python -m facebridge --from rig --sample 3 --to arkit
```

## Python API

```python
import facebridge as fb

f = fb.sample("flame", 1)  # 1 = F62 (100D), 2 = F64 (50D), 3 = F71 (50D)
a = fb.sample("arkit", 2)
r = fb.sample("rig", 3)

# FLAME as input
weights = fb.flame_to_arkit(f["exp"], f["jaw"], fps=f["fps"])
rig = fb.flame_to_rig(f["exp"], f["jaw"], fps=f["fps"])

# ARKit52 as input
exp, jaw = fb.arkit_to_flame(a["weights"], names=a["names"], dims=100)
rig = fb.arkit_to_rig(a["weights"], names=a["names"])

# Both Rig outputs contain all 251 facial tracks. Pack them in the same order as the input.
rig_out = fb.rig_matrix(rig)  # (T, 251)
assert tuple(rig) == fb.RIG_NAMES

# MetaHuman Rig as input, either by name or as a dense matrix
rig_in = fb.rig_matrix(r["curves"])  # (134, 251)
weights = fb.rig_to_arkit(r["curves"])
exp, jaw = fb.rig_to_flame(rig_in, dims=50)
```

## Output files and parameter names

Each `.npz` file is a compressed archive of named NumPy arrays. The CLI preserves the input frame rate in `fps`. The Python functions return motion data only, so keep the source frame rate alongside their results. **T** is the frame count. All indices below start at zero.

| File | Array key | Shape | Type | Meaning |
| --- | --- | --- | --- | --- |
| All three | `fps` | `()` | integer | Frames per second for the whole clip |
| `flame.npz` | `exp` | `(T, 100)` or `(T, 50)` | float64 | FLAME 2020 expression coefficients. The CLI defaults to 100. |
| `flame.npz` | `jaw` | `(T, 3)` | float64 | Jaw rotation vector in radians, in x, y, z order |
| `arkit.npz` | `weights` | `(T, 52)` | float64 | Blendshape weights in [0, 1] |
| `arkit.npz` | `names` | `(52,)` | Unicode | `names[i]` identifies column `weights[:, i]` |
| `rig.npz` | One key per control | `(T,)` each | float64 | 251 facial tracks in the original MetaHuman Animator CSV order |

### Read the results

Run `python -m facebridge` first. The examples below read FLAME from ARKit sample 02 and both other formats from FLAME sample 01.

```python
import json
from pathlib import Path
import numpy as np

params = json.loads(Path("parameters.json").read_text(encoding="utf-8"))

with np.load("results/arkit/02/flame.npz", allow_pickle=False) as z:
    exp, jaw, flame_fps = z["exp"], z["jaw"], int(z["fps"])
    packed = np.column_stack((exp, jaw))  # (240, 103) at 60 fps

with np.load("results/flame/01/arkit.npz", allow_pickle=False) as z:
    weights, names, arkit_fps = z["weights"], z["names"].tolist(), int(z["fps"])
    jaw_open = weights[:, names.index("jawOpen")]  # (150,) at 30 fps

with np.load("results/flame/01/rig.npz", allow_pickle=False) as z:
    rig_fps = int(z["fps"])
    rig_names = params["rig"]["names"]
    rig_matrix = np.column_stack([z[key] for key in rig_names])  # (150, 251)
```

### Channel order

[parameters.json](parameters.json) lists every channel for the bundled samples and the pinned ARKitRemap version. Keep this file in the repository root. FaceBridge reads the Rig channel order from it.

- **FLAME** — `flame.exp_50` and `flame.exp_100` label the columns of `exp`. These are statistical basis coefficients without individual action names. Column `i` uses `shapedirs[:, :, 300 + i]` in FLAME 2020. The 50D layout uses the first 50 basis directions. The three `flame.jaw` components form one axis-angle vector. Its length is the rotation angle. Concatenating expression and jaw gives 53 or 103 columns. When passing FLAME to the API, omitted jaw rotation defaults to zero and `fps` defaults to 30.
- **ARKit52** — `arkit52` matches `fb.NAMES`. Examples include `eyeBlinkLeft` at 8, `jawOpen` at 24, `mouthClose` at 26 and `tongueOut` at 51. Pass `names=` for inputs in another order. A 51-column input omits `tongueOut`, which defaults to zero. FLAME has no independent tongue channel.

### MetaHuman Rig layout

Rig inputs and outputs use the same **251 facial controls** (indices 0–250). The order follows the `CTRL_expressions_` rows in the original MetaHuman Animator exports. See `fb.RIG_NAMES` in Python or `rig.names` in [parameters.json](parameters.json). Each NPZ stores one array per facial control plus a separate `fps` scalar.

- **Rig input** accepts a dictionary of all 251 tracks or a `(T, 251)` matrix in the published order. The bundled samples preserve every original facial track. The pinned ARKitRemap graph uses the 164 controls listed in `rig.mapped_input`.
- **Rig output** returns a dictionary of all 251 tracks. Use `fb.rig_matrix(curves)` to obtain a matrix. The pinned mapping drives the 82 controls in `rig.mapped_output` and fills the remaining 169 with zeros. The pose table's extra `tongueRollDown` has no matching facial channel in these exports and is omitted.

For a 258-channel recording with the same facial order and seven trailing head controls, pass `recording[:, :251]`. For named recordings, select the facial curves with `{name: recording[name] for name in fb.RIG_NAMES}`.

Only ARKit weights are constrained to [0, 1]. Preserve signed FLAME coefficients and the native range of each Rig control.

## Credits and data sources

- [FLAME](https://flame.is.tue.mpg.de/) by Li et al., *Learning a Model of Facial Shape and Expression from 4D Scans*. We use the 2020 model.
- [UniTalker](https://github.com/X-niper/UniTalker) supplies the ARKit template and the D5 and D6 data used for FLAME 01 and ARKit 02–03.
- [ARKitRemap](https://github.com/Dylanyz/ARKitRemap) by [Dylan Gitalis](https://youtube.com/@madricetv) supplies the Rig mappings. Copyright © 2026 Dylan Gitalis. See its [CPAL-1.0 and Commons Clause terms](https://github.com/Dylanyz/ARKitRemap/blob/e867469b2258e868a8a581c8976376070b9046eb/LICENSE) and [NOTICE](https://github.com/Dylanyz/ARKitRemap/blob/e867469b2258e868a8a581c8976376070b9046eb/NOTICE).
- [DualTalk](https://github.com/ZiqiaoPeng/DualTalk) provides the 50D motion in FLAME 02–03. [EmoTalk / 3D-ETF](https://github.com/psyai-net/EmoTalk_release) provides ARKit 01 from [RAVDESS](https://doi.org/10.5281/zenodo.1188976) by Livingstone and Russo.
- [MetaHuman Animator](https://dev.epicgames.com/documentation/en-us/metahuman/metahuman-animator) was used during offline calibration. The three Rig samples come from the project's performance collection. The demo uses Epic Games' Emanuel character and the audio paired with each take.

The external models, tables, motion data and recordings retain their respective terms. Check the permissions applicable to the fitted weights, examples and media before redistribution.

## Third-party file layout

This is the complete set of external files used by the default setup, shown alongside the bundled weights and generated cache. A full ARKitRemap checkout contains additional files. Keep `assets/`, `ARKitRemap/` and `weights/features.npz` out of Git.

```text
FaceBridge/
├── build_features.py                        # Included
├── parameters.json                          # Included, defines the Rig order
├── requirements.txt                         # Included
├── assets/                                  # Create this folder
│   ├── FLAME2020/
│   │   └── generic_model.pkl                 # Copy from FLAME 2020
│   └── UniTalker/
│       └── resources.zip                     # Download and keep compressed
├── ARKitRemap/                              # Extract the repository here
│   ├── LICENSE
│   ├── NOTICE
│   ├── dev/
│   │   └── solve/
│   │       └── data/
│   │           ├── pa_mapping.json
│   │           └── abp_runtime_rules.json
│   └── uassets/
│       └── RM_MHA_to_ARKit.json
└── weights/
    ├── arkit_to_flame.npz                   # Included
    ├── flame_to_arkit.npz                   # Included
    ├── registration.npz                     # Included
    └── features.npz                         # Generated by build_features.py
```
