# Facade crack segmentation

Turns a photograph of a concrete facade into a measured, classified defect.

A 4-level U-Net (1.93 M parameters) predicts a per-pixel crack mask at the native image
resolution; fixed, deterministic rules then convert that mask into a crack length, a crack
width, a severity class and a recommended inspection action. The point is that the mask is
never the deliverable — the measurement chain is.

Typical use: a surveyor photographs a wall, uploads the image, and gets back a length in
millimetres, a severity class and a "inspect within 30 days / scheduled inspection" verdict,
in about a second on a CPU, without sending anything to a server.

## What is in here

| file | what it is |
|---|---|
| `NN_Project_Colab.ipynb` | end-to-end notebook: data pipeline, training, metrics, threshold sweep, live demo |
| `best.pt` | trained weights (1.93 M parameters) |
| `demo_app.py` | the web app (upload a photo, or pick one of the three examples) |
| `demo_cell_src.py` | model, inference, crack measurement, severity rules, self-test |
| `app_ui_src.py` | the Gradio page; `demo_app.py` is generated from this plus `demo_cell_src.py` |
| `check_ckpt.py` | verifies that a checkpoint matches the architecture before a demo |
| `examples/` | three sample photographs |
| `requirements.txt` | dependencies for running the app outside Colab |

## Run the app

```bash
pip install -r requirements.txt
python3 demo_app.py --port 7860      # open http://127.0.0.1:7860
```

No browser needed:

```bash
python3 demo_app.py --batch path/to/facade.jpg   # writes demo_result.png next to the photo
python3 demo_cell_src.py --selftest              # measurement self-test, no torch required
```

The page has two ways in — upload your own photograph, or click one of the three bundled
examples — and returns a strip comparing the photograph, the predicted mask and a classical
Otsu threshold, plus a table of length, width, severity class and per-crack area.

## Train it yourself

Open `NN_Project_Colab.ipynb` in Colab and run all cells: about nine minutes on a free T4 GPU.
The notebook fetches the dataset itself (a Google Drive id if one is supplied, otherwise any
local archive, otherwise the official repository).

## How the measurement works

- **width** = 2 × mean of the distance transform sampled on the crack skeleton, in pixels
- **length** = crack area ÷ width
- **severity** — hairline < 0.30 mm, medium 0.30–1.00 mm, wide > 1.00 mm
- **action** — "inspect within 30 days" if the class is wide or the crack is longer than 500 mm

The millimetre values use a preset scale (0.5 mm per pixel) for a fixed stand-off and optics.
That is a demonstration convention, not a calibration: a real deployment needs one calibration
per camera height and field of view. The pixel width does not depend on it.

## Numbers

On 120 held-out photographs: pooled F1 **0.855**, IoU **0.747**. Otsu thresholding on the same
images reaches F1 **0.281**, and a single threshold tuned on those images reaches **0.657**.
Inference runs on CPU at roughly 0.5–2 s per photograph.

## Dataset

[Crack](https://github.com/yhlleo/DeepCrack) dataset used for training and evaluation
(Liu, Yao, Lu, Xie and Li, *DeepCrack: A deep hierarchical feature learning architecture for
crack segmentation*, Neurocomputing 338, 2019).

Provided for research and educational use.
