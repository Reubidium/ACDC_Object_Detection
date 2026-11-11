# ACDC Object Detection Experiments

Project for comparing YOLOv12, IA-YOLOv12, and RT-DETRv2-S.
RT-DETR has a training/evaluation pipeline awaiting full model verification.
The existing pilot notebook runs plain YOLOv12 and IA-YOLOv12; their integration
with the shared entry points remains pending.

## First experiment: RT-DETRv2-S

The RT-DETR branch now has a training/evaluation pipeline for
[`PekingU/rtdetr_v2_r18vd`](https://huggingface.co/PekingU/rtdetr_v2_r18vd),
the pretrained ResNet-18 RT-DETRv2 small model. YOLOv12 and IA-YOLOv12
remain separate; the generic entry points currently run RT-DETR only.

Use Python 3.11 or 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.train --config configs/rtdetr.yaml --smoke-test --device mps
python -m src.train --config configs/rtdetr.yaml --device cuda
```

The first model load downloads pretrained weights. `auto` selects CUDA if
available, otherwise CPU. Full training is intended for an NVIDIA GPU; CPU
is suitable for the smoke test but slow for full training. The Mac GPU smoke
test has passed with `--device mps` and `PYTORCH_ENABLE_MPS_FALLBACK=1`.
PyTorch 2.9.1 does not implement `grid_sampler_2d_backward` on MPS, so that
operation runs on CPU. This is mixed GPU/CPU execution; native MPS-only training
fails at backward. Set the environment variable before starting Python.
MPS is explicitly selected, not automatic. Full-resolution training is not yet
verified. For a CPU-only smoke test, omit the environment variable and use
`--device cpu`. On NVIDIA hardware, use `--device cuda`.
On a CUDA host, install the appropriate CUDA-enabled PyTorch build if needed.

`configs/rtdetr.yaml` points to the current extracted folders separately:
`data/ACDC` for annotations and `data/rgb_anon_trainvaltest/rgb_anon` for images.
Change both paths when running on Colab or another machine. Relative paths in
the config resolve from the repository root. The script loads 1,600 train and
406 validation images with no additional random split.

Starting settings: 640×640 resizing, batch size 2, four accumulation steps
(effective batch size 8), AdamW with detector LR 1e-4 and backbone LR 1e-5,
50 maximum epochs, cosine decay, gradient clipping, and early stopping after
10 epochs without validation mAP improvement. CUDA mixed precision is enabled;
CPU uses full precision. Horizontal flips are the only random augmentation.
The eight-class prediction heads are reinitialized; compatible pretrained
weights are retained. This is a fine-tuning baseline, not a reproduction of
the paper's full training recipe.

Crowd boxes stay in `data.py` and original evaluation ground truth. The
standard RT-DETR loss matches **non-crowd individual boxes only**. This follows
the upstream processor and does **not** provide crowd-region ignore loss;
unmatched predictions in those regions can still receive background penalties.
This policy is recorded in each run config. COCO evaluation retains crowd flags
and original area, and uses original ACDC category IDs in predictions. Internal
training labels are mapped to 0–7. No YOLO annotation conversion is needed.

Each run gets a new timestamped folder under `logs/rtdetr`,
`checkpoints/rtdetr`, and `figures/rtdetr`. Outputs include training CSV,
per-epoch and best metrics (overall, per weather, and per class), best predictions,
resolved config, environment metadata, training curves, and `best`/`last`
model directories. Both contain model and processor weights for inference.
`last/training_state.pt` additionally stores a complete epoch-boundary training
snapshot for resuming. The best model is selected by
validation COCO bbox mAP@50–95 (AP values are stored on a 0–1 scale).

The smoke test runs one update on two training images and evaluates one image
per weather at 128×128. Its `smoke_` outputs are pipeline checks, not experiment
results. Use the normal run for all reported model comparisons.

Resume an interrupted run from its last completed epoch:

```bash
python -m src.train --resume checkpoints/rtdetr/RUN_ID/last
```

You may also pass the full `last/training_state.pt` path. Resume restores model
weights, AdamW state, cosine scheduler, AMP scaler, best validation score,
early-stopping counter, CSV history, and Python/NumPy/PyTorch/data-shuffle RNG
states. The snapshot includes model/processor configuration, so resume does not
need to download pretrained weights again. It uses the saved experiment config
and continues the original output directories; keep those folders in place.
`--config` is optional and, when supplied, must match the saved config. Device
can be overridden with `--device`, but changing hardware or dependency versions
can change numerical results. The original epoch budget and stopping policy
remain in force; finished runs do not restart.

Snapshots are written after the scheduler advances, then atomically replace
the previous complete state. If interruption happens within an epoch, that
epoch is rerun from its beginning. Resume cannot recover before the first
completed epoch, and older model-only checkpoints are not resumable. Only
`last` has training state; `best` remains the inference/evaluation checkpoint.
Allow additional disk space for AdamW state and the temporary atomic-save file.
Deterministic continuation is tested on CPU; identical CUDA/MPS numerical
results are not guaranteed. Stop the previous process before resuming a run.

Evaluate a saved checkpoint, using its run's resolved config:

```bash
python -m src.evaluate --config logs/rtdetr/RUN_ID/config.yaml \
  --checkpoint checkpoints/rtdetr/RUN_ID/best --split val \
  --output logs/rtdetr/RUN_ID/val_evaluation
python -m src.evaluate --config logs/rtdetr/RUN_ID/config.yaml \
  --checkpoint checkpoints/rtdetr/RUN_ID/best --split test \
  --output logs/rtdetr/RUN_ID/test_predictions
```

The output directory must be new. Official test export covers 2,000 images
and produces COCO-style prediction JSON, not local test metrics; labels are
withheld. Validation reporting uses the original annotation JSON with
pycocotools, retaining crowd annotations. This is local COCO-style evaluation;
follow the benchmark's submission instructions for official test scoring.

## Optional crowd-aware RT-DETR experiment

Keep the standard baseline in `configs/rtdetr.yaml`. The separate configuration
`configs/rtdetr_crowd_aware.yaml` enables the experimental crowd ignore loss:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.train \
  --config configs/rtdetr_crowd_aware.yaml --smoke-test --device mps
# After the baseline finishes, start the separate full experiment:
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.train \
  --config configs/rtdetr_crowd_aware.yaml --device mps
```

Crowds remain excluded from Hungarian matching and denoising target generation.
For an **unmatched** query, a class's negative varifocal-loss term is masked when
intersection with a same-class crowd box divided by predicted-box area is at
least `crowd_ioa_threshold` (initially 0.5). This is a starting experimental
threshold, not a validated optimum. Matched queries retain all classification
supervision, including individually labeled objects inside crowds. Box-regression
losses and the normalization by non-crowd object count are unchanged. The rule
is applied to final decoder, auxiliary decoder, encoder, and denoising losses.
Crowd geometry is carried separately as normalized xyxy boxes and transformed
with training flips/resizing. Predicted geometry is detached for mask decisions.

Checkpoints serialize the policy and threshold, and resume reattaches the
custom loss automatically. Do not switch the policy partway through a baseline
run: the crowd-aware config starts from the same pretrained source with the
same seed/settings and separate `rtdetr_crowd_aware` output folders. Existing
baseline checkpoints remain compatible and keep the standard loss.

Evaluation retains the original COCO rules. Metrics JSON now includes
`with_crowd` and `without_crowd` image subsets in addition to overall and weather
results. These measure individual-object AP on the selected images, not crowd
counting or crowd-box AP. A subset/class with no evaluable objects has null AP.
Compare baseline and crowd-aware runs on identical validation images; the
ignore rule may also reduce supervision of real background inside broad boxes.
This is a custom experimental method, not the official RT-DETR training recipe.

## Layout

```text
ACDC Object Detection/
├── README.md
├── requirements.txt
├── configs/
│   ├── yolov12.yaml
│   ├── rtdetr.yaml
│   └── ia_yolov12.yaml
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── IA_YOLO.py
│   │   ├── image_adaptive_neural_network.py
│   │   ├── yolov12.py
│   │   └── rtdetr.py
│   ├── image_adjustment_previews.py
│   ├── train.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── utils.py
├── tests/
│   ├── test_data.py
│   ├── test_models.py
│   └── test_parameters.py
├── logs/
│   ├── yolov12/
│   ├── rtdetr/
│   └── ia_yolov12/
├── figures/
│   ├── yolov12/
│   ├── rtdetr/
│   └── ia_yolov12/
└── checkpoints/
    ├── yolov12/
    ├── rtdetr/
    └── ia_yolov12/
```

The `ia_yolov12` configuration and output folders correspond to the existing
`src/models/IA_YOLO.py` implementation, whose original filename is preserved.

Keep each model's adapter in its own module. Promote a module to a subpackage
only when it needs multiple implementation files. Share split definitions,
annotation handling, and evaluation metrics; model-specific preprocessing,
losses, and training integration belong in the adapters.

## Dataset and comparison protocol

Use the existing dataset at `data/ACDC/`; do not duplicate images per model.
The intended protocol for this scaffold is the official ACDC split:

| Split | Fog | Night | Rain | Snow | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 400 | 400 | 400 | 400 | 1600 |
| Validation | 100 | 106 | 100 | 100 | 406 |
| Test | 500 | 500 | 500 | 500 | 2000 |

Use validation for checkpoint selection and hyperparameter tuning. Official
test labels are withheld; test metrics require benchmark evaluation. All three
models should use the same split and class mapping. Report mAP@50–95 and AP by
class and weather condition.

The existing root-level YOLO pilot notebook remains separate and still uses its original
1,440/160/406 project split. This scaffold does not change its behavior.

## Dataset loader

After extracting the archives into `data/ACDC/`, use the official splits:

```python
from src.data import ACDCDetection

train = ACDCDetection("data/ACDC", image_set="train")  # 1,600 labeled images
val = ACDCDetection("data/ACDC", image_set="val")      # 406 labeled images
test = ACDCDetection("data/ACDC", image_set="test")    # 2,000 unlabeled images
```

Test loading uses `instancesonly_test_image_info.json`. Each target includes
`has_annotations`: true for train/val, including images with an empty object
list, and false for test. Test targets retain image IDs and paths and have an
empty `objects` list; this does not mean they are ground-truth background images.

Objects preserve `id`, `category_id`, and `area` from the original JSON alongside
`name`, `bbox` (COCO x/y/width/height), and `iscrowd`. Category IDs are original
ACDC IDs, not contiguous training labels. Area is the annotation's original
area, which may differ from bounding-box area. Explicitly ignored annotations
remain excluded; crowd annotations are retained. The existing YOLO notebook
export does not preserve crowd flags and needs separate handling before training.

Run loader regression tests with `python -m unittest discover -s tests -p test_data.py`.

## Generated outputs

Use a unique run directory under each model's output folder to avoid overwriting
experiments, for example `logs/rtdetr/<run_id>/training.csv`. Save matching
training curves, detection confusion matrices, and error examples under
`figures/rtdetr/<run_id>/`, and weights under `checkpoints/rtdetr/<run_id>/`.
Record the config, seed, and pretrained checkpoint used for each run.

Create `experiments.pdf` after experiments have produced results. CSV logs,
PNG figures, model checkpoints, and the report are not fabricated as placeholders.

---

## Existing YOLO pilot guide

The purpose of this initial commit is to demonstrate the data pipeline from the ACDC images and annotations to YOLO training and validation in the pilot notebook. It trains a YOLOv12 detector with a learned brightness and contrast adjustment CNN, followed by a plain YOLOv12 baseline for comparison. The CNN will eventually get updates to do more complex adjustments to the images.

## Existing YOLO pilot files

The core files and documentation included in the repository are:

```text
project_source/
├── IA_YOLO12_Pilot.ipynb              # Start here; runs the experiment
├── src/
│   ├── data.py                       # Loads ACDC images and annotations
│   ├── image_adjustment_previews.py  # Saves before/after adjustment previews
│   └── models/
│       ├── image_adaptive_neural_network.py  # Learns brightness/contrast settings
│       └── IA_YOLO.py                # Combined model, trainer, and settings
├── requirements.txt                  # See the environment note below
├── README.md
├── .gitignore
└── data/
    ├── ACDC/
    │   └── .gitkeep                  # Just a placeholder; download the dataset locally
    └── docs/
        ├── Images/                   # Documentation from rgb_anon_trainvaltest.zip
        │   ├── License.pdf
        │   └── README.md
        └── Labels/                   # Documentation from gt_detection_trainval.zip
            ├── License.pdf
            └── README.md
```

Git does not track empty directories. The `.gitkeep` file retains `data/ACDC/`
without including the downloaded dataset. The two `data/docs/` folders retain
the license PDFs and READMEs supplied with the respective archives.

## 1. Download and place ACDC

Go to [ACDC dataset website](https://acdc.vision.ee.ethz.ch/download) and download these two zips:

- `gt_detection_trainval.zip` — object-detection annotations.
- `rgb_anon_trainvaltest.zip` — anonymized RGB images.

Unzip them and place the extracted `gt_detection` and `rgb_anon` folders directly
inside `data/ACDC/`. Preserve the folders and filenames inside them. The required
layout after extraction is:

```text
data/
├── ACDC/
│   ├── .gitkeep
│   ├── gt_detection/
│   │   ├── instancesonly_train_gt_detection.json
│   │   ├── instancesonly_val_gt_detection.json
│   │   └── ...                       # Other files supplied by ACDC
│   └── rgb_anon/
│       ├── fog/
│       ├── night/
│       ├── rain/
│       └── snow/
│           ├── train/
│           ├── val/
│           └── ...                   # Other archive splits, including references
└── docs/
    ├── Images/                       # License.pdf and README.md from the RGB ZIP
    └── Labels/                       # License.pdf and README.md from the label ZIP
```

Each weather folder contains its own split and sequence folders. For example,
an image path looks like:

```text
data/ACDC/rgb_anon/fog/train/<sequence>/<sequence>_frame_<number>_rgb_anon.png
```

## 2. Run the pilot notebook

Run the notebook from the repository root so imports from `src` and relative
dataset paths resolve correctly.

**TODO:** Need to create a `requirements.txt` to create consistent working environments

The project uses these labeled images:

| Project split | Source | Images |
|---|---|---:|
| Training | Official adverse-condition training images | 1,440 |
| Validation | Held out from the same official training split | 160 |
| Test | Official labeled adverse-condition validation split | 406 |

Training and validation contain 360 and 40 images per weather condition,
respectively. The official unlabeled test split and normal reference images are
excluded.

## 3. Generated dataset

The notebook copies original image files unchanged and writes corresponding YOLO
labels. It creates this directory automatically:

```text
data/ACDC_YOLO/
├── ACDC.yaml                         # Paths and eight class names used for training
├── images/
│   ├── train/                        # 1,440 PNG images
│   ├── val/                          # 160 PNG images
│   └── test/                         # 406 PNG images
└── labels/
    ├── train/                        # Matching .txt files
    ├── val/
    └── test/
```

Each PNG has a matching `.txt` label file with the same filename stem. An image
without retained objects has an empty label file.

The same seed and settings allow the export to be reused. If the guard finds
files outside the current split, set `YOLO_DATASET_PATH` to a fresh path such as
`Path("./data/ACDC_YOLO_run2")` and rerun from the top.

## 4. Outputs from each pilot run

Each complete notebook execution creates two new timestamped training folders.
The IA and plain runs receive separate timestamps:

```text
runs/
├── ACDC_IA_<timestamp>/
│   └── IA-YOLO_Pilot/
│       ├── args.yaml
│       ├── results.csv
│       ├── results.png
│       ├── weights/
│       │   ├── best.pt
│       │   └── last.pt
│       └── refinements/
│           └── train/
│               ├── settings.csv
│               ├── epoch_0000/       # Before training
│               ├── epoch_0001/       # After the first epoch
│               └── epoch_0003/       # Final previews for a three-epoch pilot
│                   ├── <image>_refined.png
│                   └── <image>_comparison.jpg
└── ACDC_Plain_<timestamp>/
    └── YOLO_Pilot/
        ├── args.yaml
        ├── results.csv
        ├── results.png
        └── weights/
            ├── best.pt
            └── last.pt
```

`<timestamp>` has the form `YYYY-MM-DD_HH-MM-SS_microseconds`. Ultralytics may
also save other training and validation plots in these folders.

- `args.yaml` records settings; `results.csv` and `results.png` contain
  epoch-by-epoch losses and validation metrics.
- `best.pt` is selected using validation performance; `last.pt` comes from the
  final completed epoch.
- IA previews use fixed internal-validation scenes, normally one per weather.
  Adjusted PNGs and comparison JPGs are saved before training, after epoch one,
  every `PREVIEW_EVERY` epochs (currently five), and at the final epoch.
  `settings.csv` records brightness and contrast. `SHOW_TRAIN_PREVIEWS = False`
  disables notebook display while keeping saved files.

The pilot exports the 406-image test split but does not run held-out test
assessment or a separate prediction step. The metrics shown by this notebook are
validation results.

**TODO:** Need to update pilot notebook to run test set.