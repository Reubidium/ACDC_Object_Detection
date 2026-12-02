# Getting Started

See [the experiment README](README_EXPERIMENTS.md) for the executed single-stage
ACDC + BDD runs and the new BDD-to-ACDC two-stage workflow, including settings,
recorded results, dataset splits, and training/resume commands.

The purpose of this initial commit is to demonstrate the data pipeline from the ACDC images and annotations to YOLO training and validation in the pilot notebook. It trains a YOLOv12 detector with a learned brightness and contrast adjustment CNN, followed by a plain YOLOv12 baseline for comparison. The CNN will eventually get updates to do more complex adjustments to the images.

## Recorded RT-DETR results

Snapshot: 28 November 2026. Detailed settings, per-class/weather evaluation,
training times, and local/Azure artifacts are in [README_EXPERIMENTS.md](README_EXPERIMENTS.md).

| Run | Completed epochs | Best validation mAP50-95 | Validation set | Held-out ACDC mAP50-95 |
|---|---:|---:|---|---:|
| Local plain RT-DETR, 640 | 74 | 27.34% | Pooled ACDC + BDD | **24.00%** |
| Local image-adaptive RT-DETR, 640 | 56 | 27.45% | Pooled ACDC + BDD | **25.27%** |
| Azure image-adaptive RT-DETR, 1280 | 31; canceled during epoch 32 | 31.47% | Pooled ACDC + BDD | Unavailable: checkpoint needed |
| Latest local plain RT-DETR, 960 | 20; stopped during epoch 21 to switch workflows | 31.14% | ACDC only | **27.82%** |

These are detection AP scores, not classification accuracy. Pooled and ACDC-only
validation scores are not directly comparable. The recorded runs above used the
mixed pool or the 40,000-image BDD subset. The code now trains on the official
BDD100K split first (about 69,863 labeled training images and 10,000 validation
images) at image size 1280 for up to 30 epochs, patience 5, then fine-tunes on
the ACDC recording split (1,246 / 354 / 406) at image size 1920 for up to 100
epochs, patience 10. Augmented runs use HSV + flip only. RT-DETR has no
image-adaptive front end. Held-out scoring uses IoU 0.50 to 0.90. An ACDC-only
run skips the BDD stage and uses that ACDC schedule. See the
[Azure job instructions](azure/README.md#official-bdd-to-acdc-job).
The adaptive 640 and plain 960 held-out scores were measured on 27 November 2026.
The copied Azure folder contains logs and an epoch CSV, but no checkpoint weights
for held-out evaluation; its validation score is already recorded in the table.

## Current Project structure

The core files and documentation included in the repository are:

```text
ACDC_Object_Detection/
├── README.md
├── requirements.txt
├── pytest.ini
├── IA_YOLO12_Pilot.ipynb              # Original pilot notebook (imports from src/)
├── configs/
│   ├── primary.yaml                   # plain_yolo, ia_yolo, yolo_augmented
│   └── vit_baseline.yaml              # rtdetr (ViT baseline)
├── src/
│   ├── data.py                        # ACDC loading, YOLO export, RT-DETR dataset
│   ├── models/
│   │   ├── image_adaptive.py          # ImageAdaptiveCNN filter front end
│   │   ├── ia_yolo.py                 # IA-YOLO model, validator, trainer
│   │   └── rtdetr.py                  # RT-DETRv2 loader (see README_RTDETR.md)
│   ├── train.py                       # Experiment launcher and trainers
│   ├── evaluate.py                    # Test-split evaluation
│   ├── metrics.py                     # AP calculations
│   └── utils.py                       # Config loading, device choice, plots, IA previews
├── tests/                             # Run with: python -m pytest
├── logs/                              # Training logs you choose to keep
├── figures/                           # Figures for write-ups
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

## 0. Set up the virtual environment

All training and evaluation runs inside the project's `.venv` (not tracked by git). From the repository root:

```powershell
py -m venv .venv                          # once
.\.venv\Scripts\Activate.ps1              # every new terminal (or call .\.venv\Scripts\python.exe directly)
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest                          # sanity check
```

`requirements.txt` pins the CUDA 13.0 build of PyTorch, which supports GPUs from compute capability 7.5 (RTX 20-series and newer).
On an older GPU such as the Quadro P4000 (6.1), replace it with the CUDA 12.6 build, which still includes those kernels:

```powershell
python -m pip install --force-reinstall --no-deps torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
```

Run every command below (`python -m src.data`, `src.train`, `src.evaluate`) with this environment active.
In Cursor/VS Code, select `.venv\Scripts\python.exe` as the interpreter (the repo's `.vscode/settings.json` already does).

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

## 2. Run the experiments

Install the pinned packages from `requirements.txt`, then run everything from the repository root:

```text
python -m src.data                                          # export data/ACDC_YOLO
python -m src.train --config configs/primary.yaml ia_yolo   # or plain_yolo, yolo_augmented, --all
python -m src.train --config configs/vit_baseline.yaml rtdetr   # ACDC only, image size 1920, 100 epochs
python -m src.two_stage                                          # BDD at 1280, then ACDC at 1920
python -m src.evaluate runs/<experiment>/<timestamp>        # test scores: mAP50-95, mAP50, mAP75, recall (overall, per class, per weather) -> evaluation/average_precision.csv
python -m src.report runs/<a> runs/<b>                       # compare evaluated runs side by side
python -m pytest                                            # unit tests
```

### Train on Azure Machine Learning

For the full ACDC + BDD100K export (about 32k training images), use a GPU compute cluster in
[Azure ML](https://ml.azure.com) instead of the local Quadro P4000. See **`azure/README.md`** for the
portal checklist (workspace, GPU compute, data upload) and the submit commands. Job files live in
`azure/` (`environment.yml`, `job.yml`).

### Evaluation outputs

`python -m src.evaluate runs/<experiment>/<timestamp>` writes `runs/<experiment>/<timestamp>/evaluation/`:

- `report.md`: the training setup (model, data counts and split, image size, optimizer, epochs run, best epoch),
  the quantitative test results (mAP50-95, mAP50, mAP75 and recall, overall, per class and per weather), and the figures.
- `average_precision.csv`: the numbers behind the tables.
- `average_precision.png`: bar charts of mAP and AP overall, per class and per weather.
- `training_curves.png`: training loss and validation mAP50-95 per epoch.

`python -m src.report runs/<a> runs/<b> ...` compares runs that were already evaluated and writes
`figures/comparison/comparison.md` and `comparison.png` (mAP50-95 overall and per weather).

### Data splits

ACDC's official labeled train set has 1,600 images (400 per weather). One whole recording
from each weather is held out of that set for validation, so frames from the same drive
do not appear in both train and validation. Those recordings are fog `0476`, night `0351`,
rain `0402`, and snow `0122` (354 images). The remaining 1,246 official-train images are
the training set. The test set is the official labeled validation split (406 images:
100 fog, 106 night, 100 rain, 100 snow). The official unlabeled test split is not used.

BDD is not mixed into that ACDC export. Pretraining uses the official BDD100K split:
about 69,863 labeled training images (the detection file lists 70,000 images, and images
without a label record are skipped) and 10,000 official validation images, including
clear daytime. Download BDD100K from [dl.cv.ethz.ch/bdd100k/data](https://dl.cv.ethz.ch/bdd100k/data/)
(see the [BDD100K download page](https://doc.bdd100k.com/download.html)). Get **100K Images**
and **Detection 2020 Labels**, and extract them so `data/BDD100K/` contains
`images/100k/{train,val}/*.jpg` and `labels/det_{train,val}.json`.

```text
python -m src.data                                      # ACDC recording split -> data/ACDC_YOLO
python -m src.prepare_two_stage                         # official BDD + ACDC recording split
python -m src.two_stage                                 # train BDD, then fine-tune ACDC
python -m src.two_stage --acdc-only                     # ACDC only, starting from COCO
```

| Project split | Source | Images |
|---|---|---:|
| ACDC training | Official train, minus one recording per weather | 1,246 |
| ACDC validation | Held-out recordings `0476`, `0351`, `0402`, `0122` | 354 |
| ACDC test | Official labeled validation split | 406 |
| BDD training | Official labeled training images | about 69,863 |
| BDD validation | Official validation split | 10,000 |

## 3. Generated dataset

The notebook copies original image files unchanged and writes corresponding YOLO
labels. It creates this directory automatically:

```text
data/ACDC_YOLO/
├── ACDC.yaml                         # Paths and eight class names used for training
├── images/
│   ├── train/                        # 1,246 PNG images
│   ├── val/                          # 354 PNG images
│   └── test/                         # 406 PNG images
└── labels/
    ├── train/                        # Matching .txt files
    ├── val/
    └── test/
```

Each PNG has a matching `.txt` label file with the same filename stem. An image
without retained objects has an empty label file.

The same seed and settings allow the export to be reused. If the guard finds
files outside the current split, set `YOLO_DATASET_PATH` in `src/data.py` to a fresh
path such as `PROJECT_ROOT / "data" / "ACDC_YOLO_run2"` and rerun the export.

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
