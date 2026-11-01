# Getting Started

The purpose of this initial commit is to demonstrate the data pipeline from the ACDC images and annotations to YOLO training and validation in the pilot notebook. It trains a YOLOv12 detector with a learned brightness and contrast adjustment CNN, followed by a plain YOLOv12 baseline for comparison. The CNN will eventually get updates to do more complex adjustments to the images.

## Current Project structure

The core files and documentation included in the repository are:

```text
project_source/
├── IA_YOLO12_Pilot.ipynb              # Start here; runs the experiment
├── acdc_dataset.py                   # Loads ACDC images and annotations
├── image_adaptive_neural_network.py  # Learns brightness/contrast settings
├── IA_YOLO.py                        # Combined model, trainer, and training settings
├── image_adjustment_previews.py      # Saves before/after adjustment previews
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