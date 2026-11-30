# Object Detection Under Adverse Driving Conditions: Effects of BDD100K Pretraining, Augmentation, Image Adaptation, and Restoration

## Project Overview

This project compares how accurately and quickly YOLO12m, image-adaptive YOLO12m (IA-YOLO12m), and RT-DETRv2-S detect road objects in fog, at night, in rain, and in snow. The detectors are similar in parameter count and start from COCO-pretrained weights. We compare two training pipelines: fine-tuning directly on ACDC and training first on BDD100K driving scenes before fine-tuning on ACDC. Both pipelines use the same eight detection classes: person, rider, car, truck, bus, train, motorcycle, and bicycle.

The experiments compare each detector under four strategies: baseline training, augmentation, OneRestore image restoration, and OneRestore image restoration with augmentation. We evaluate completed runs on the same 406 held-out ACDC images and report detection accuracy overall, by weather condition, and by object class. We also measure end-to-end latency one image at a time, including restoration when enabled, to assess how much processing time each accuracy gain costs.

Experiments in queue involve running the same training and evaluation procedure on different sized models to compare their impact in performance, such as YOLO12l and RT-DETRv2-M.

## Experiment Scripts

From the repository root, use `python -m scripts.<script_name>` without the `.py` extension (for example, `python -m scripts.run --help`). Alternatively, cd into the scripts directory with `cd scripts` and run the file by name (for example, `python run.py --help`).

| Script | Purpose |
| --- | --- |
| [preprocess.py](scripts/preprocess.py) | Converts the original BDD100K and ACDC images and annotations into YOLO-format datasets for training and evaluation. |
| [prepare_onerestore.py](scripts/prepare_onerestore.py) | Packages the pretrained OneRestore weights once for experiments that use image restoration. |
| [run.py](scripts/run.py) | Trains the selected detector on ACDC, optionally training on BDD100K first, and saves checkpoints and training logs. |
| [evaluate.py](scripts/evaluate.py) | Tests a run’s best checkpoint on held-out ACDC images and records overall, per-weather, and per-class detection scores plus per-image latency. |
| [compare.py](scripts/compare.py) | Reads saved results for the runs selected in the comparison configuration and generates side-by-side tables and figures. |

### Text logs

Each command keeps its Python console output visible and writes a UTF-8 text log. Repeating a step or resuming training appends a timestamped entry.

| Command | Log location | Contents |
| --- | --- | --- |
| Preprocess | `data/<dataset>_YOLO/preprocess.txt` | Export progress, split counts, and dataset settings |
| Train | `runs/<experiment>/<timestamp>/training.txt` | Training configuration, progress, selected checkpoint, and epoch metrics for each stage |
| Evaluate | `runs/<experiment>/<timestamp>/evaluation/evaluation.txt` | Test configuration, overall, per-weather and per-class AP, and latency summary |
| Compare | `comparisons/comparison_<timestamp>/comparison.txt` | Selected run paths, comparison output, and final score and latency tables |

## Quick Instructions

Run the commands below from the repository root. The example used below runs **IA-YOLO12m with augmentation on ACDC only** from [configs/experiments.json](configs/experiments.json). You can substitute any experiment name from [configs/experiments.json](configs/experiments.json).

To see the arguments and options for any script in `scripts/`, add `--help` to its command, for example `python -m scripts.run --help`.

1. **Download and arrange the datasets.**

    **BDD100K**
    
    1. Open the [Hugging Face dataset files](https://huggingface.co/datasets/Novacrantz/Adverse_Weather_Object_Detection/tree/main). Download `bdd100k_images_100k.zip`, `bdd100k_labels_images_train.json`, and `bdd100k_labels_images_val.json`.
    
    2. Extract the ZIP and locate the `100k/` folder containing `train/`, `val/`, and `test/`. Create `data/BDD100k/images/` and move `train/` and `val/` directly into it. You may discard the extracted `test/` folder to save space. BDD100K keeps its test bounding-box annotations private, so this project uses only its training and validation splits.
    
    3. Create `data/BDD100k/labels/` and move both downloaded JSON files into it, keeping their original filenames.
    
    **ACDC**
    
    1. Open the [Hugging Face dataset files](https://huggingface.co/datasets/Novacrantz/Adverse_Weather_Object_Detection/tree/main) and download the adverse-condition images (`rgb_anon_trainvaltest.zip`) and object-detection annotations (`gt_detection_trainval.zip`).
    
    2. Extract `rgb_anon_trainvaltest.zip`, locate the inner `rgb_anon/` folder, and move it directly into `data/ACDC/`. Keep its weather and sequence folders intact.
    
    3. Extract `gt_detection_trainval.zip` and move its inner `gt_detection/` folder directly into `data/ACDC/`. Check the resulting layout below.

    ```text
    data/
    ├── ACDC/
    │   ├── rgb_anon/
    │   │   ├── fog/
    │   │   │   ├── train/<sequence>/*_rgb_anon.png
    │   │   │   └── val/<sequence>/*_rgb_anon.png
    │   │   ├── night/    (same layout as fog/)
    │   │   ├── rain/     (same layout as fog/)
    │   │   └── snow/     (same layout as fog/)
    │   └── gt_detection/
    │       ├── instancesonly_train_gt_detection.json
    │       └── instancesonly_val_gt_detection.json
    └── BDD100k/
        ├── images/
        │   ├── train/*.jpg
        │   └── val/*.jpg
        └── labels/
            ├── bdd100k_labels_images_train.json
            └── bdd100k_labels_images_val.json
    ```

2. **Set up the environment.** On a Windows PC that supports CUDA and runs an NVIDIA GPU, open PowerShell and run:

    ```powershell
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    ```

3. **Process the datasets once.** 

    To process both datasets create their YOLO directories, run:
    ```powershell
    python -m scripts.preprocess
    ```

    To process ACDC and create its YOLO directory, run:
    ```powershell
    python -m scripts.preprocess --dataset acdc
    ```
    
    To process BDD100K and create its YOLO directory, run:
    ```powershell
    python -m scripts.preprocess --dataset bdd100k
    ```
  
    Refer to [Prepare the datasets](#prepare-the-datasets) for additional information.

4. **Prepare OneRestore once (image restoration experiments only).** Skip to step 5 for baseline or augmentation-only runs.

    1. From the project root, clone the upstream repository:

        ```powershell
        git clone https://github.com/gy65896/OneRestore.git OneRestore/
        ```

    2. Download `embedder_model.tar` and `onerestore_cdd-11.tar` from the [OneRestore weights page](https://huggingface.co/gy65896/OneRestore/tree/main). Place both files in `OneRestore/ckpts/`, creating the folder if needed. Leave both archives intact.
    
    3. With the environment from step 2 active, run:

        ```powershell
        python -m pip install -r requirements_onerestore_prep.txt
        python -m scripts.prepare_onerestore OneRestore
        ```

      This creates `pretrained_weights/onerestore.pt`. In step 5, choose a restoration configuration such as `ia_yolo_restored_augmented_acdc_only`. The first run restores the training and validation images for each dataset it uses and saves them to disk. Depending on your GPU, restoration can take several hours. Allow approximately 95 GB of additional disk space for BDD100K and 5 GB for ACDC. Later runs with the same dataset and restoration settings can reuse the saved images.

5. **Choose and train an experiment.** This command trains just the example **IA-YOLO12m with augmentation on ACDC only** configuration:

    ```powershell
    python -m scripts.run ia_yolo_augmented_acdc_only
    ```

6. **Evaluate the trained detector.** Replace `<timestamp>` with the folder name printed during training. Pass the top-level ACDC run folder, including for two-stage runs:

    ```powershell
    python -m scripts.evaluate "runs/ia_yolo_augmented_acdc_only/<timestamp>"
    ```

    The run’s `evaluation/` folder contains `average_precision.csv` for detection scores and `latency.csv` for timing.

7. **Compare experiments.** After evaluating at least two runs, set the `runs` entries in [configs/comparisons.json](configs/comparisons.json) to their timestamped folders. Run `python -m scripts.compare` to generate tables and figures under `comparisons/`. See the [comparison JSON example](#generate-comparison-figures).

## Results

The comparison below covers 12 baseline and augmented configurations evaluated on the same 406 held-out ACDC images. Overall and weather scores are mAP50–90 (%). Class scores are AP50–90 (%). Bold values mark the highest score in each accuracy column and the lowest mean latency.

Augmented RT-DETRv2-S led overall (40.96%), followed by baseline RT-DETRv2-S (40.23%). For YOLO12m, augmentation lowered overall mAP from 34.90% to 33.18% with ACDC-only training and raised it from 34.85% to 38.36% after BDD100K pretraining.

![Overall ACDC test mAP50–90 ranked across all 12 configurations](docs/figures/overall_map50_90.png)

### Accuracy and latency

Latency was measured one image at a time on an NVIDIA GeForce RTX 5080 after a 10-image warm-up, from a decoded RGB frame to final detections on the CPU. Baseline RT-DETRv2-S with BDD100K pretraining was fastest at 38.01 ms/image.

![Overall ACDC test mAP50–90 versus mean end-to-end latency](docs/figures/accuracy_latency.png)

| Training data | Detector and strategy | Overall mAP50–90 (%) | Mean latency (ms/image) |
| --- | --- | ---: | ---: |
| ACDC only | YOLO12m Baseline | 34.90 | 48.94 |
| ACDC only | YOLO12m Augmented | 33.18 | 49.13 |
| ACDC only | IA-YOLO12m Baseline | 34.27 | 53.39 |
| ACDC only | IA-YOLO12m Augmented | 32.34 | 53.87 |
| ACDC only | RT-DETRv2-S Baseline | 37.62 | 39.20 |
| ACDC only | RT-DETRv2-S Augmented | 39.44 | 39.19 |
| BDD100K → ACDC | YOLO12m Baseline | 34.85 | 49.21 |
| BDD100K → ACDC | YOLO12m Augmented | 38.36 | 49.18 |
| BDD100K → ACDC | IA-YOLO12m Baseline | 37.40 | 53.41 |
| BDD100K → ACDC | IA-YOLO12m Augmented | 37.92 | 53.41 |
| BDD100K → ACDC | RT-DETRv2-S Baseline | 40.23 | **38.01** |
| BDD100K → ACDC | RT-DETRv2-S Augmented | **40.96** | 40.01 |

### Detection accuracy by weather

Baseline IA-YOLO12m led in fog (61.84%) and at night (31.74%). Augmented RT-DETRv2-S led in rain after BDD100K pretraining (35.73%) and in snow with ACDC-only training (49.51%).

![ACDC test mAP50–90 for each configuration in fog, night, rain, and snow](docs/figures/per_weather_map50_90.png)

| Training data | Detector and strategy | Fog | Night | Rain | Snow |
| --- | --- | ---: | ---: | ---: | ---: |
| ACDC only | YOLO12m Baseline | 54.75 | 21.87 | 32.35 | 42.31 |
| ACDC only | YOLO12m Augmented | 55.22 | 21.63 | 31.12 | 40.73 |
| ACDC only | IA-YOLO12m Baseline | 53.17 | 27.30 | 28.25 | 40.42 |
| ACDC only | IA-YOLO12m Augmented | 49.94 | 19.74 | 32.70 | 41.47 |
| ACDC only | RT-DETRv2-S Baseline | 53.29 | 29.54 | 30.76 | 48.86 |
| ACDC only | RT-DETRv2-S Augmented | 57.54 | 30.57 | 32.15 | **49.51** |
| BDD100K → ACDC | YOLO12m Baseline | 54.53 | 28.02 | 29.14 | 43.46 |
| BDD100K → ACDC | YOLO12m Augmented | 59.83 | 28.08 | 34.62 | 48.86 |
| BDD100K → ACDC | IA-YOLO12m Baseline | **61.84** | **31.74** | 30.38 | 45.39 |
| BDD100K → ACDC | IA-YOLO12m Augmented | 60.64 | 28.27 | 33.16 | 46.15 |
| BDD100K → ACDC | RT-DETRv2-S Baseline | 57.53 | 30.50 | 34.59 | 46.15 |
| BDD100K → ACDC | RT-DETRv2-S Augmented | 57.57 | 31.02 | **35.73** | 47.82 |

### Detection accuracy by class

Cars had the highest class AP in every run. Baseline IA-YOLO12m with BDD100K pretraining reached the highest car AP (77.46%). Baseline IA-YOLO12m led on trucks (54.18%), while augmented RT-DETRv2-S led on people (51.08%), buses (32.31%), and motorcycles (40.76%).

![ACDC test AP50–90 for each of the eight classes across all 12 configurations](docs/figures/per_class_ap50_90.png)

| Training data | Detector and strategy | Person | Rider | Car | Truck | Bus | Train | Motorcycle | Bicycle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACDC only | YOLO12m Baseline | 45.44 | 16.45 | 70.09 | 41.22 | 26.95 | 18.49 | 33.22 | **27.32** |
| ACDC only | YOLO12m Augmented | 44.68 | 15.38 | 70.92 | 37.74 | 27.35 | 24.27 | 29.42 | 15.66 |
| ACDC only | IA-YOLO12m Baseline | 45.78 | 13.95 | 70.90 | 36.89 | 27.34 | 30.24 | 30.03 | 19.04 |
| ACDC only | IA-YOLO12m Augmented | 44.36 | 16.29 | 70.95 | 38.29 | 25.71 | 13.64 | 28.81 | 20.68 |
| ACDC only | RT-DETRv2-S Baseline | 46.93 | 19.84 | 72.24 | 47.88 | 25.99 | 27.29 | 35.20 | 25.62 |
| ACDC only | RT-DETRv2-S Augmented | 49.69 | 18.08 | 72.42 | 45.15 | 29.86 | **40.60** | 37.50 | 22.25 |
| BDD100K → ACDC | YOLO12m Baseline | 45.77 | 19.56 | 73.95 | 42.59 | 20.54 | 24.44 | 30.78 | 21.21 |
| BDD100K → ACDC | YOLO12m Augmented | 47.32 | **25.02** | 75.87 | 46.02 | 30.26 | 24.05 | 35.94 | 22.41 |
| BDD100K → ACDC | IA-YOLO12m Baseline | 48.29 | 21.35 | **77.46** | **54.18** | 20.67 | 20.55 | 34.87 | 21.87 |
| BDD100K → ACDC | IA-YOLO12m Augmented | 48.35 | 20.19 | 76.78 | 50.90 | 26.19 | 23.74 | 34.13 | 23.07 |
| BDD100K → ACDC | RT-DETRv2-S Baseline | 50.21 | 23.32 | 75.70 | 48.43 | 30.64 | 34.14 | 37.98 | 21.42 |
| BDD100K → ACDC | RT-DETRv2-S Augmented | **51.08** | 24.78 | 76.06 | 48.57 | **32.31** | 31.53 | **40.76** | 22.59 |

## Datasets

### BDD100K

BDD100K supplies the driving scenes for the first stage of detector training. The archive contains 100,000 JPEG images at 1280 × 720 pixels. Its official split has 70,000 training images, 10,000 validation images, and 20,000 test images. The supplied annotation files cover training and validation. The training file contains records for 69,863 of the 70,000 training images.

Each annotation record describes the scene and the objects in it. Weather and time of day are separate image-level attributes, so a nighttime image can also be rainy. For detection, the project maps object bounding boxes to the eight classes listed above and excludes traffic lights and traffic signs.

### ACDC

ACDC supplies the adverse-condition scenes for fine-tuning and evaluation. The archive contains 4,006 adverse-condition PNG images at 1920 × 1080 pixels and 4,006 corresponding normal-condition reference images. The detectors use the adverse images. ACDC groups them into four conditions: fog, night, rain, and snow.

| Project split | Source in the ACDC archive | Adverse images |
| --- | --- | ---: |
| Training | Official training recordings retained for fine-tuning | 1,246 |
| Validation | One recording per condition held out from official training | 354 |
| Held-out test | Entire official validation split | 406 |

Splitting by recording keeps neighboring frames from the same drive together during fine-tuning and validation. The held-out test set contains 100 fog, 106 night, 100 rain, and 100 snow images. The archive also includes 2,000 official test images with image metadata only, so the project uses the labeled official validation split to score detections.

## Model Architectures

### YOLOv12

The baseline uses the medium YOLOv12 checkpoint, `pretrained_weights/yolo12m.pt`. It predicts candidate boxes and class scores across the image, then uses non-maximum suppression to remove overlapping detections.

### Image-Adaptive YOLOv12

IA-YOLOv12 adds a lightweight convolutional network before the same YOLOv12-medium detector. It predicts image-specific settings for adjustments including gamma, white balance, sharpening, and defogging. Detection loss trains both the adjustment module and the detector. Saved before-and-after previews show how the module changes individual scenes.

### RT-DETRv2

The transformer detector starts from `PekingU/rtdetr_v2_r18vd`. A ResNet-18 backbone extracts image features, and a transformer decoder uses learned object queries to predict a set of boxes and classes. Training matches predictions to labeled objects. The trainer adapts the pretrained detector to the eight shared classes.

## Training Strategies

| Detector | Baseline experiment | Augmentation experiment |
|---|---|---|
| YOLOv12 | `plain_yolo_baseline` | `plain_yolo_augmented` |
| IA-YOLOv12 | `ia_yolo_baseline` | `ia_yolo_augmented` |
| RT-DETRv2 | `rtdetr_baseline` | `rtdetr_augmented` |

**Baseline.** Each detector trains on the original exported images with random augmentation disabled. IA-YOLO retains its learned image adjustments in both experiments because they are part of its architecture.

**Augmentation.** During training, all three detectors use HSV color jitter with hue, saturation, and value gains of 0.015, 0.7, and 0.4, respectively. Each image has a 50% probability of a horizontal flip, with its boxes mirrored accordingly. Validation and held-out testing use the original images.

**OneRestore and OneRestore + Augmentation.** Training prepares a reusable lossless PNG copy of the training and validation splits before the first restored run. Later epochs and experiments reuse those frames for detector training, random augmentation and validation. Allow disk space for both splits. The held-out evaluator runs the frozen restorer on each original test frame in memory.

From the repository root, clone the authors’ code into a local subfolder:

```sh
git clone https://github.com/gy65896/OneRestore.git OneRestore/
```

1. Download `embedder_model.tar` and `onerestore_cdd-11.tar` from the [official pretrained weights](https://huggingface.co/gy65896/OneRestore/tree/main).
2. In Finder or File Explorer, open the cloned `OneRestore` folder. Create a `ckpts` folder there if needed and move both downloaded files into it. Keep the files in their original `.tar` format.
3. From the repository root, choose one environment for the preparation step:

   **Use the existing detector environment.** Activate it as usual, then install the optional dependencies:

   ```sh
   python -m pip install -r requirements_onerestore_prep.txt
   ```

   **Create a preparation-only environment.** With Python 3.12, create a virtual environment beside the detector repository:

   ```sh
   python -m venv ../onerestore-prep
   ```

   On macOS or Linux, activate it with `source ../onerestore-prep/bin/activate`. In Windows PowerShell, use `..\onerestore-prep\Scripts\Activate.ps1`. Then install PyTorch, torchvision, and the preparation dependencies:

   ```sh
   python -m pip install --upgrade pip
   python -m pip install torch torchvision
   python -m pip install -r requirements_onerestore_prep.txt
   ```

4. In the same environment and directory, run:

   ```sh
   python -m scripts.prepare_onerestore OneRestore
   ```

This packages the model once as `pretrained_weights/onerestore.pt`. Set `use_onerestore` in the selected experiment JSON file’s `shared` section for the default, or override it inside an individual experiment. The default is false.

Use `plain_yolo_restored_augmented` for the combined strategy. Restored runs use the configured loader workers and dataset cache settings.

Preview intervals are measured in epochs. `preview_every` controls IA-YOLO previews and `onerestore_preview_every` controls OneRestore previews. Both default to 5. Set either to 0 to disable that preview, or override it for an individual experiment. Enabled previews also run before training and after epoch 1.

### Experiment Status (NVIDIA RTX 5080)

| Training pipeline | Strategy | YOLO12m | IA-YOLO12m | RT-DETRv2-S |
| --- | --- | --- | --- | --- |
| ACDC only | Baseline | Complete | Complete | Complete |
| ACDC only | Augmentation | Complete | Complete | Complete |
| BDD100K → ACDC | Baseline | Complete | Complete | Complete |
| BDD100K → ACDC | Augmentation | Complete | Complete | Complete |

### Experiment Status (RunPod GPU)

| Training pipeline | Strategy | YOLO12m | IA-YOLO12m | RT-DETRv2-S | YOLO12l | IA-YOLO12l | RT-DETRv2-M\* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ACDC only | Baseline | Open | Open | Open | Open | Open | Open |
| ACDC only | Augmentation | Open | Open | Open | Open | Open | Open |
| BDD100K → ACDC | Baseline | Open | Open | Open | Open | Open | Open |
| BDD100K → ACDC | Augmentation | Open | Open | Open | Open | Open | Open |

## File Structure

Use `scripts/` to run the pipeline and `configs/` to select experiments. The detector implementations, dataset readers, and training loops live in `src/`.

```text
.
├── configs/
│   ├── experiments.json                   # Training settings and experiment definitions
│   └── comparisons.json                   # Named runs to compare
├── scripts/
│   ├── preprocess.py                      # Export datasets in YOLO format
│   ├── prepare_onerestore.py              # Package the pretrained restoration model
│   ├── run.py                             # Train or resume an experiment
│   ├── evaluate.py                        # Measure held-out accuracy and latency
│   └── compare.py                         # Generate cross-run tables and figures
├── src/
│   ├── datasets/
│   │   ├── acdc_dataset.py
│   │   ├── BDD100k_dataset.py
│   │   └── restored_training_data.py      # Prepare restored training and validation images
│   ├── models/
│   │   ├── IA_YOLO.py
│   │   ├── image_adaptive_neural_network.py
│   │   └── onerestore.py
│   ├── training/
│   │   ├── train.py                       # Select the detector trainer
│   │   ├── train_YOLO.py                  # YOLO12 and IA-YOLO12
│   │   ├── train_ViT.py                   # RT-DETRv2
│   │   └── image_adjustment_previews.py
│   ├── constants.py                       # Dataset locations and class definitions
│   └── utils.py                           # Configuration loading
├── data/
│   ├── ACDC/                              # Original images and annotations
│   ├── BDD100k/
│   ├── ACDC_YOLO/                         # Generated train, validation, and test splits
│   ├── ACDC_YOLO_restored/<hash>/         # OneRestore training and validation cache
│   ├── BDD100K_YOLO/                      # Generated train and validation splits
│   └── BDD100K_YOLO_restored/<hash>/      # OneRestore training and validation cache
├── pretrained_weights/                    # Local initial detector and restoration weights
├── OneRestore/                            # Optional upstream checkout for model preparation
├── runs/                                  # Per-run checkpoints, logs, and evaluation metrics
├── comparisons/                           # Generated cross-run tables and figures
├── docs/figures/                          # Figures displayed in this README
├── notebooks/
│   └── IA_YOLO12_Pilot.ipynb
├── requirements.txt                       # Detector dependencies
└── requirements_onerestore_prep.txt       # Additional OneRestore preparation dependencies
```

## Dependency Installation

Open PowerShell in the project directory, create a virtual environment, and install the project dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training

Run these commands from the repository root. From inside `scripts/`, you can also use `python run.py --all` or pass individual experiment names.

### Prepare the datasets

Place the extracted ACDC `rgb_anon/` and `gt_detection/` folders under `data/ACDC/`. For BDD100K, place the detection images under `data/BDD100k/images/train/` and `images/val/`, and place `bdd100k_labels_images_train.json` and `bdd100k_labels_images_val.json` under `data/BDD100k/labels/`. Run the exporter from the project directory:

```powershell
python -m scripts.preprocess
```

### Run the experiments

Train all configured experiments, or pass experiment names to run a subset:

```powershell
python -m scripts.run --all
```

```powershell
python -m scripts.run plain_yolo_baseline plain_yolo_augmented
```

To resume only an interrupted YOLO or IA-YOLO experiment, pass its project-relative checkpoint path:

```powershell
python -m scripts.run "runs/ia_yolo_baseline/<timestamp>/bdd100k_pretraining/weights/last.pt"
```

The checkpoint identifies the experiment and stage. A BDD100K resume continues through ACDC fine-tuning. To queue additional fresh experiments, append any configured experiment names after the checkpoint in the order you want them to run. You can also pass experiment names alone as before. NOTE: Resuming training from incomplete sessions only works on the YOLO and IA-YOLO runs. It will not work for the RT-DETR runs.

Settings in `configs/experiments.json` apply to all models unless an experiment overrides them. The best BDD100K checkpoint initializes ACDC fine-tuning. Validation mAP50–95 selects the best checkpoint for each stage.

| Setting | BDD100K | ACDC |
|---|---:|---:|
| Input image size (long side) | 1280 | 1920 |
| Physical batch size, YOLO and IA-YOLO | 4 | 1 |
| Physical batch size, RT-DETR | 8 | 4 |
| Maximum epochs | 30 | 100 |
| Early-stopping patience | 5 | 10 |

The configurations use AdamW, an initial configured learning rate of 0.0001, a nominal batch size of 64, three warmup epochs, and seed 8. The shared `compute_training_map` setting defaults to `false`. Set it to `true` for an experiment to score the training images after each epoch. This will significantly increase training time.

## Testing, Figures, and Metrics

### Evaluate a checkpoint

Each experiment creates a timestamped folder under `runs/<experiment>/`. The top-level folder contains the ACDC run and its `configuration.json`. The `bdd100k_pretraining/` subfolder contains the first training stage. To evaluate the selected ACDC checkpoint, replace the timestamp placeholder with the folder created by your run:

```powershell
python -m scripts.evaluate "runs/plain_yolo_baseline/<timestamp>"
```

Repeat for each run you want to compare. The evaluator writes `evaluation/average_precision.csv` inside each run folder, with overall, per-class, and per-weather scores.

After saving AP, evaluation warms up on up to ten test frames and benchmarks every test image individually. Timing starts with decoded RGB pixels in memory and ends with CPU boxes, labels and scores, including restoration when enabled. The evaluation folder contains `latency_per_image.csv` and `latency.csv` (mean, median and 95th percentile in milliseconds). The comparison plot pairs mean latency with overall held-out mAP50–90.

### Generate comparison figures

In `configs/comparisons.json`, map each display label to the corresponding evaluated run folder. Use the actual timestamp for each experiment:

```json
{
  "runs": {
    "YOLOv12 baseline": "runs/plain_yolo_baseline/<baseline_timestamp>",
    "YOLOv12 augmented": "runs/plain_yolo_augmented/<augmented_timestamp>"
  }
}
```

```powershell
python -m scripts.compare
```

The timestamped output under `comparisons/` includes `final_detection_performance.csv`, a per-class AP figure, per-stage loss and mAP curves, and a manifest identifying the input runs. Training-mAP figures appear only for stages with recorded values.

**Reading the metrics.** Intersection over union (IoU) measures how closely a predicted box overlaps its labeled box. Validation mAP50–95 averages detection precision across classes and IoU thresholds from 0.50 through 0.95 in steps of 0.05. The project's held-out score, **mAP50–90**, uses thresholds through 0.90. Compare detectors using the same split and metric. The overall test score is computed on all 406 images; the weather columns show performance on fog, night, rain, and snow separately.
