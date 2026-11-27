# Object Detection Under Adverse Driving Conditions: Comparing Detector Architectures and Training Strategies

## Project Overview

This project studies how accurately three object detectors locate and classify road users in fog, nighttime, rain, and snow. Each detector starts from COCO-pretrained weights, trains on BDD100K driving scenes, and then fine-tunes on ACDC. All models use the same eight detection classes: person, rider, car, truck, bus, train, motorcycle, and bicycle.

The experiments compare architectures under the same training strategy and measure the effect of augmentation within each architecture. Reporting detection accuracy separately for each weather condition shows whether an overall improvement carries over to difficult conditions such as nighttime.

## Results

The six runs below used the same 406-image ACDC held-out test set. All scores are detection mAP50–90 (%). Bold values mark the highest score in each column across both training pipelines.

| Training data | Detector and strategy | Overall | Fog | Night | Rain | Snow |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ACDC only | Plain YOLO12m | 34.91 | 54.79 | 21.90 | 32.35 | 42.31 |
| ACDC only | Augmented YOLO12m | 33.17 | 55.22 | 21.62 | 31.10 | 40.73 |
| ACDC only | IA-YOLO12m | 34.27 | 53.16 | 27.29 | 28.25 | 40.43 |
| BDD100K → ACDC | Plain YOLO12m | 34.85 | 54.53 | 28.01 | 29.20 | 43.48 |
| BDD100K → ACDC | Augmented YOLO12m | **38.37** | 59.81 | 28.10 | **34.62** | **48.85** |
| BDD100K → ACDC | IA-YOLO12m | 37.41 | **61.84** | **31.78** | 30.39 | 45.39 |

Plain YOLO12m scored highest overall among the ACDC-only runs (34.91%). With BDD100K training before ACDC fine-tuning, augmented YOLO12m led overall (38.37%) and in rain and snow. IA-YOLO12m scored highest in fog (61.84%) and at night (31.78%). Night had the lowest score for every configuration.

Comparing each configuration across pipelines, overall mAP changed by −0.06 percentage points for plain YOLO12m, +5.20 for augmented YOLO12m, and +3.14 for IA-YOLO12m. The plain model’s nearly unchanged overall score masks a 6.11-point gain at night and a 3.15-point drop in rain. These differences describe one run per configuration.

### Detection accuracy by class

Both figures show AP50–90 for each object class on the same 406 held-out ACDC images. They use the same vertical scale and detector colors.

**ACDC-only training**

![Per-class AP50–90 for plain, augmented, and image-adaptive YOLO12m trained on ACDC](docs/figures/acdc_only_per_class_ap.png)

**BDD100K training followed by ACDC fine-tuning**

![Per-class AP50–90 for the same three detectors trained on BDD100K and fine-tuned on ACDC](docs/figures/bdd100k_acdc_per_class_ap.png)

Cars had the highest AP in all six runs, at approximately 70–77%. With the full pipeline, IA-YOLO12m led on trucks at about 54% AP, ahead of augmented YOLO12m (46%) and plain YOLO12m (43%).

Bicycle detection illustrates how the effect of augmentation varied with the training data. With ACDC-only training, plain YOLO12m reached about 27% bicycle AP and augmented YOLO12m reached about 16%. With the full pipeline, all three detectors scored around 21–22% on bicycles.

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

### Experiment status

| Training pipeline | Strategy | YOLO12m | IA-YOLO12m | RT-DETRv2 |
| --- | --- | --- | --- | --- |
| ACDC only | Baseline | Complete | Complete | Planned |
| ACDC only | Augmentation | Complete | Planned | Planned |
| ACDC only | OneRestore | Planned | Planned | Planned |
| ACDC only | OneRestore + Augmentation | Planned | Planned | Planned |
| BDD100K → ACDC | Baseline | Complete (rerun in progress) | Complete (rerun in progress) | In progress |
| BDD100K → ACDC | Augmentation | Complete (rerun in progress) | In progress | In progress |
| BDD100K → ACDC | OneRestore | Planned | Planned | Planned |
| BDD100K → ACDC | OneRestore + Augmentation | Planned | Planned | Planned |

## File Structure

```text
configs/
    experiments.json                 Shared settings and per-experiment overrides
    comparisons.json                 Named run folders for evaluation comparisons
data/
    BDD100k/                         Original BDD100K images and detection labels
    ACDC/                            Original ACDC images and detection labels
    BDD100K_YOLO/                    Exported BDD100K train and validation splits
    ACDC_YOLO/                       Exported ACDC splits and test crowd annotations
src/datasets/BDD100k_dataset.py             BDD100K annotation reader and class mapping
src/datasets/acdc_dataset.py                ACDC annotation reader
src/constants.py                            Dataset paths and shared class definitions
scripts/preprocess.py                       Split preparation and YOLO-format export
scripts/run.py                              Experiment selection and two-stage training
src/training/train.py                       Dispatch to the selected detector trainer
src/training/train_YOLO.py                  Plain YOLO and IA-YOLO training
src/models/IA_YOLO.py                       IA-YOLO model and trainer
src/models/image_adaptive_neural_network.py Learned image adjustments
src/training/image_adjustment_previews.py   Adjustment previews and filter settings
src/training/train_ViT.py                   RT-DETRv2 training and validation
scripts/evaluate.py                         Held-out ACDC evaluation for one checkpoint
scripts/compare.py                          Cross-run tables and figures
notebooks/IA_YOLO12_Pilot.ipynb      Initial IA-YOLO pilot notebook
requirements.txt                     Detector dependencies
requirements_onerestore_prep.txt          Additional dependencies for packaging OneRestore
runs/                                Generated checkpoints, logs, and evaluations
comparisons/                         Generated comparison tables and figures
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

Train all six configurations, or pass experiment names to run a subset:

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

All six configurations use AdamW, an initial configured learning rate of 0.0001, a nominal batch size of 64, three warmup epochs, and seed 8. The shared `compute_training_map` setting defaults to `false`. Set it to `true` for an experiment to score the training images after each epoch.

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
