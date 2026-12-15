# Object Detection Under Adverse Driving Conditions

Comparing YOLO12, Image-Adaptive YOLO12, and RT-DETRv2 across model sizes, augmentation, and BDD100K pretraining.

## Project Overview

This project compares detection accuracy and processing speed in fog, night, rain, and snow.

We test six detectors under four training conditions, giving **24 experiments**:

- ACDC only, baseline.
- ACDC only, augmented.
- BDD100K pretraining → ACDC, baseline.
- BDD100K pretraining → ACDC, augmented.

All detectors start from COCO-pretrained detection weights. They predict the same eight classes: person, rider, car, truck, bus, train, motorcycle, and bicycle.

| Comparison group | YOLO detector | Image-adaptive detector | Transformer detector |
| --- | --- | --- | --- |
| Medium YOLO / small RT-DETR | YOLO12m | IA-YOLO12m | RT-DETRv2-S, ResNet-18 |
| Large YOLO / medium RT-DETR | YOLO12l | IA-YOLO12l | RT-DETRv2-M* r34, ResNet-34 |

These are approximate size pairings, not identical architectures or computational workloads. YOLO12m has approximately 20.2 million parameters, while YOLO12l has approximately 26.4 million. IA-YOLO adds a small learned image-adjustment module.

YOLO12s was excluded to keep the comparison closer to the available RT-DETR model sizes.

## Current Status

**All 24 experiments completed training and held-out accuracy evaluation.**

| Training pipeline | Strategy | YOLO12m | IA-YOLO12m | RT-DETR-S | YOLO12l | IA-YOLO12l | RT-DETR-M* r34 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ACDC only | Baseline | Complete | Complete | Complete | Complete | Complete | Complete |
| ACDC only | Augmented | Complete | Complete | Complete | Complete | Complete | Complete |
| BDD → ACDC | Baseline | Complete | Complete | Complete | Complete | Complete | Complete |
| BDD → ACDC | Augmented | Complete | Complete | Complete | Complete | Complete | Complete |

We measured latency for all 24 checkpoints on the same GPU.

Earlier results using mismatched physical batch sizes are superseded and are not included in the current accuracy tables.

## Results

All experiments use the same 406 held-out ACDC images.

**Test accuracy is mAP50–90.** This matches the existing repository evaluator, which averages IoU thresholds from 0.50 through 0.90 in steps of 0.05.

**Validation accuracy is mAP50–95.** This metric selects the best checkpoint during training. It includes the additional 0.95 IoU threshold and should not be treated as interchangeable with the test metric.

Each experiment uses one training seed. Small differences are preliminary; repeated seeds would be needed to assess their consistency.

### Overall Test Accuracy

All values are mAP50–90 (%).

| Detector | ACDC baseline | ACDC augmented | BDD → ACDC baseline | BDD → ACDC augmented |
| --- | ---: | ---: | ---: | ---: |
| YOLO12m | 35.31 | 36.31 | 37.55 | 40.24 |
| IA-YOLO12m | 37.38 | 35.94 | 38.26 | 38.61 |
| RT-DETR-S | 38.33 | 37.37 | 41.54 | 39.94 |
| YOLO12l | 32.83 | 34.86 | 39.60 | 40.90 |
| IA-YOLO12l | 34.21 | 36.35 | 39.62 | 41.74 |
| RT-DETR-M* r34 | 41.49 | 41.12 | 44.73 | **45.63** |

![Overall test accuracy across all 24 experiments](docs/figures/new_results/overall_accuracy.png)

### Main Findings

- **RT-DETR-M* r34 with BDD pretraining and augmentation leads at 45.63%.**
- The best IA-YOLO model is large, augmented, with BDD pretraining: **41.74%**.
- The best plain YOLO model is large, augmented, with BDD pretraining: **40.90%**.
- BDD pretraining improves all 12 matched comparisons.
- Augmentation has mixed effects.
- Increasing YOLO model size does not consistently improve accuracy.
- IA-YOLO improves some configurations but does not consistently outperform plain YOLO.

### Effect of BDD100K Pretraining

Each value compares BDD → ACDC against ACDC-only training for the same detector and augmentation setting. Values are percentage-point changes in test mAP50–90.

| Detector | BDD gain, baseline | BDD gain, augmented |
| --- | ---: | ---: |
| YOLO12m | +2.24 | +3.94 |
| IA-YOLO12m | +0.88 | +2.66 |
| RT-DETR-S | +3.22 | +2.58 |
| YOLO12l | +6.77 | +6.05 |
| IA-YOLO12l | +5.41 | +5.39 |
| RT-DETR-M* r34 | +3.24 | +4.52 |

BDD pretraining is the most consistent improvement in these runs. The large YOLO models gain more than their medium counterparts in these matched comparisons.

### Effect of Augmentation

Each value compares augmented training against baseline training for the same detector and dataset pipeline. Values are percentage-point changes in test mAP50–90.

| Detector | Augmentation gain, ACDC only | Augmentation gain, BDD → ACDC |
| --- | ---: | ---: |
| YOLO12m | +1.00 | +2.69 |
| IA-YOLO12m | −1.44 | +0.35 |
| RT-DETR-S | −0.96 | −1.60 |
| YOLO12l | +2.02 | +1.30 |
| IA-YOLO12l | +2.14 | +2.12 |
| RT-DETR-M* r34 | −0.37 | +0.90 |

The augmentation recipe helps plain YOLO and large IA-YOLO in both pipelines. It reduces RT-DETR-S accuracy in both pipelines.

![Paired changes from BDD pretraining and augmentation](docs/figures/new_results/paired_gains.png)

### Effect of Image Adaptation

Each value compares IA-YOLO against plain YOLO of the same size under the same training condition. Values are percentage-point changes in test mAP50–90.

| Model size | ACDC baseline | ACDC augmented | BDD → ACDC baseline | BDD → ACDC augmented |
| --- | ---: | ---: | ---: | ---: |
| Medium | +2.07 | −0.37 | +0.71 | −1.63 |
| Large | +1.38 | +1.49 | +0.02 | +0.84 |

The learned image adjustments provide gains in some settings, particularly the large model, but the results do not support a general claim that image adaptation always improves detection.

### Weather and Class Accuracy

The held-out test set contains:

| Condition | Images |
| --- | ---: |
| Fog | 100 |
| Night | 106 |
| Rain | 100 |
| Snow | 100 |
| **Total** | **406** |

Weather scores are computed separately for each condition. Overall mAP is computed using all 406 images; it is not a simple average of the four weather scores.

![Test accuracy by weather for all 24 experiments](docs/figures/new_results/weather_accuracy.png)

![Test AP by object class for all 24 experiments](docs/figures/new_results/class_accuracy.png)

Each [archived run](https://huggingface.co/datasets/Novacrantz/Adverse_Weather_Object_Detection/tree/main/runs) stores overall, weather, and class results in `evaluation/average_precision.csv`.

### Training Progress and Early Validation Peaks

The curves below show ACDC validation mAP50–95 and training/validation losses.

![ACDC validation accuracy](docs/figures/new_results/acdc_validation_curves.png)

![ACDC training loss](docs/figures/new_results/acdc_train_loss.png)

![ACDC validation loss](docs/figures/new_results/acdc_val_loss.png)

Both large ACDC-only IA-YOLO models selected their best validation checkpoint at epoch 1. Matching physical batch sizes therefore did not eliminate early validation peaks.

Declining training loss without improving validation accuracy can indicate limited generalization. However, these results alone do not establish overfitting, BatchNorm instability, or the IA module as the cause.

YOLO and RT-DETR use different loss definitions. Their absolute loss values should not be compared directly.

Training-set mAP was disabled for the new runs. BDD-stage epoch logs are available under `bdd100k_pretraining/` in the two-stage runs.

### Latency — Same-GPU Results

Final speed comparisons use the same-GPU measurements in `evaluation/latency_same_gpu/`.

The benchmark follows the existing repository protocol:

| Setting | Value |
| --- | --- |
| Batch size | 1 |
| Precision | FP32 |
| Input size | 1920-pixel long side |
| Warm-up | 10 images |
| Measured images | All 406 held-out test images |
| Confidence threshold | 0.001 |
| Timing start | Decoded RGB image in memory |
| Timing end | Final boxes, labels, and scores on the CPU |
| Reported statistics | Mean, median, and P95 latency |

Timing includes preprocessing, device transfers, model inference, and postprocessing, including YOLO non-maximum suppression.

Timing excludes disk reads, image decoding, camera capture, model loading, and display.

The low confidence threshold supports detection evaluation. These measurements describe the repository’s evaluation pipeline, not an optimized production deployment.

The new measurements are saved separately under:

```text
runs/<experiment>/<timestamp>/evaluation/latency_same_gpu/
```

This preserves the earlier latency files.

![Same-GPU latency comparison](docs/figures/new_results/latency_comparison.png)

![Accuracy versus latency](docs/figures/new_results/accuracy_latency.png)

![Latency distribution curves](docs/figures/new_results/latency_distribution.png)

## Datasets

### BDD100K

BDD100K supplies driving scenes for the optional first training stage.

| Official split | Images | Used in this project |
| --- | ---: | --- |
| Training | 70,000 | 69,863 annotated image records |
| Validation | 10,000 | Yes |
| Test | 20,000 | No |

The training annotation file contains records for 69,863 of the 70,000 training images.

Images are 1280 × 720 pixels. The project maps detection labels to the eight shared classes and excludes categories outside that mapping, including traffic lights and traffic signs.

Weather and time of day are separate attributes. A nighttime image may also be rainy.

The official BDD test annotations are not used. BDD validation selects checkpoints during pretraining.

### ACDC

ACDC supplies adverse-condition scenes for fine-tuning and evaluation. The project uses adverse images from fog, night, rain, and snow. Normal-condition reference images are not used as detector inputs.

| Project split | Source | Images |
| --- | --- | ---: |
| Training | Official training recordings retained for fine-tuning | 1,246 |
| Validation | One recording per condition held out from official training | 354 |
| Held-out test | Entire labeled official validation split | 406 |

Splitting by recording keeps neighboring frames from the same drive together during training and validation.

The 406-image test set includes 106 night images because the entire labeled official validation split is retained. It is not reduced to an artificial 100-per-condition sample.

The project does not use the unlabeled official ACDC test images to calculate detection accuracy.

Crowd/ignore boxes are excluded from YOLO training labels. Held-out crowd annotations are stored separately and passed to the test evaluator.

## Model Architectures

### YOLO12

YOLO12m and YOLO12l predict object boxes and class scores directly. Non-maximum suppression removes overlapping detections.

Initial weights:

```text
pretrained_weights/yolo12m.pt
pretrained_weights/yolo12l.pt
```

### IA-YOLO12

IA-YOLO adds a lightweight convolutional network before the YOLO detector. It predicts image-specific settings for differentiable image adjustments:

- Defogging.
- White balance.
- Gamma.
- Tone.
- Contrast.
- Sharpening.

Detection loss trains both the image-adjustment module and the detector. The current frontend applies learned adjustments without requiring a weather label at inference.

Saved previews and filter settings show how the module changes individual scenes.

### RT-DETRv2

The transformer detectors use:

| Model | Initial checkpoint | Backbone |
| --- | --- | --- |
| RT-DETRv2-S | `PekingU/rtdetr_v2_r18vd` | ResNet-18 |
| RT-DETRv2-M* r34 | `PekingU/rtdetr_v2_r34vd` | ResNet-34 |

The backbone extracts image features. A transformer decoder predicts a set of object boxes and classes, with matching between predictions and labels during training.

The pretrained detection heads are adapted to the eight shared project classes.

## Training Strategies

| Detector | Baseline experiment | Augmented experiment |
| --- | --- | --- |
| YOLO12m | `plain_yolo_baseline` | `plain_yolo_augmented` |
| IA-YOLO12m | `ia_yolo_baseline` | `ia_yolo_augmented` |
| RT-DETRv2-S | `rtdetr_baseline` | `rtdetr_augmented` |
| YOLO12l | `plain_yolo12l_baseline` | `plain_yolo12l_augmented` |
| IA-YOLO12l | `ia_yolo12l_baseline` | `ia_yolo12l_augmented` |
| RT-DETRv2-M* r34 | `rtdetr_large_baseline` | `rtdetr_large_augmented` |

Add `_acdc_only` to skip BDD pretraining.

For example:

```text
ia_yolo_augmented_acdc_only
```

### Baseline

Random training augmentation is disabled. IA-YOLO retains its learned image-adjustment module because it is part of the architecture.

### Augmentation

The shared training recipe uses:

| Transform | Setting |
| --- | ---: |
| HSV hue gain | 0.015 |
| HSV saturation gain | 0.7 |
| HSV value gain | 0.4 |
| Horizontal flip probability | 0.5 |

Validation and test images are not randomly augmented.

### Shared Training Settings

To match the RunPod settings below, set `BDD100K_batch_size` to 16, `ACDC_batch_size` to 4, and `dataloader_workers` to 8 in [configs/experiments.json](configs/experiments.json), including the RT-DETRv2 batch size overrides.

| Setting | BDD100K | ACDC |
| --- | ---: | ---: |
| Input size, long side | 1280 | 1920 |
| Physical batch size | 16 | 4 |
| Nominal effective batch size | 64 | 64 |
| Maximum epochs | 30 | 100 |
| Early-stopping patience | 5 | 10 |
| Initial configured learning rate | 0.0001 | 0.0001 |

Additional settings:

- AdamW optimizer.
- Weight decay: 0.0005.
- Three warm-up epochs.
- Seed: 8.
- Mixed precision during GPU training.
- Validation mAP50–95 for checkpoint selection.
- Training-set mAP disabled.

The best BDD checkpoint initializes ACDC fine-tuning. The best ACDC checkpoint is used for held-out evaluation.

Matching physical and nominal effective batch sizes improves consistency, but does not make the trainers identical. The architectures, losses, and optimizer-update implementations differ.

## Experiment Scripts

Run commands from the repository root using:

```bash
python -m scripts.<script_name>
```

| Script | Purpose |
| --- | --- |
| `scripts/preprocess.py` | Prepare YOLO-format datasets |
| `scripts/probe_memory.py` | Check configured training memory |
| `scripts/run.py` | Train an experiment or resume supported YOLO training |
| `scripts/evaluate.py` | Calculate test accuracy and latency |
| `scripts/compare.py` | Generate comparison tables and figures |

### Saved Outputs

| Output | Location |
| --- | --- |
| ACDC run configuration | `runs/<experiment>/<timestamp>/configuration.json` |
| YOLO checkpoints | `runs/<experiment>/<timestamp>/weights/` |
| RT-DETR best model and processor | `runs/<experiment>/<timestamp>/best_model/` |
| YOLO epoch metrics | `runs/<experiment>/<timestamp>/results.csv` |
| RT-DETR epoch metrics | `runs/<experiment>/<timestamp>/training.csv` |
| BDD training stage | `runs/<experiment>/<timestamp>/bdd100k_pretraining/` |
| Accuracy evaluation | `runs/<experiment>/<timestamp>/evaluation/average_precision.csv` |
| Original latency | `runs/<experiment>/<timestamp>/evaluation/latency.csv` |
| Same-GPU latency rerun | `runs/<experiment>/<timestamp>/evaluation/latency_same_gpu/` |
| IA previews and filter settings | Run-specific `refinements/` folders |
| Comparison outputs | `comparisons/` |

## Environment

The completed RunPod experiments used:

| Package | Version |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| Ultralytics | 8.4.173 |
| Transformers | 5.22.2 |
| TorchMetrics | 1.9.0 |
| pycocotools | 2.0.11 |
| SciPy | 1.18.1 |
| OpenCV | 5.0.0.93 |
| Matplotlib | 3.11.2 |

Training used RTX PRO 6000 Blackwell GPUs across multiple pods. Final latency comparisons use one GPU and environment.

On a RunPod image that already has the correct PyTorch and torchvision builds, preserve those versions when installing the remaining packages:

```bash
printf 'torch==2.8.0+cu128\ntorchvision==0.23.0+cu128\n' > /tmp/acdc-torch-constraints.txt

python -m pip install -c /tmp/acdc-torch-constraints.txt \
  ultralytics==8.4.173 \
  transformers==5.22.2 \
  torchmetrics==1.9.0 \
  pycocotools==2.0.11 \
  scipy==1.18.1 \
  opencv-python==5.0.0.93 \
  matplotlib==3.11.2
```

## Running the Project

### Prepare Datasets Once

Expected source locations:

```text
data/ACDC/rgb_anon/
data/ACDC/gt_detection/
data/BDD100k/images/train/
data/BDD100k/images/val/
data/BDD100k/labels/bdd100k_labels_images_train.json
data/BDD100k/labels/bdd100k_labels_images_val.json
```

For a fresh setup:

```bash
python -m scripts.preprocess --dataset acdc
python -m scripts.preprocess --dataset bdd100k
```

Reuse prepared datasets when available. Do not repeat extraction or conversion before each experiment.

On shared storage, preserve any original image directories referenced by exported symlinks.

### Check Training Memory

```bash
python -m scripts.probe_memory
```

### Train an Experiment

Example:

```bash
python -m scripts.run ia_yolo_augmented_acdc_only
```

Run selected experiments sequentially:

```bash
python -m scripts.run plain_yolo_baseline plain_yolo_augmented
```

Run all configured experiments:

```bash
python -m scripts.run --all
```

These commands start new training runs. Do not rerun them to generate graphs or latency measurements.

BDD pretraining can take hours per experiment. Estimate runtime from actual epoch timings before launching a long queue.

Do not let two pods train or resume the same run folder simultaneously.

### Resume Interrupted YOLO or IA-YOLO Training

```bash
python -m scripts.run "runs/ia_yolo_baseline/<timestamp>/bdd100k_pretraining/weights/last.pt"
```

The checkpoint identifies the experiment and stage. Resuming BDD training continues through ACDC fine-tuning.

Resume requires a checkpoint containing optimizer and epoch state. Finalized checkpoints may have that state removed.

The current RT-DETR trainer does not support interrupted-training resume.

### Evaluate a Completed Run

```bash
python -m scripts.evaluate "runs/plain_yolo_baseline/<timestamp>"
```

Pass the top-level ACDC run folder, including for experiments that used BDD pretraining.

Evaluation saves test scores, latency summaries, per-image timings, and text logs.

Run the benchmark with no competing GPU workloads.

### Generate Comparison Figures

Update the run paths in [configs/comparisons.json](configs/comparisons.json) to point to the experiments you want to compare.

```bash
python -m scripts.compare --config configs/comparisons.json
```

The standard comparison script reads the original `evaluation/latency.csv` files. Final same-GPU latency figures require using the new `latency_same_gpu/` outputs; do not label the original mixed-pod timings as the final benchmark.

## Reading the Metrics

- **IoU:** overlap between a predicted box and its labeled box.
- **AP:** precision-recall performance for one class.
- **mAP:** AP averaged across classes.
- **Validation mAP50–95:** IoU thresholds 0.50 through 0.95.
- **Test mAP50–90:** IoU thresholds 0.50 through 0.90.
- **Mean latency:** average processing time per image.
- **Median latency:** middle processing time.
- **P95 latency:** 95% of measured images finish within this time.

Accuracy comparisons require the same split and metric. Speed comparisons require consistent hardware, precision, input size, timing boundaries, and postprocessing settings.

## Limitations and Next Steps

- Repeat training with additional seeds to assess variability.
- Investigate early validation peaks in the large ACDC-only IA models.
- Consider resolution–latency and accuracy–latency curves using saved checkpoints.
- Evaluate optimized deployment settings separately from the current low-threshold FP32 benchmark.

## Contributions

**Brian Panek** - Helped guide and develop the initial research question by conducting research on relevant published object detection experiments. Helped build the code to create the IA-YOLO filters in PyTorch and integrate them into a YOLOv12 backbone. Ran experiments under different conditions and model configurations on RunPod. Expanded latency and testing scripts for use in the RunPod environment. Built tables, charts, and graphs to display the final results and contributed to proofreading and editing the final report.

**Ruben Philips** - Developed the experimental design and implemented the source code for dataset preprocessing,
model training, evaluation, logging, and comparison of experimental results. Streamlined the experimental workflow
into reusable Python scripts and JSON configuration files, making it easy to organize, configure, and execute all
experiments. Conducted preliminary tests and experiments on a local GPU to verify the functionality, reliability, and
portability of the scripts across computing environments. Maintained the source code and documentation on GitHub.
Organized datasets, trained models, logs, and evaluation results on Hugging Face. Contributed to revising sections
throughout the final paper, ensuring that the documented methods and results accurately reflected implementations
and experimental findings

**Ziyu (Yvonne) Lin** - Helped develop and implement experiments for dataset preprocessing, model training, and performance evaluation, as well as analyze and compare some experimental results. Created the presentation slides and contributed to the writing, organization, and refinement of the final research report.
