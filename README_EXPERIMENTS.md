# RT-DETR experiments: mixed training and BDD-to-ACDC transfer

Snapshot: **28 November 2026**. Results below come from saved run configurations,
epoch CSVs, and evaluation reports. Experiment 1 has recorded training results.
Experiment 2 started locally on 28 November 2026. Its BDD stage is running;
no completed-epoch results are available for that stage at this snapshot.

The tables below record those runs, including the 640 and 960 trainings, the
image-adaptive RT-DETR variant, and the 20-epoch BDD plus 15-epoch ACDC plan.
Those held-out scores used IoU 0.50 to 0.95. New runs use a different method:
the official BDD100K split (about 69,863 labeled training images and 10,000
validation images) at image size 1280 for 30 epochs, patience 5, then the ACDC
recording split (1,246 train / 354 validation / 406 test) at image size 1920 for
100 epochs, patience 10. Augmented runs keep HSV gains 0.015 / 0.7 / 0.4 and a
50% horizontal flip. Baseline runs leave augmentation off. RT-DETR stays
`PekingU/rtdetr_v2_r18vd` with no image-adaptive front end. Checkpoints are
chosen on the official BDD validation set and the 354-image ACDC recording
validation set. Held-out scoring on the 406 test images uses IoU 0.50 to 0.90.
`--acdc-only` skips the BDD stage.

Recorded results include the [completed full local runs](#completed-full-local-training-at-640),
the [Azure 1280 training run](#azure-training-at-1280), and the
[latest local 960 run](#latest-executed-run-plain-detector-at-960).

| | Experiment 1: single-stage | Experiment 2: two-stage |
|---|---|---|
| Objective | Learn ACDC and BDD jointly | Learn general driving features on BDD, then adapt to ACDC |
| Initialization | COCO-pretrained RT-DETRv2-R18 | COCO -> BDD's best checkpoint -> ACDC |
| Training data | ACDC + adverse-condition/night BDD images together | 40,000 selected official BDD training images, followed by ACDC-only training |
| Checkpoint selection | Latest run: ACDC validation; older runs: pooled validation | Stage 1: BDD validation; stage 2: ACDC validation |
| Evidence | Training CSVs and three held-out local evaluations | Dataset exports, saved pipeline state, and active BDD training; results pending |

Both approaches use **RT-DETRv2 with a ResNet-18-vd backbone**. BDD is a dataset,
not a backbone architecture. Training on BDD changes the learned weights.

## Shared task and evaluation

The eight classes, in order, are `person`, `rider`, `car`, `truck`, `bus`, `train`,
`motorcycle`, and `bicycle`. BDD traffic lights and signs are outside this task.
The same class IDs are used across datasets and training stages.

- **mAP50-95** averages detection AP across IoU thresholds 0.50 to 0.95 and is the
  main checkpoint-selection metric. It is not classification accuracy.
- **mAP50** is AP at IoU 0.50. CSV values are fractions; this README shows percentages.
- The project's **406-image held-out evaluation set is the official labeled ACDC
  validation split**, not the official ACDC test split. It contains 100 fog, 106
  night, 100 rain, and 100 snow images. Use it for final evaluation rather than
  checkpoint selection.
- ACDC's official 1,600 training images are split 80/20 with seed 8, separately by
  weather: **1,280 train / 320 internal validation**. This is an image-level,
  weather-stratified split; the splitter does not enforce sequence separation.

## Experiment 1: single-stage ACDC + BDD training

### Data and method

The mixed export is [data/ACDC_BDD_FULL_YOLO/ACDC.yaml](data/ACDC_BDD_FULL_YOLO/ACDC.yaml).
It pools ACDC's official training images with BDD fog, night, rain, and snow images,
then splits 80/20 by source and weather using seed 8. This historical export pools
images from BDD's official train and validation sets before making its own split.

| Export split | ACDC | BDD | Total |
|---|---:|---:|---:|
| Training | 1,280 | 31,325 | 32,605 |
| Validation | 320 | 7,835 | 8,155 |
| Held-out evaluation | 406 | 0 | 406 |

Training keeps both sources. Fog images have sampler weight 10 versus 1 for other
images, with replacement. Thus the table gives unique exported images, not the
source proportions actually drawn in an epoch.

### Latest executed run: plain detector at 960

Run: [2026-11-25_23-47-01_245156](runs/rtdetr/2026-11-25_23-47-01_245156/).
Its [saved configuration](runs/rtdetr/2026-11-25_23-47-01_245156/configuration.json)
is authoritative for the settings used to produce these results.

| Setting | Executed value |
|---|---|
| Initial checkpoint | `PekingU/rtdetr_v2_r18vd` (COCO pretrained) |
| Hardware | Local Quadro P4000, 8 GB |
| Long-side resolution | 960, aspect ratio preserved |
| Physical / effective batch | 4 / 16, using gradient accumulation |
| Training budget / patience | Up to 100 epochs / 20 unimproved epochs |
| Optimizer | AdamW, learning rate `1e-4` for the whole detector, weight decay `5e-4` |
| LR schedule | 270 optimizer updates of linear warmup, then linear decay |
| EMA / adaptive front end | Both disabled in this saved run |
| Augmentation | Horizontal flip probability 0.5; no scale jitter; mild color jitter with probability 0.5 on night/rain |
| Checkpoint selection | 320 ACDC validation images every epoch |
| Additional validation | Full 7,835-image BDD validation subset every five epochs |

Recorded results as of this snapshot:

| Measurement | Value |
|---|---:|
| Completed epochs in CSV | 20 |
| Best ACDC validation mAP50-95 | **31.14% at epoch 6** |
| ACDC validation mAP50 at that epoch | **51.45%** |
| Last completed epoch's mAP50-95 | 27.75% at epoch 20 |
| Sum of recorded epoch durations | Approximately 26.24 hours |
| Held-out evaluation for this run | **27.82% mAP50-95 / 43.18% mAP50**, best epoch-6 checkpoint |

Sources: [training.csv](runs/rtdetr/2026-11-25_23-47-01_245156/training.csv),
[BDD validation CSV](runs/rtdetr/2026-11-25_23-47-01_245156/bdd_validation.csv),
and [last completed checkpoint metadata](runs/rtdetr/2026-11-25_23-47-01_245156/last_checkpoint.json).
The run was interrupted during epoch 15 and resumed from completed epoch 14.
On 28 November it was stopped during epoch 21 at the user's request to switch to
the BDD-to-ACDC pipeline. Its epoch-20 resume checkpoint and best epoch-6 model
are retained. An incomplete epoch is repeated on resume; the 100-epoch budget was
not completed.

### Completed full local training at 640

These full local runs used the Quadro P4000 and the mixed export above. Both
allowed 150 epochs, with patience 20, and selected checkpoints on the
**8,155-image pooled validation set**. They used physical batch 4, effective batch
16, AdamW at `1e-4`, weight decay `5e-4`, AMP, and 270 warmup optimizer updates
followed by linear decay. EMA was not enabled. Augmentation included horizontal
flips, scale jitter `0.5`, and mild night/rain color jitter.

| Measurement | Plain RT-DETR, 640 | Image-adaptive RT-DETR, 640 |
|---|---:|---:|
| Completed epochs | 74 | 56 |
| End condition | Early stopping: 20 epochs after best | 20 epochs after best, consistent with configured early stopping |
| Best pooled validation mAP50-95 | **27.34%**, epoch 54 | **27.45%**, epoch 36 |
| Validation mAP50 at the selected epoch | 47.91% | 48.52% |
| Last completed epoch's mAP50-95 | 25.80% | 26.84% |
| Training loss at selected epoch | 7.3151 | 7.4601 |
| Last completed epoch's training loss | 7.1621 | 7.2885 |
| Sum of logged epoch durations | **90.27 hours** | **77.39 hours** |
| Mean logged epoch duration | 73.19 minutes | 82.92 minutes |
| Held-out ACDC evaluation | Recorded below | Recorded below |

Artifacts:

- Plain run `2026-11-16_21-05-28_078901`:
  [configuration](runs/rtdetr/2026-11-16_21-05-28_078901/configuration.json),
  [training CSV](runs/rtdetr/2026-11-16_21-05-28_078901/training.csv), and
  [full PDF report](runs/rtdetr/2026-11-16_21-05-28_078901/run_report.pdf).
- Adaptive run `2026-11-20_22-09-38_403166`:
  [configuration](runs/rtdetr/2026-11-20_22-09-38_403166/configuration.json),
  [training CSV](runs/rtdetr/2026-11-20_22-09-38_403166/training.csv), and
  [checkpoint metadata](runs/rtdetr/2026-11-20_22-09-38_403166/last_checkpoint.json).

Epoch-duration sums exclude idle gaps and unlogged portions of interrupted epochs.
The plain run's PDF records an interruption during epoch 35 and a resume from epoch 34.
The [22 November comparison report](runs/rtdetr/three_experiment_report.pdf) predates
the adaptive run's final recorded results; its earlier 27.37% score is superseded
by the CSV's 27.45% at epoch 36.

#### Held-out ACDC results: saved local best checkpoints

The adaptive 640 and plain 960 checkpoints were evaluated on **27 November 2026**
to fill the previously unmeasured held-out results. All three models use the same
406 ACDC images and eight classes, evaluated at their respective training resolutions.
The selected checkpoints are epoch 54 (plain 640), epoch 36 (adaptive 640), and
epoch 6 (plain 960). The 960 run is still a partial training run; its score here
belongs to its saved best checkpoint at the time of evaluation.

These scores are held-out evaluation results, separate from the validation scores
used to select checkpoints. Settings differ across runs, so this is not a controlled
comparison isolating one architectural change.

| Metric | Plain 640 | Adaptive 640 | Plain 960 |
|---|---:|---:|---:|
| mAP50-95 | 24.00% | 25.27% | 27.82% |
| mAP50 | 39.79% | 41.50% | 43.18% |
| mAP75 | 23.35% | 25.10% | 27.56% |
| Average recall, maximum 100 detections | 43.21% | 44.35% | 50.40% |

| Class | Plain 640 mAP50-95 | Adaptive 640 mAP50-95 | Plain 960 mAP50-95 |
|---|---:|---:|---:|
| Person | 24.49% | 25.21% | 29.97% |
| Rider | 9.32% | 9.24% | 15.00% |
| Car | 54.44% | 54.22% | 58.58% |
| Truck | 28.95% | 29.36% | 35.52% |
| Bus | 17.64% | 20.65% | 18.85% |
| Train | 31.95% | 36.44% | 36.57% |
| Motorcycle | 15.96% | 17.86% | 19.20% |
| Bicycle | 9.27% | 9.16% | 8.85% |

| Weather | Images | Plain 640 mAP50-95 | Adaptive 640 mAP50-95 | Plain 960 mAP50-95 |
|---|---:|---:|---:|---:|
| Fog | 100 | 40.35% | 41.20% | 43.94% |
| Night | 106 | 19.11% | 20.66% | 20.24% |
| Rain | 100 | 18.21% | 20.25% | 21.97% |
| Snow | 100 | 27.01% | 27.83% | 32.78% |

Full metrics and reports:

- Plain 640: [metric CSV](runs/rtdetr/2026-11-16_21-05-28_078901/evaluation/average_precision.csv), [evaluation report](runs/rtdetr/2026-11-16_21-05-28_078901/evaluation/report.md).
- Adaptive 640: [metric CSV](runs/rtdetr/2026-11-20_22-09-38_403166/evaluation/average_precision.csv), [evaluation report](runs/rtdetr/2026-11-20_22-09-38_403166/evaluation/report.md).
- Plain 960: [metric CSV](runs/rtdetr/2026-11-25_23-47-01_245156/evaluation/average_precision.csv), [evaluation report](runs/rtdetr/2026-11-25_23-47-01_245156/evaluation/report.md).

### Azure training at 1280

Local copy of Azure output: `runs/rtdetr/2026-11-21_04-37-34_654276/`.
The [Azure Studio run link supplied for this training](https://ml.azure.com/experiments/id/899ded51-de6b-4ad5-b1ce-96e343fb01b4/runs/cyan_grass_pwpyyyk88j?wsid=/subscriptions/5ea85d4b-b53a-4a04-acf3-4cd1c9415034/resourcegroups/my-ml-project/providers/Microsoft.MachineLearningServices/workspaces/my-ml-workspace&tid=9fa4f438-b1e6-473b-803f-86f8aedf0dec)
requires workspace access. The numbers here come from the copied files and saved
report, not a live Azure query.

| Setting or result | Recorded value |
|---|---|
| Model / initialization | Image-adaptive RT-DETRv2-R18 / `PekingU/rtdetr_v2_r18vd` |
| Hardware | Azure T4, according to the saved comparison report |
| Long-side resolution | 1280 |
| Physical / effective batch | 2 / 16 |
| Training / pooled validation / evaluation images | 32,605 / 8,155 / 406 |
| Maximum epochs / patience | 100 / 20 |
| Optimizer / initial LR / weight decay | AdamW / `1e-4` / `5e-4` |
| Augmentation | Flip 0.5, scale jitter 0.5, mild color jitter on night/rain |
| Fog sampler weight | 10 |
| Completed epochs | **31**; log starts epoch 32, report records cancellation during that epoch |
| Best pooled validation mAP50-95 | **31.47% at epoch 20** |
| Last completed epoch's validation mAP50-95 | **31.25% at epoch 31** |
| Training loss at selected epoch | 7.2078 |
| Last completed epoch's training loss | 7.0519 |
| Reported elapsed training time | Approximately **44 hours**, from the comparison report |
| Reported time per epoch | Approximately **85 minutes**, from the comparison report |
| Reported time to reach 30% validation mAP50-95 | Approximately **8.5 hours** |
| Validation mAP50 | Not recorded in the copied CSV |
| Held-out ACDC evaluation | **Unavailable: checkpoint weights are absent from the copied Azure artifacts** |
| Saved weights | Comparison report states the node-local checkpoints were lost when the node was removed |

Sources: [copied epoch CSV](runs/rtdetr/2026-11-21_04-37-34_654276/training.csv),
[Azure console log](runs/rtdetr/2026-11-21_04-37-34_654276/std_log.txt), and
[comparison report](runs/rtdetr/three_experiment_report.pdf).
The copied Azure CSV contains rounded scores and no per-epoch timing or mAP50;
its timing figures above are report estimates, not CSV measurements.
The Azure validation result of 31.47% is recorded above. A separate held-out score
cannot be reconstructed from epoch losses or validation summaries. To measure it,
recover the Azure best-checkpoint folder, including detector weights, model/processor
configuration, and the trained `ia_frontend.pt` weights. Neither the
current Azure job YAML nor today's training config is a snapshot of this historical job.

The Azure result is higher than the pooled-validation 640 results, but resolution,
hardware, batch size, and historical implementation details differ. It does not
establish a controlled accuracy or training-speed improvement. Its 31.47% pooled
score also cannot be compared directly with the latest 960 run's 31.14% ACDC-only score.

### Additional local 960 comparison

Run [2026-11-15_22-53-02_372671](runs/rtdetr/2026-11-15_22-53-02_372671/configuration.json)
used the plain detector at 960, batch 4/effective 16, scale jitter 0.5, and pooled
validation. Its [CSV](runs/rtdetr/2026-11-15_22-53-02_372671/training.csv) records
10 completed epochs, a best mAP50-95 of **29.54%** and mAP50 of **51.03%** at epoch 10,
with **20.50 hours** of logged epoch time (123.01 minutes per epoch on average).
This is a partial comparison run, not a completed 150-epoch experiment.

### Current single-stage configuration versus historical settings

[configs/vit_baseline.yaml](configs/vit_baseline.yaml) now enables separate
backbone/detector learning rates, cosine decay, and EMA for **new** single-stage
runs. Those settings were added after the executed runs above. They must not be
attributed to the historical results. Resuming an existing run uses its saved settings.

To resume the recorded 960 run, when it is not already running:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --resume runs/rtdetr/2026-11-25_23-47-01_245156
```

## Experiment 2: BDD pretraining -> ACDC-only fine-tuning

Status: **BDD stage started locally on 28 November 2026; results pending**.
The table below records that run: 960 pixels, 20 BDD epochs, and 15 ACDC epochs.
The config file now uses BDD image size 1280 for 30 epochs (patience 5) and ACDC
image size 1920 for 100 epochs (patience 10).
Runner: [src/two_stage.py](src/two_stage.py).

The initial 70,000-image trial (30 BDD / 20 ACDC epochs) was stopped during its
first BDD epoch at the user's request to reduce the dataset. Its
[saved settings](runs/bdd_pretrain/2026-11-28_00-21-50_238727/configuration.json) and
[log](logs/bdd_to_acdc_20261128_002149/stdout.log) are retained; no epoch checkpoint
was completed. The replacement uses the 40,000-image plan below.

Current console output: [training log](logs/bdd40k_to_acdc_20261128_004507/stdout.log) and
[error/diagnostic log](logs/bdd40k_to_acdc_20261128_004507/stderr.log).
Active [local pipeline](runs/bdd_to_acdc/20261128_004508_458491/pipeline.json) and
[BDD configuration](runs/bdd_pretrain/2026-11-28_00-45-10_014160/configuration.json).
[Launch record](logs/bdd40k_to_acdc_20261128_004507/launch.json) and
[portable pipeline state](outputs/bdd40k_to_acdc_20261128_004507/pipeline.json) identify
the current process, local runs, and persistent output folder.
ACDC fine-tuning will start automatically after BDD training finishes or early-stops.

| Setting | Stage 1: BDD | Stage 2: ACDC |
|---|---|---|
| Training images | 40,000 selected from the official 70,000 BDD train images | 1,280 ACDC images only |
| Validation images | All 10,000 official BDD validation images | 320 internal ACDC validation images |
| Initialization | COCO-pretrained RT-DETRv2-R18 | Best stage-1 EMA checkpoint |
| Maximum epochs / patience | 20 / 8 | 15 / 5 |
| Peak detector / backbone LR | `1e-4` / `1e-5` | `1e-5` / `1e-6` |
| Linear warmup | 2,000 optimizer updates | 80 optimizer updates |
| After warmup | Cosine decay to 10% of each peak rate | Same |
| Optimizer | New AdamW | Fresh AdamW; BDD optimizer/scheduler state is not carried over |

Both stages use 960 resolution, physical batch 4, effective batch 16, weight decay
`5e-4`, AMP on CUDA, and gradient clipping at 0.1. All detector parameters are
fine-tuned; the backbone is not frozen. The eight class heads are transferred
along with the BDD-trained backbone.

EMA is enabled with decay `0.9999` and a 2,000-update ramp. It updates after
successful optimizer steps, accounting for accumulation and skipped AMP updates.
Validation and `best_model` use EMA weights. `last_model` stores raw training
weights, and `training_state.pt` saves optimizer, scheduler, scaler, and EMA state.
Stage 2 starts a fresh EMA history from the transferred BDD weights.

Horizontal flips and mild night/rain color jitter are retained. Scale jitter,
the adaptive front end, and fog oversampling are disabled in both stages.

The BDD official train/validation assignments stay separate. Unlike experiment 1,
this export does not mix BDD validation images into training. The 20,000 BDD test
images are not used. ACDC's 406-image evaluation set remains separate from both stages.

Dataset manifests: [BDD export](data/RTDETR_TWO_STAGE_40K/BDD/export_info.json),
[exact BDD selection](data/RTDETR_TWO_STAGE_40K/BDD/selection.json), and
[ACDC export](data/RTDETR_TWO_STAGE_40K/ACDC/export_info.json).
The deterministic seed-8 selection contains 14,000 night, 5,000 rain, 5,000 snow,
130 fog, and 15,870 other-condition images. Weather takes precedence over night
when assigning each image to one group. Within groups, weighted sampling favors
images containing train, rider, motorcycle, bicycle, and bus; these weights are a
sampling heuristic, not a measured improvement. Selection IDs and their SHA-256
are saved for reuse and restore checks. The official 10,000-image BDD validation
set is unchanged. Original daytime/clear and negative images are eligible.
Images keep their original
encoding and are hard-linked where possible. Treat exported image bytes as read-only,
because hard links share contents with the original files.

### Prepare, train, and resume

Run from the repository root. Prepare exports if needed:

```powershell
.\.venv\Scripts\python.exe -u -m src.prepare_two_stage
.\.venv\Scripts\python.exe -m src.two_stage --validate-only
```

To start a separate new pipeline when the GPU is available (do not duplicate the active run):

```powershell
.\.venv\Scripts\python.exe -u -m src.two_stage --output-dir outputs/my_bdd40k_run
```

Stage 2 starts automatically after stage 1 finishes or early-stops. Its weights
come from the best BDD validation checkpoint, not necessarily the last epoch.
The runner prints a pipeline-state path. Resume an interrupted pipeline with:

```powershell
.\.venv\Scripts\python.exe -u -m src.two_stage --resume runs/bdd_to_acdc/<timestamp>/pipeline.json --output-dir outputs/my_bdd40k_run
```

To fine-tune an already completed BDD stage separately:

```powershell
.\.venv\Scripts\python.exe -u -m src.two_stage --bdd-run runs/bdd_pretrain/<timestamp>
```

Results will appear under `runs/bdd_pretrain/<timestamp>/` and
`runs/acdc_finetune/<timestamp>/`, linked by `runs/bdd_to_acdc/<timestamp>/pipeline.json`.
After selecting the ACDC checkpoint, evaluate it on the held-out set:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate runs/acdc_finetune/<timestamp>
```

Record stage-1 BDD metrics separately from stage-2 ACDC metrics. Compare the final
model with experiment 1 on the same 406 images, class order, and evaluation procedure.
Different validation datasets cannot establish that one experiment is better.
Runtime estimates are not measured results for experiment 2.

### Azure submission and portable checkpoints

[azure/two_stage_40k.yml](azure/two_stage_40k.yml) prepares the same 20+15-epoch
workflow with a downloaded dataset input and mounted output. It uses physical
batch 4 and effective batch 16, without the older mixed-data batch benchmark.
Azure has a **48-hour job timeout**; this is a cancellation limit, not a promise
that all epochs finish. The local job has the epoch limits above and no wall-clock
timeout. Measure the first complete epoch before estimating its total duration.

With `--output-dir`, each completed epoch publishes an immutable snapshot of
`best_model`, `last_model`, optimizer/scheduler/scaler/EMA state, configuration,
and training CSV. A completion marker is written after the copy finishes.
Restore skips incomplete copies and uses the latest valid completed epoch;
partial-epoch progress is repeated. No resumable epoch exists before the first
training-and-validation epoch and snapshot copy finish. Keeping all snapshots
uses several GB of storage over the run.

To restore downloaded Azure output, or move the local trial to another machine:

```powershell
.\.venv\Scripts\python.exe -u -m src.two_stage --restore-from outputs/my_bdd40k_run --data-dir data/RTDETR_TWO_STAGE_40K --output-dir outputs/restored_bdd40k_run
```

Use a different output folder for the restored job. The dataset selection must
match the original. Local absolute paths are rewritten for the current machine;
the completed BDD stage is preserved when resuming ACDC. See
[Azure instructions](azure/README.md#40000-image-bdd-to-acdc-job) for fresh and
resume submission commands. The job files have been prepared locally; no Azure
job has been submitted for this experiment.

## Artifact availability

`runs/` and generated datasets are ignored by Git. Their relative links work in
this local workspace; a cloned repository will need those artifacts separately.
For implementation details, see [the RT-DETR README](src/models/README_RTDETR.md).
