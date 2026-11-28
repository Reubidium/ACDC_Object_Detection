# RT-DETRv2 (ViT baseline)

The transformer detector for the ACDC adverse-weather detection project.
The current workflow trains on 40,000 selected BDD images, then fine-tunes on ACDC
at 960 pixels, without the adaptive front end or scale enlargement. Stage 1 selects
checkpoints on BDD validation; stage 2 selects them on ACDC validation.
Historical pooled validation results are not directly comparable with these ACDC-only scores.

## Current faster training setup

### BDD pretraining followed by ACDC-only fine-tuning

The separate `configs/rtdetr_two_stage.yaml` workflow trains the full RT-DETRv2-R18
detector on BDD, then transfers every learned weight (including the ResNet backbone
and the eight class heads) into an ACDC-only run. BDD is training data, not an
architecture. Both stages fine-tune all model parameters.

Prepare the stage datasets once:

```text
python -u -m src.prepare_two_stage
```

This creates `data/RTDETR_TWO_STAGE_40K/BDD/ACDC.yaml` with 40,000 selected official BDD train
and all 10,000 official validation images. The seed-8 selection contains 14,000
night, 5,000 rain, 5,000 snow, 130 fog, and 15,870 other-condition images. Within
groups, weighted sampling favors images with less common classes. Clear/daytime
and negative images remain eligible. IDs and a hash are saved in `BDD/selection.json`. BDD test
images are not used. Existing label discovery chooses the available detection labels.
Only the eight classes shared with ACDC are exported, with the same class IDs.
Original JPEGs are hard-linked where possible, otherwise copied without re-encoding.
Do not edit exported image bytes: hard links share their contents with the originals.
The ACDC export contains 1,280 training, 320 validation, and 406 held-out evaluation
images, preserving this project's seed-8 weather-stratified 80/20 split. It contains
no BDD images. No existing dataset or historical run is overwritten.

Start both stages in sequence:

```text
python -u -m src.two_stage --output-dir outputs/my_bdd40k_run
```

Stage 1 starts from COCO-pretrained `PekingU/rtdetr_v2_r18vd`, with up to 20 epochs,
patience 8, detector/backbone learning rates `1e-4`/`1e-5`, and 2,000 warmup updates.
Its full official BDD validation split selects the best checkpoint each epoch.
Stage 2 automatically loads that best checkpoint, creates a fresh optimizer and
schedule, and trains only on ACDC for up to 15 epochs (patience 5), with rates
`1e-5`/`1e-6` and 80 warmup updates. ACDC validation selects its best model.
Both stages use 960 pixels, batch 4 (effective 16), cosine decay to 10% of peak,
horizontal flips and mild night/rain color jitter; scale jitter and adaptive filters
are off. Stage 2 is a new fine-tuning run, not a resume of BDD's optimizer state.

EMA is enabled in both stage configs and in the single-stage RT-DETR experiment:
`use_ema: true`, `ema_decay: 0.9999`, `ema_warmup_updates: 2000`.
Its decay ramps up over successful optimizer updates. It updates once per optimizer
step, after accumulation, and skips AMP-overflow updates. Validation, patience, and
`best_model` use the averaged detector. `last_model` retains the raw training weights;
`last_model/training_state.pt` additionally saves EMA weights, update count, decay,
and warmup so both models resume together. Thus stage 2 initializes from stage 1's
best EMA detector, then starts a fresh EMA history. Averaging adds an extra model
copy in memory and a small amount of computation per optimizer step.
The Azure batch benchmark includes EMA's memory and update cost.
Older saved configurations without `use_ema` continue without EMA. An EMA-enabled
resume requires its EMA state; it does not silently start a new average mid-run.

The runner prints `runs/bdd_to_acdc/<timestamp>/pipeline.json`. This records the
stage run paths and snapshots their settings. Resume an interrupted pipeline with:

```text
python -u -m src.two_stage --resume runs/bdd_to_acdc/<timestamp>/pipeline.json --output-dir outputs/my_bdd40k_run
```

You can also adapt a completed `bdd_pretrain` run separately:

```text
python -u -m src.two_stage --bdd-run runs/bdd_pretrain/<timestamp>
```

These commands start GPU training. Dataset preparation alone does not launch it.
Use `python -m src.two_stage --validate-only` to check file counts without training.

The two-stage output contains a pipeline manifest and completed epoch snapshots
with markers written after copying. Restore ignores partial snapshots and rewrites
dataset/checkpoint paths for the new machine:

```text
python -u -m src.two_stage --restore-from outputs/my_bdd40k_run --data-dir data/RTDETR_TWO_STAGE_40K --output-dir outputs/restored_bdd40k_run
```

Restores repeat any unfinished epoch, preserving optimizer, scheduler, scaler and
EMA state from the latest valid epoch. A first complete epoch is required for a
resumable checkpoint. Use different source/destination output folders. The
Azure job templates `azure/two_stage_40k.yml` and `azure/two_stage_40k_resume.yml`
use mounted snapshots and a 48-hour cancellation limit. This limit does not
guarantee the entire pipeline finishes within 48 hours. Local training has no
wall-clock timeout.

`configs/vit_baseline.yaml` overrides the shared defaults with `image_size: 960`,
`batch_size: 4`, `image_adaptive: false`, `validation_source: acdc`,
`bdd_validation_every: 5`, and augmentation `scale: 0.0`.
The effective batch remains 16. Training keeps all exported ACDC and BDD images;
the train/validation/test assignments are unchanged. Existing fog oversampling stays enabled.

New runs use linear warmup for 2,000 optimizer updates followed by cosine decay.
The detector peak learning rate is `1e-4`; the backbone peak is `1e-5`.
Both groups share one multiplier, decaying to 10% of their peaks (`1e-5` and `1e-6`).
The scheduler advances after successful optimizer updates, including gradient accumulation,
and its state is saved in `training_state.pt`. `training.csv` records detector and backbone
learning rates at the start of each epoch. Existing saved runs without the new optimizer
settings retain their single learning rate, original warmup, and linear decay when resumed.
Cosine warmup must be shorter than the total run; for tiny datasets or short smoke tests,
lower `warmup_steps` in a separate config. These single-stage settings are separate
from the BDD/ACDC pipeline configuration described above.

ACDC validation runs every epoch and controls `best_model`, patience, `training.csv`,
and the validation curve. BDD validation runs every fifth epoch and writes
`bdd_validation.csv`; it never changes checkpoint selection. Exported names containing
`_bdd_` identify BDD images. Older saved runs without `validation_source` still resume
with pooled validation.

On the Azure GPU, benchmark physical batches 4 and 8 and then train:

```text
python -u -m src.benchmark_rtdetr --config configs/vit_baseline.yaml --dataset-yaml data/ACDC_BDD_FULL_YOLO/ACDC.yaml --output-dir outputs --epochs 100 --train
```

Each candidate uses a fresh process and real training images at the configured resolution,
with forward/backward passes, AMP, gradient clipping, AdamW, and effective batch 16.
Two optimizer updates warm up the model; eight more measure throughput. Benchmark
weights are discarded. The fastest successful candidate is passed to a fresh training run.
The output directory contains `batch_benchmark.json` and separate candidate logs.
An out-of-memory failure is isolated; if neither candidate succeeds, training does not start.
A short benchmark is an estimate, not a guarantee that every crowded training batch fits.
Omit `--train` to benchmark only. `azure/job.yml` runs this workflow automatically.

The following reference tables describe the original baseline and checkpoint architecture;
use the merged run `configuration.json` for the actual settings of a particular run.

| | |
|---|---|
| Model | RT-DETRv2, ResNet-18-vd backbone (the smallest variant) |
| Checkpoint | [`PekingU/rtdetr_v2_r18vd`](https://huggingface.co/PekingU/rtdetr_v2_r18vd) (COCO, 80 classes) |
| Library | Hugging Face `transformers` 5.22.2, `RTDetrV2ForObjectDetection` |
| Parameters | about 20 million |
| Code | `src/models/rtdetr.py` (model), `train_rtdetr` in `src/train.py` (training), `RTDetrDataset` in `src/data.py` (data), `eval_loop` in `src/metrics.py` (validation AP), `predict_rtdetr` in `src/evaluate.py` (test) |
| Config | `configs/vit_baseline.yaml`, experiment `rtdetr` |

## Run it

```text
python -m src.data --bdd100k --output-dir data/ACDC_BDD_YOLO        # ACDC + BDD100K adverse pool (optional)
python -m src.train --config configs/vit_baseline.yaml rtdetr                       # ACDC only (data/ACDC_YOLO)
python -m src.train --config configs/vit_baseline.yaml rtdetr --dataset-yaml data/ACDC_BDD_YOLO/ACDC.yaml --image-size 960
python -m src.train --config configs/vit_baseline.yaml rtdetr --epochs 3 --image-size 960   # short test run
python -m src.evaluate runs/rtdetr/<timestamp>                                      # test scores and report
```

The first run downloads the checkpoint (about 80 MB) from the Hugging Face Hub. `scipy` is required (the Hungarian
matcher in the loss) and is pinned in `requirements.txt`.

## Experiment settings (`configs/vit_baseline.yaml`)

The `shared` block must equal the one in `configs/primary.yaml`; `tests/test_parameters.py` checks this, so the
baseline sees the same split and training budget as the YOLO experiments.

| Setting | Value | Meaning |
|---|---|---|
| `checkpoint` | `PekingU/rtdetr_v2_r18vd` | Pretrained weights to fine-tune. Any RT-DETRv2 checkpoint works, for example `PekingU/rtdetr_v2_r50vd`. |
| `seed` | 8 | Split seed and training seed. |
| `train_split` | 0.8 | 80% train / 20% val of the pooled images. The test set is the official ACDC val split (406 images). |
| `image_size` | 1920 | Long side in pixels; the aspect ratio is kept. **Use 960 or less on the Quadro P4000.** |
| `batch_size` | 1 | Images per step. |
| `effective_batch_size` | 16 | Gradient accumulation: an optimizer step every `16 / batch_size` batches. |
| `epochs` | 100 | Maximum epochs. |
| `patience` | 20 | Stop after this many epochs without a better validation mAP50-95. |
| `optimizer` | AdamW | The only optimizer the RT-DETR trainer supports. |
| `learning_rate` | 0.0001 | One rate for the whole model, including the backbone. |
| `weight_decay` | 0.0005 | AdamW weight decay. |
| `warmup_steps` | 270 | Optimizer steps of linear learning-rate warmup, then linear decay to 0 at the last epoch. |
| `max_grad_norm` | 0.1 | Gradient clipping. |
| `augmentation` | true (under `rtdetr`) | Flip, scale jitter, and mild color jitter on night/rain. Validation stays unaugmented. |
| `fog_oversample` | 10 | Train sampler weight for fog images (others stay 1). Raises fog’s share of each epoch. |
| `amp` | true | Mixed precision (float16) on CUDA with a gradient scaler. |
| `cache` | `false` | Do not keep decoded images in RAM. Use `ram` only for small exports (ACDC alone or the capped BDD100K pool); the full export has too many images. |
| `dataloader_workers` | 4 | Only used when `cache` is off. |
| `deterministic` | false | Overrides the shared `true`: the transformers training ops are not all deterministic. |
| `device` | `auto` | CUDA when available, otherwise CPU. MPS is not used for RT-DETR. |

`warmup_steps: 270` was chosen for 90 optimizer steps per epoch (1,440 images / 16) over 3 epochs. With 1,280 ACDC
training images (80 steps per epoch) or the pooled set (about 250 steps per epoch) it is still a sensible short
warmup, but change it if you want warmup to span a fixed number of epochs.

## Model configuration

These values come from the pretrained checkpoint's configuration and are not set in the YAML.

| Part | Value |
|---|---|
| Backbone | ResNet-18-vd (`rt_detr_resnet`), stage depths [2, 2, 2, 2], channels [64, 128, 256, 512] |
| Feature levels | 3, strides 8, 16, 32 (backbone channels 128, 256, 512 projected to 256) |
| Encoder | Hybrid encoder: 1 transformer layer on the stride-32 map only, 8 heads, FFN 1024, then a CNN fusion path |
| Decoder | 3 layers, 8 heads, FFN 1024, 4 sampling points per level, width 256 |
| Object queries | 300, chosen from the encoder output (top-k) |
| Box refinement | Iterative in every decoder layer |
| Activation | SiLU, no dropout |
| Output | One box and one class score per query, with no NMS |
| Image input | Pixel values in 0 to 1 (rescale only, no mean/std normalization), height and width padded to a multiple of 32 |

### Loss (from the checkpoint)

| Term | Setting |
|---|---|
| Classification | Varifocal / focal loss, alpha 0.75, gamma 2, weight 1 |
| Box | L1 weight 5, GIoU weight 2 |
| Matching | Hungarian: class cost 2, box cost 5, GIoU cost 2 |
| Auxiliary losses | On, one set per decoder layer |
| Denoising | 100 denoising queries, label noise 0.5, box noise scale 1 |

## How it is adapted to ACDC

`load_rtdetr_model(checkpoint, class_names)`:

1. Loads the pretrained model and gives it ACDC's 8 classes: person, rider, car, truck, bus, train, motorcycle,
   bicycle. The classification heads change from 80 to 8 outputs, so Hugging Face prints a "MISMATCH" warning.
   This is expected.
2. Copies the pretrained class rows that match by name into the new heads: person, car, truck, bus, train, bicycle,
   and COCO's `motorbike` into `motorcycle`. `rider` has no COCO class, so it starts from COCO's `person` row.
   This covers the encoder score head, every decoder class head and the denoising class embeddings.
3. Sets `eval_size` and `anchor_image_size` to `None`, so positions and anchors are built for the actual
   rectangular input (up to 1920 px wide) instead of a fixed 640 x 640.

## Data pipeline (`RTDetrDataset`)

- Reads the same exported PNGs and YOLO labels as the YOLO trainers (`data/ACDC_YOLO/` or your own export).
- Resizes so the long side equals `image_size`, then pads the bottom and right to a multiple of 32 with gray (114).
  Padding only on those sides means box coordinates do not shift.
- Converts normalized YOLO boxes to COCO pixel boxes, then to the processor's normalized center format.
- Light train augmentation when enabled: horizontal flip; long-side scale jitter in
  `[image_size*(1-scale), image_size*(1+scale)]`; mild `ColorJitter` on night/rain filenames only.
- `fog_oversample` uses a weighted sampler so scarce fog images are drawn more often each epoch.
- Validation is never augmented. `RTDetrImageProcessor` uses `do_resize=False` and `do_pad=False`.

## Training loop (`train_rtdetr`)

- Each epoch trains on the train split, then computes validation mAP50-95 and mAP50 (torchmetrics, IoU 0.50 to 0.95).
- The checkpoint with the best validation mAP50-95 is saved to `best_model/` (model and processor).
- Every finished epoch also overwrites `last_model/` (weights, processor, and `training_state.pt` with
  optimizer / scheduler / scaler / epoch). If a long run is interrupted after an epoch completes,
  continue it with `python -m src.train --resume runs/rtdetr/<timestamp>`.
  `--output-dir` copies each finished epoch to another folder. The Azure job points this at the
  mounted runs output, so canceling the job keeps those checkpoints.
  `python -m src.evaluate` still loads `best_model` via `configuration.json`.
- Early stopping uses `patience` on validation mAP50-95.
- Loss is scaled per accumulation window, so a final partial window does not over-weight its images.
- Training stops with an error if the loss or the validation mAP becomes non-finite or undefined.
- Printed output: the training configuration, a loss line every 100 batches, and one summary line per epoch
  (loss, validation mAP50-95, best so far).

## Outputs

`runs/rtdetr/<timestamp>/`:

| File | Contents |
|---|---|
| `configuration.json` | Merged settings, dataset YAML and the best checkpoint path |
| `best_model/` | Best checkpoint (`save_pretrained` format) |
| `last_model/` | Latest epoch (`save_pretrained` + `training_state.pt`) |
| `last_checkpoint.json` | Epoch and path of `last_model/` after the most recent finished epoch |
| `training.csv` | Per epoch: train loss, val mAP50-95, val mAP50, learning rate, seconds |
| `training_curves.png` | Training loss and validation mAP50-95 |
| `evaluation/` | Written by `python -m src.evaluate`: `report.md`, `average_precision.csv`, `average_precision.png` |

## Evaluation

`python -m src.evaluate` loads `best_model/`, predicts the 406 ACDC test images at the trained `image_size` with a
score threshold of 0.001, and reports mAP50-95, mAP50, mAP75 and recall overall, per class and per weather.

## Hardware notes (Quadro P4000, 8 GB)

- Needs the CUDA 12.6 PyTorch build (`sm_61`); see the README setup section.
- One forward and backward pass at 960 x 544, batch 2, used about 1.1 GB of GPU memory.
- `cache: ram` stores every decoded image. The pooled set at full resolution can use a lot of memory, so lower
  `image_size` or set `cache: false` if RAM runs out.

## Training later for adverse weather

1. Export the pool: `python -m src.data --bdd100k --output-dir data/ACDC_BDD_YOLO`.
2. Train with `--dataset-yaml data/ACDC_BDD_YOLO/ACDC.yaml`, starting with `--epochs 3 --image-size 960` as a smoke test.
3. Compare against the ACDC-only run with `python -m src.report runs/<a> runs/<b>`.

`image_adaptive: true` on the `rtdetr` experiment trains `ImageAdaptiveCNN` jointly in front of the detector.
Defog runs only on filenames that start with `fog_`. The front-end weights are saved as `ia_frontend.pt` beside
the detector. Use the separate two-stage runner above for ACDC-only adaptation.
