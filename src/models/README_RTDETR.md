# RT-DETRv2 (ViT baseline)

The transformer baseline for the ACDC adverse-weather detection project. It is trained and evaluated on the
same exported images, split and metrics as the YOLO models, so the numbers are directly comparable.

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
   and COCO's `motorbike` into `motorcycle`. This covers the encoder score head, every decoder class head and the
   denoising class embeddings. `rider` has no COCO class and starts from scratch.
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
  optimizer / scheduler / scaler / epoch). If a long run is interrupted after an epoch completes, use
  `last_model/` to recover; `python -m src.evaluate` still loads `best_model` via `configuration.json`.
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

Ideas not implemented yet: an image-adaptive front end for RT-DETR (as in IA-YOLO), a second training stage on
ACDC only, and a larger backbone (`rtdetr_v2_r50vd`).
