"""Benchmark real RT-DETR training batches on CUDA, then optionally start training.

Each candidate runs in a fresh process. Benchmark weights are discarded.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .train import read_training_settings, validate_batch_settings


def choose_batch(results):
    """Select measured throughput among successful candidates, not largest batch."""
    successful = [row for row in results if row.get("status") == "ok"]
    if not successful:
        raise RuntimeError("Neither batch size succeeded; inspect the benchmark logs.")
    return max(successful, key=lambda row: row["images_per_second"])["batch_size"]


def measure(settings, dataset_yaml, batch_size):
    import torch
    from torch.utils.data import DataLoader, Subset
    from transformers import RTDetrImageProcessor, set_seed

    from .data import RTDetrDataset, collate_rtdetr, read_rtdetr_dataset_config, read_rtdetr_augmentation_settings
    from .models.rtdetr import prepare_rtdetr
    from .optimization import build_rtdetr_optimizer
    from .ema import build_rtdetr_ema
    from .train import _forward_rtdetr

    if not torch.cuda.is_available():
        raise RuntimeError("Batch benchmarking requires CUDA; run this on the Azure GPU.")
    settings = dict(settings, batch_size=batch_size)
    validate_batch_settings(settings)
    set_seed(settings["seed"], deterministic=settings["deterministic"])
    train_images, _, names = read_rtdetr_dataset_config(dataset_yaml)
    processor = RTDetrImageProcessor.from_pretrained(settings["checkpoint"], do_resize=False, do_pad=False)
    dataset = RTDetrDataset(train_images, processor, settings["image_size"],
                            augmentation=read_rtdetr_augmentation_settings(settings))
    effective = settings["effective_batch_size"]
    accumulation = effective // batch_size
    # Same random images and effective updates for both physical batch sizes.
    count = effective * 10
    generator = torch.Generator().manual_seed(settings["seed"])
    indices = []
    while len(indices) < count:
        indices.extend(torch.randperm(len(dataset), generator=generator).tolist())
    loader = DataLoader(Subset(dataset, indices[:count]), batch_size=batch_size,
                        num_workers=settings["dataloader_workers"], collate_fn=collate_rtdetr,
                        pin_memory=True)
    device = torch.device("cuda")
    model = prepare_rtdetr(settings["checkpoint"], names,
                           image_adaptive=settings.get("image_adaptive", False)).to(device).train()
    optimizer = build_rtdetr_optimizer(model, settings)
    ema = build_rtdetr_ema(model, settings)
    scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"])
    optimizer.zero_grad(set_to_none=True)
    started = None
    torch.cuda.reset_peak_memory_stats()
    for step, batch in enumerate(loader):
        # Warm up two full optimizer updates, including optimizer-state allocation.
        if step == 2 * accumulation:
            torch.cuda.synchronize()
            started = perf_counter()
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = [{key: value.to(device, non_blocking=True) for key, value in label.items()}
                  for label in batch["labels"]]
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            loss = _forward_rtdetr(model, pixels, labels, batch, device).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite benchmark loss.")
        scaler.scale(loss / accumulation).backward()
        if (step + 1) % accumulation == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None and scaler.get_scale() >= previous_scale:
                ema.update(model)
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    return {"batch_size": batch_size, "status": "ok", "seconds": elapsed,
            "images_per_second": effective * 8 / elapsed,
            "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024 ** 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/vit_baseline.yaml"))
    parser.add_argument("--experiment", default="rtdetr")
    parser.add_argument("--dataset-yaml", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--train", action="store_true", help="Train with the fastest successful batch.")
    parser.add_argument("--worker-batch", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    shared, experiments = read_training_settings(args.config)
    settings = dict(shared, **experiments[args.experiment])
    if args.worker_batch is not None:
        result = measure(settings, args.dataset_yaml, args.worker_batch)
        print("BENCHMARK_RESULT=" + json.dumps(result), flush=True)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for batch_size in (4, 8):
        command = [sys.executable, "-u", "-m", "src.benchmark_rtdetr", "--config", str(args.config),
                   "--experiment", args.experiment, "--dataset-yaml", str(args.dataset_yaml),
                   "--output-dir", str(args.output_dir), "--worker-batch", str(batch_size)]
        print(f"Benchmarking batch {batch_size} (effective batch 16 in the supplied config)...", flush=True)
        result = {"batch_size": batch_size, "status": "failed"}
        with (args.output_dir / f"batch_{batch_size}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace")
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                if line.startswith("BENCHMARK_RESULT="):
                    result = json.loads(line.partition("=")[2])
            if process.wait() != 0:
                result = {"batch_size": batch_size, "status": "failed"}
        results.append(result)
    report = {"config": str(args.config), "settings": settings, "results": results}
    (args.output_dir / "batch_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    selected = choose_batch(results)
    report["selected_batch_size"] = selected
    (args.output_dir / "batch_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected batch size {selected} by measured training throughput.", flush=True)
    if args.train:
        subprocess.run([sys.executable, "-u", "-m", "src.train", "--config", str(args.config),
                        args.experiment, "--dataset-yaml", str(args.dataset_yaml),
                        "--batch-size", str(selected), "--epochs", str(args.epochs),
                        "--output-dir", str(args.output_dir)], check=True)


if __name__ == "__main__":
    main()
