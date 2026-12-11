"""Find the largest synthetic training batch at each dataset's native resolution."""
import argparse
import gc
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.probe_memory import CONFIG_PATH, FRAME_SIZES, probe, read_training_settings


def largest_batch(fits, limit):
    """Double until failure, then check the remaining interval by binary search."""
    best, candidate = 0, 1
    while fits(candidate):
        best = candidate
        if best == limit:
            return best
        candidate = min(2 * best, limit)
    while candidate - best > 1:
        middle = (best + candidate) // 2
        if fits(middle):
            best = middle
        else:
            candidate = middle
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment name from the training configuration")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=64, help="Largest batch to try (default 64)")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--memory-percent", type=float, default=90,
                        help="Maximum peak PyTorch reserved memory as a percentage of VRAM")
    args = parser.parse_args()
    if args.limit < 1 or args.steps < 1 or not 0 < args.memory_percent <= 100:
        parser.error("Use positive steps and limit, and a memory percentage in (0, 100].")
    shared, experiments = read_training_settings(args.config)
    if args.experiment not in experiments:
        parser.error(f"Unknown experiment: {args.experiment}")
    if not torch.cuda.is_available():
        parser.error("This probe requires a CUDA-capable GPU and a CUDA-enabled PyTorch installation.")
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(device).total_memory
    print(f"{torch.cuda.get_device_name(device)} | {total / 2**30:.1f} GiB | "
          f"reserved-memory limit {args.memory_percent:g}%")
    settings = {**shared, **experiments[args.experiment]}
    stages = ["ACDC"] if settings["ACDC_dataset_only"] else ["BDD100K", "ACDC"]
    results = {}
    for stage in stages:
        settings[f"{stage}_image_size"] = max(FRAME_SIZES[stage])

        def fits(batch):
            settings[f"{stage}_batch_size"] = batch
            try:
                _, reserved = probe(args.experiment, stage, settings, device, args.steps)
            except torch.OutOfMemoryError:
                print("Out of GPU memory.", flush=True)
                return False
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            print(f"Peak reserved: {reserved / 2**30:.2f} GiB", flush=True)
            return reserved <= total * args.memory_percent / 100

        results[stage] = largest_batch(fits, args.limit)
    print("\nLargest passing physical batch per stage")
    for stage, best in results.items():
        if best:
            suffix = " (search limit reached)" if best == args.limit else ""
            print(f"{stage}_batch_size = {best}{suffix}")
        else:
            print(f"{stage}: batch 1 did not pass the memory check.")
    return int(not all(results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
