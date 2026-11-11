"""Fine-tune RT-DETRv2-S on official ACDC splits; select best validation mAP."""

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform

import torch
from torch.utils.data import DataLoader, Subset
import transformers
import yaml

from src.checkpointing import load_training_state, restore_training_state, save_training_state
from src.data import CONDITIONS
from src.evaluate import evaluate, make_dataset
from src.models.rtdetr import DetectionCollator, build_model, build_model_for_resume, move_inputs, optimizer_groups
from src.utils import get_device, load_config, seed_everything, write_json


def save_checkpoint(model, processor, directory):
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    processor.save_pretrained(directory)


def plot_history(history, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row['epoch'] for row in history]
    axes[0].plot(epochs, [row['train_loss'] for row in history])
    axes[0].set(title='Training loss', xlabel='Epoch', ylabel='Loss')
    axes[1].plot(epochs, [row['val_map'] for row in history])
    axes[1].set(title='Validation mAP@50–95', xlabel='Epoch', ylabel='AP (0–1)')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=None, help='Defaults to configs/rtdetr.yaml, or saved config when resuming')
    parser.add_argument('--resume', help='Path to last/ or last/training_state.pt; resume after its completed epoch')
    parser.add_argument('--device', default=None, help='auto, cuda, cpu, or mps (experimental)')
    parser.add_argument('--smoke-test', action='store_true', help='One update and four validation images at 128px')
    args = parser.parse_args()
    state = load_training_state(args.resume) if args.resume else None
    if state:
        if args.smoke_test and not state['smoke_test']:
            parser.error('--smoke-test cannot be applied to a full training checkpoint.')
        config = state['config']
        if args.config and load_config(args.config) != config:
            parser.error('Resume uses the saved config; omit --config or supply the unchanged run config.')
        args.smoke_test = state['smoke_test']
        if state['stopped_early'] or state['epoch'] >= config['training']['epochs']:
            print(f'Run already finished at epoch {state["epoch"]}; no further training needed.')
            return
    else:
        config = load_config(args.config or 'configs/rtdetr.yaml')
    settings = config['training']
    if args.smoke_test and not state:
        config['model']['image_size'] = 128
        settings.update(epochs=1, batch_size=2, accumulation_steps=1, num_workers=0)
    seed_everything(config['seed'])
    device = get_device(args.device or settings['device'])
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    train_dataset = make_dataset(config, 'train')
    val_dataset = make_dataset(config, 'val')
    summary = {}
    for split, dataset in [('train', train_dataset), ('val', val_dataset)]:
        summary[split] = dict(images=len(dataset),
            crowd_boxes=sum(o['iscrowd'] for r in dataset.records for o in r['objects']),
            conditions={c: sum(r['condition'] == c for r in dataset.records) for c in CONDITIONS})
    if args.smoke_test:
        train_dataset = Subset(train_dataset, [0, 1])
        indices = [next(i for i, r in enumerate(val_dataset.records) if r['condition'] == c)
                   for c in CONDITIONS]
        val_dataset = Subset(val_dataset, indices)
    if state:
        dirs = {name: Path(path) for name, path in state['dirs'].items()}
        if not all(directory.is_dir() for directory in dirs.values()):
            raise ValueError('Resume requires the original run output directories to be present.')
        run_id = dirs['logs'].name
        print(f'Resuming after epoch {state["epoch"]}', flush=True)
    else:
        run_id = ('smoke_' if args.smoke_test else '') + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        dirs = {name: Path(root) / run_id for name, root in config['outputs'].items()}
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=False)
        (dirs['logs'] / 'config.yaml').write_text(yaml.safe_dump(config))
        write_json(dirs['logs'] / 'dataset_summary.json', summary)
        write_json(dirs['logs'] / 'environment.json', dict(
            python=platform.python_version(), torch=str(torch.__version__), transformers=transformers.__version__,
            device=str(device), smoke_test=args.smoke_test,
            mps_cpu_fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1',
            crowd_policy=config['model']['crowd_policy']))
    print(f'Run: {run_id}; device: {device}; output: {dirs["logs"]}', flush=True)
    model, processor = build_model_for_resume(state) if state else build_model(config)
    model.to(device)
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(train_dataset, batch_size=settings['batch_size'], shuffle=True,
        num_workers=settings['num_workers'], generator=generator,
        collate_fn=DetectionCollator(processor, training=True,
                                    flip_probability=settings['horizontal_flip_probability'],
                                    crowd_aware=config['model']['crowd_policy'] == 'ignore_unmatched_same_class_crowd'))
    optimizer = torch.optim.AdamW(optimizer_groups(model, settings['learning_rate'],
                                                   settings['backbone_learning_rate']),
                                  weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings['epochs'])
    amp = bool(settings['amp'] and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best_map, stale, history = -1.0, 0, []
    start_epoch = 1
    if state:
        restore_training_state(state, model, optimizer, scheduler, scaler, generator)
        best_map, stale, history = state['best_map'], state['stale'], state['history']
        start_epoch = state['epoch'] + 1
        del state  # Do not retain a second copy of model and optimizer tensors.
    for epoch in range(start_epoch, settings['epochs'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, seen = 0.0, 0
        accumulation = settings['accumulation_steps']
        for step, (inputs, targets) in enumerate(loader):
            # Normalize each accumulation window by its actual image count,
            # including a potentially smaller final batch/window.
            start = (step // accumulation) * accumulation
            end = min(start + accumulation, len(loader))
            window_images = min(end * settings['batch_size'], len(train_dataset)) - start * settings['batch_size']
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = model(**move_inputs(inputs, device)).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch}, batch {step}.')
            batch_count = len(targets)
            scaler.scale(loss * batch_count / window_images).backward()
            total_loss += loss.item() * batch_count
            seen += batch_count
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings['max_grad_norm'])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 25 == 0:
                print(f'Epoch {epoch}: {seen}/{len(train_dataset)} images, loss {total_loss / seen:.4f}', flush=True)
        metrics, predictions = evaluate(model, processor, val_dataset, device,
                                        settings['batch_size'], settings['num_workers'])
        score = metrics['overall']['map']
        if score is None or not math.isfinite(score):
            raise RuntimeError('Validation mAP is undefined; check ground truth and evaluation.')
        row = dict(epoch=epoch, train_loss=total_loss / seen, val_map=score,
                   val_map_50=metrics['overall']['map_50'], learning_rate=optimizer.param_groups[-1]['lr'])
        row.update({f'{c}_map': metrics[c]['map'] for c in CONDITIONS})
        history.append(row)
        with (dirs['logs'] / 'training.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        write_json(dirs['logs'] / f'epoch_{epoch:03d}_metrics.json', metrics)
        save_checkpoint(model, processor, dirs['checkpoints'] / 'last')
        if score > best_map:
            best_map, stale = score, 0
            save_checkpoint(model, processor, dirs['checkpoints'] / 'best')
            write_json(dirs['logs'] / 'best_metrics.json', metrics)
            write_json(dirs['logs'] / 'best_predictions.json', predictions)
            write_json(dirs['logs'] / 'best_epoch.json', {'epoch': epoch, 'val_map': score})
        else:
            stale += 1
        plot_history(history, dirs['figures'] / 'training_curves.png')
        print(f'Epoch {epoch}: loss={row["train_loss"]:.4f}, val mAP={score:.4f}; best={best_map:.4f}', flush=True)
        scheduler.step()
        save_training_state(
            dirs['checkpoints'] / 'last' / 'training_state.pt',
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            generator=generator, epoch=epoch, best_map=best_map, stale=stale,
            history=history, config=config, dirs=dirs, smoke_test=args.smoke_test,
            stopped_early=stale >= settings['patience'],
            model_config=model.config.to_dict(), processor_config=processor.to_dict(),
        )
        if stale >= settings['patience']:
            print('Early stopping: validation mAP has not improved.', flush=True)
            break
    print(f'Best checkpoint: {dirs["checkpoints"] / "best"}', flush=True)
    if args.smoke_test:
        print('Smoke test only: subset metrics are not experiment results.', flush=True)


if __name__ == '__main__':
    main()
