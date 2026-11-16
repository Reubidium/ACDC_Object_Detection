"""Shared helpers: configuration loading, device selection, plots, and IA previews."""

import csv
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "primary.yaml"


def load_config(config_path):
    """Load a YAML or JSON object, explaining errors before falling back to defaults."""
    config_path = Path(config_path)
    print(f"Attempting to read configuration from {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as file:
            if config_path.suffix.lower() in {".yaml", ".yml"}:
                config = yaml.safe_load(file)
            else:
                config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("The configuration must contain a mapping/object.")

        print("Configuration loaded successfully.")
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Could not load configuration. Reason: {error}")
        config = {}

    return config


def select_device(device="auto", allow_mps=True):
    """Use the requested device, or select CUDA, then MPS (optional), then CPU."""
    if device != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if allow_mps and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_training_plot(history, path):
    """Save the training loss and validation mAP curves."""
    from matplotlib import pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training loss")
    axes[1].plot(epochs, [row["val_map50_95"] for row in history])
    axes[1].set(xlabel="Epoch", ylabel="AP (0–1)", title="Validation mAP50–95")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Image-adjustment (IA) previews: before/after images and filter-setting logs.
# Heavy dependencies are imported lazily so that the helpers above stay light.
# ---------------------------------------------------------------------------


def _picture(tensor):
    import numpy as np
    from PIL import Image

    pixels = tensor.detach().float().cpu().clamp(0, 1)
    pixels = pixels.permute(1, 2, 0).numpy()
    return Image.fromarray(np.rint(255 * pixels).astype(np.uint8))


def _save_pair(before, after, folder, name, show):
    from PIL import Image, ImageDraw

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    left, right = _picture(before), _picture(after)
    width, height = left.size
    pair = Image.new("RGB", (2 * width, height + 24), "white")
    pair.paste(left, (0, 24))
    pair.paste(right, (width, 24))
    draw = ImageDraw.Draw(pair)
    draw.text((8, 5), "Before IA", fill="black")
    draw.text((width + 8, 5), "After IA", fill="black")
    right.save(folder / f"{name}_refined.png")
    pair.save(folder / f"{name}_comparison.jpg", quality=95)
    if show:
        from IPython.display import display

        small = pair.copy()
        small.thumbnail((960, 520))
        display(small)


class TrainingPreviews:
    """Ultralytics callbacks that save IA before/after previews during training."""

    def __init__(self, every=1, show=True):
        if not isinstance(every, int) or every < 1:
            raise ValueError("Preview interval must be a positive number of epochs.")
        self.every, self.show = every, show
        self.paths = []
        self.saved = set()

    def attach(self, model):
        previous = getattr(model, "_ia_training_previews", None)
        if previous is not None:
            previous.detach(model)
        model.add_callback("on_train_start", self.start)
        model.add_callback("on_train_epoch_end", self.epoch_end)
        model.add_callback("on_train_end", self.finish)
        model._ia_training_previews = self

    def detach(self, model):
        for event, callback in (("on_train_start", self.start),
                                ("on_train_epoch_end", self.epoch_end),
                                ("on_train_end", self.finish)):
            if callback in model.callbacks[event]:
                model.callbacks[event].remove(callback)

    def start(self, trainer):
        from ultralytics.utils import RANK

        if RANK not in {-1, 0}:
            return
        self.paths = []
        self.saved = set()
        files = sorted(trainer.test_loader.dataset.im_files)
        # Prefer one validation scene per ACDC weather condition.
        for weather in ("fog", "night", "rain", "snow"):
            matches = [p for p in files if weather in Path(p).parts
                       or Path(p).name.startswith(weather + "_")]
            if matches:
                self.paths.append(matches[0])
        self.paths = list(dict.fromkeys(self.paths)) or files[:1]
        self.folder = Path(trainer.save_dir) / "refinements" / "train"
        self._save(trainer, 0)

    def epoch_end(self, trainer):
        epoch = trainer.epoch + 1
        if epoch == 1 or epoch % self.every == 0:
            self._save(trainer, epoch)

    def finish(self, trainer):
        self._save(trainer, trainer.epoch + 1)

    def _save(self, trainer, epoch):
        import cv2
        import numpy as np
        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import RANK

        from .models.ia_yolo import fog_mask_from_paths

        if RANK not in {-1, 0} or epoch in self.saved or not self.paths:
            return
        with torch.inference_mode():
            network = trainer.ema.ema if trainer.ema else trainer.model
            network = getattr(network, "module", network)
            front = network.ia_frontend
            parameter = next(front.parameters())
            has_defog = front.has_defog
            if has_defog:
                log = self.folder / "filter_settings.csv"
                columns = [
                    "epoch", "image", "contrast", "gamma", "wb_red", "wb_green", "wb_blue",
                    *[f"tone_{i}" for i in range(8)], "sharpness", "defog_strength", "defog_applied",
                ]
            else:
                log = self.folder / "settings.csv"
                columns = ["epoch", "image", "contrast", "brightness"]
            was_training = front.training
            front.eval()
            rows = []
            try:
                for index, path in enumerate(self.paths):
                    bgr = cv2.imread(str(path))
                    if bgr is None:
                        raise FileNotFoundError(f"Cannot read preview image: {path}")
                    # Match rectangular training without adding an unnecessary square border.
                    padded = LetterBox(
                        new_shape=(trainer.args.imgsz, trainer.args.imgsz),
                        auto=bool(trainer.args.rect), stride=int(network.stride.max()),
                    )(image=bgr)
                    rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
                    image = torch.from_numpy(rgb).to(device=parameter.device, dtype=parameter.dtype)[None] / 255
                    if has_defog:
                        fog_mask = fog_mask_from_paths([path], image.device)
                        refined = front(image, fog_mask=fog_mask)
                        contrast, gamma, gains, tone, sharpness, defog = front.settings(image)
                        values = [
                            contrast.item(), gamma.item(), *gains.flatten().tolist(),
                            *tone.flatten().tolist(), sharpness.item(), defog.item(), fog_mask.item(),
                        ]
                    else:
                        refined = front(image)
                        contrast, brightness = front.settings(image)
                        values = [contrast.item(), brightness.item()]
                    name = f"{index + 1:02d}_{Path(path).stem}"
                    _save_pair(image[0], refined[0], self.folder / f"epoch_{epoch:04d}", name, self.show)
                    rows.append([epoch, str(path), *values])
            finally:
                front.train(was_training)
            needs_header = not log.exists()
            with log.open("a", newline="") as handle:
                writer = csv.writer(handle)
                if needs_header:
                    writer.writerow(columns)
                writer.writerows(rows)
            self.saved.add(epoch)
            print(f"IA preview: epoch {epoch} -> {self.folder / f'epoch_{epoch:04d}'}")


class _PredictionPreviews:
    def __init__(self):
        self.hook = None
        self.pair = None
        self.count = 0

    def start(self, predictor):
        self.hook = predictor.model.model.ia_frontend.register_forward_hook(self.capture)

    def capture(self, module, inputs, output):
        self.pair = (inputs[0].detach().cpu(), output.detach().cpu())

    def batch_end(self, predictor):
        if self.pair is None:
            raise RuntimeError("The IA frontend did not run for this prediction batch.")
        before, after = self.pair
        for path, original, refined in zip(predictor.batch[0], before, after, strict=True):
            self.count += 1
            name = f"{self.count:05d}_{Path(path).stem}"
            _save_pair(original, refined, Path(predictor.save_dir) / "refinements", name, show=True)
        self.pair = None

    def close(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        self.pair = None


def predict_with_previews(model, source, show_refinements=True, **kwargs):
    """Save detections; optionally save/display the exact IA output for every image."""
    if not hasattr(model.model, "ia_frontend"):
        raise ValueError("Load your trained IA checkpoint (best.pt), not the original yolov12n.pt.")
    views = _PredictionPreviews()
    callbacks = {"on_predict_start": views.start, "on_predict_batch_end": views.batch_end}
    if show_refinements:
        for event, callback in callbacks.items():
            model.add_callback(event, callback)
    count = 0
    predictions = None
    try:
        # Streaming avoids holding an entire ACDC split's images in memory.
        options = dict(kwargs, save=True, augment=False, verbose=False)
        predictions = model.predict(source, stream=True, **options)
        for result in predictions:
            count += 1
    finally:
        if predictions is not None:
            predictions.close()
        views.close()
        if show_refinements:
            for event, callback in callbacks.items():
                model.callbacks[event].remove(callback)
    folder = Path(model.predictor.save_dir)
    print(f"Predicted {count} images -> {folder}")
    return folder
