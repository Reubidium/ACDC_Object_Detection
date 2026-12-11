"""Print parameter counts for the unique detectors configured in experiments.json."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT


def build_detector(family, checkpoint):
    from src.constants import ACDC_CLASSES

    if family in ("yolo", "ia_yolo"):
        from ultralytics.nn.tasks import DetectionModel
        from src.models.IA_YOLO import IADetectionModel

        architecture = Path(checkpoint).with_suffix(".yaml").name
        detector = IADetectionModel if family == "ia_yolo" else DetectionModel
        return detector(architecture, nc=len(ACDC_CLASSES), verbose=False)

    if family == "yolos":
        from transformers import YolosConfig, YolosForObjectDetection
        from src.models.yolos import detector_config

        return YolosForObjectDetection(detector_config(YolosConfig.from_pretrained(checkpoint), ACDC_CLASSES))

    if family == "rtdetr":
        from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

        config = RTDetrV2Config.from_pretrained(checkpoint)
        config.id2label = dict(enumerate(ACDC_CLASSES))
        config.label2id = {name: index for index, name in config.id2label.items()}
        config.eval_size = config.anchor_image_size = None
        return RTDetrV2ForObjectDetection(config)

    raise ValueError(f"Unsupported detector family: {family}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/experiments.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    models = {}
    for experiment in config["experiments"].values():
        settings = config["shared"] | experiment
        key = (settings["model"], settings["checkpoint"])
        models[key] = models.get(key, 0) + 1

    print(f"{'Family':<10} {'Checkpoint':<35} {'Experiments':>11} {'Parameters':>14}")
    for (family, checkpoint), repeats in models.items():
        model = build_detector(family, checkpoint)
        count = sum(parameter.numel() for parameter in model.parameters())
        print(f"{family:<10} {checkpoint:<35} {repeats:>11} {count:>14,}", flush=True)
        del model


if __name__ == "__main__":
    main()
