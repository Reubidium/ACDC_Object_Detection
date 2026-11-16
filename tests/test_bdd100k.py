"""BDD100K tests.

* Unit tests build a miniature BDD100K tree, so they always run.
* ``TestRealBDD100K`` reads your downloaded data in ``data/BDD100K`` and prints how many
  images and boxes are usable for training and validation/testing. It is skipped until the
  detection labels (``det_train.json`` / ``det_val.json``) are extracted next to the images.

Run it directly:          python tests/test_bdd100k.py          (all BDD100K tests + the report)
                           python tests/test_bdd100k.py --report (only the real-data report)
or with pytest:            python -m pytest tests/test_bdd100k.py -k Real
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets `python tests/test_bdd100k.py` import src

import pytest
from PIL import Image
from torch.utils.data import Subset

from src.bdd100k_stats import (
    OTHER,
    format_all_classes_table,
    format_other_table,
    format_statistics,
    split_statistics,
)
from src.data import (
    BDD100K_IMAGE_SIZE,
    BDD100K_ROOT,
    BDD100KDetection,
    CLASS_NAME_TO_ID,
    CLASSES,
    CONDITIONS,
    ConcatSubset,
    bdd100k_condition,
    bdd100k_objects,
    create_yolo_dataset,
    subset_filenames,
    validate_existing_yolo_split_files,
)

DEFAULT_TRAIN_CAP = 1000  # defaults of python -m src.data --bdd100k
DEFAULT_VAL_CAP = 100


# ---------------------------------------------------------------------------
# Unit tests on a miniature BDD100K tree
# ---------------------------------------------------------------------------


def make_fake_bdd100k(root):
    """A miniature BDD100K tree: det_train.json plus 1280x720 JPEGs."""
    images = root / "images" / "100k" / "train"
    images.mkdir(parents=True)
    box = lambda x1, y1, x2, y2: {"x1": x1, "y1": y1, "x2": x2, "y2": y2}  # noqa: E731
    entries = [
        {"name": "fog1.jpg", "attributes": {"weather": "foggy", "timeofday": "daytime"}, "labels": [
            {"category": "car", "box2d": box(100, 100, 300, 250), "attributes": {"crowd": False}},
            {"category": "traffic sign", "box2d": box(0, 0, 50, 50), "attributes": {}},
            {"category": "pedestrian", "box2d": box(-20, 10, 40, 90), "attributes": {}},
            {"category": "bike", "box2d": box(10, 10, 10.5, 10.5), "attributes": {}},
            {"category": "bus", "box2d": box(500, 200, 900, 400), "attributes": {"crowd": True}},
        ]},
        {"name": "rain1.jpg", "attributes": {"weather": "rainy", "timeofday": "night"}, "labels": []},
        {"name": "rain2.jpg", "attributes": {"weather": "rainy", "timeofday": "daytime"}, "labels": []},
        {"name": "night1.jpg", "attributes": {"weather": "clear", "timeofday": "night"}, "labels": [
            {"category": "motor", "box2d": box(1200, 600, 1300, 800), "attributes": {}},
        ]},
        {"name": "clear1.jpg", "attributes": {"weather": "clear", "timeofday": "daytime"}, "labels": []},
        {"name": "nolabels.jpg", "attributes": {"weather": "snowy", "timeofday": "daytime"}},
    ]
    for entry in entries:
        Image.new("RGB", BDD100K_IMAGE_SIZE, (10, 20, 30)).save(images / entry["name"])
    (root / "det_train.json").write_text(json.dumps(entries), encoding="utf-8")
    return root


def test_condition_priority():
    assert bdd100k_condition({"weather": "foggy", "timeofday": "night"}) == "fog"
    assert bdd100k_condition({"weather": "clear", "timeofday": "night"}) == "night"
    assert bdd100k_condition({"weather": "clear", "timeofday": "daytime"}) is None
    assert bdd100k_condition(None) is None


def test_objects_keep_only_acdc_classes_and_clip_boxes():
    labels = [
        {"category": "pedestrian", "box2d": {"x1": -5, "y1": 0, "x2": 30, "y2": 60}},
        {"category": "person", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},  # 2018 name
        {"category": "motor", "box2d": {"x1": 1250, "y1": 700, "x2": 1400, "y2": 800}},
        {"category": "traffic light", "box2d": {"x1": 0, "y1": 0, "x2": 9, "y2": 9}},
        {"category": "car", "box2d": {"x1": 5, "y1": 5, "x2": 5.4, "y2": 50}},  # under 1 px wide
        {"category": "bus", "box2d": {"x1": 0, "y1": 0, "x2": 90, "y2": 90}, "attributes": {"crowd": True}},
        {"category": "lane/crosswalk", "poly2d": []},
    ]
    objects, skipped = bdd100k_objects(labels, *BDD100K_IMAGE_SIZE)

    assert [obj["name"] for obj in objects] == ["person", "person", "motorcycle"]
    assert objects[0]["bbox"] == [0.0, 0.0, 30.0, 60.0]
    left, top, width, height = objects[2]["bbox"]
    assert left + width <= BDD100K_IMAGE_SIZE[0] and top + height <= BDD100K_IMAGE_SIZE[1]
    assert skipped == 2  # tiny car and crowd bus


def test_keeps_only_adverse_images_with_acdc_classes(tmp_path):
    dataset = BDD100KDetection(make_fake_bdd100k(tmp_path), "train")

    conditions = sorted(record["condition"] for record in dataset.records)
    assert conditions == ["fog", "night", "rain", "rain"]  # clear and unlabeled images are dropped
    fog = next(record for record in dataset.records if record["condition"] == "fog")
    assert fog["filename"] == "fog_bdd_train_fog1.png"
    assert [obj["name"] for obj in fog["objects"]] == ["car", "person"]  # sign, tiny box, crowd dropped
    assert fog["objects"][1]["bbox"][0] == 0  # box clipped to the image
    assert dataset.skipped_boxes == 2
    night = next(record for record in dataset.records if record["condition"] == "night")
    assert night["objects"][0]["name"] == "motorcycle"
    assert night["objects"][0]["bbox"][0] + night["objects"][0]["bbox"][2] <= 1280


def test_per_condition_limit_is_seeded(tmp_path):
    root = make_fake_bdd100k(tmp_path)
    first = BDD100KDetection(root, "train", max_per_condition=1, seed=8)
    again = BDD100KDetection(root, "train", max_per_condition=1, seed=8)
    assert [r["filename"] for r in first.records] == [r["filename"] for r in again.records]
    assert sum(r["condition"] == "rain" for r in first.records) == 1
    assert first.available_per_condition["rain"] == 2


def test_missing_labels_and_images_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="det_train.json"):
        BDD100KDetection(tmp_path, "train")

    root = make_fake_bdd100k(tmp_path)
    (root / "images" / "100k" / "train" / "fog1.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="fog1.jpg"):
        BDD100KDetection(root, "train")


def test_images_directly_under_100k_folder_are_found(tmp_path):
    """The layout of a plain extraction: data/BDD100K/100k/train/*.jpg (no images/ folder)."""
    root = make_fake_bdd100k(tmp_path)
    (root / "images" / "100k").rename(root / "100k")
    (root / "images").rmdir()
    dataset = BDD100KDetection(root, "train")
    assert len(dataset) == 4
    dataset[0]  # the image opens and has the expected size


def test_per_image_label_files_are_supported(tmp_path):
    """The 2018 'Labels' archive: 100k/<split>/<image>.json next to the JPEGs, labels under frames[0].objects."""
    root = make_fake_bdd100k(tmp_path)
    entries = json.loads((root / "det_train.json").read_text(encoding="utf-8"))
    folder = root / "100k" / "train"
    (root / "images" / "100k").rename(root / "100k")
    (root / "images").rmdir()
    (root / "det_train.json").unlink()
    for entry in entries:
        if "labels" not in entry:
            continue  # per-image files always carry a frame
        stem = Path(entry["name"]).stem
        frame = {"timestamp": 10000, "objects": entry["labels"]}
        (folder / f"{stem}.json").write_text(
            json.dumps({"name": stem, "attributes": entry["attributes"], "frames": [frame]}), encoding="utf-8"
        )

    dataset = BDD100KDetection(root, "train")

    assert sorted(r["condition"] for r in dataset.records) == ["fog", "night", "rain", "rain"]
    fog = next(r for r in dataset.records if r["condition"] == "fog")
    assert fog["filename"] == "fog_bdd_train_fog1.png"
    assert [obj["name"] for obj in fog["objects"]] == ["car", "person"]
    assert split_statistics(root, "train")["conditions"]["fog"]["usable"] == 1

def test_export_converts_to_png_with_labels(tmp_path):
    bdd = BDD100KDetection(make_fake_bdd100k(tmp_path / "bdd"), "train")
    subset = ConcatSubset([Subset(bdd, range(len(bdd)))])
    output = tmp_path / "out"

    assert len(subset) == 4
    validate_existing_yolo_split_files({"train": subset}, output_root=output)
    create_yolo_dataset({"train": subset}, output_root=output)

    png = output / "images" / "train" / "fog_bdd_train_fog1.png"
    assert Image.open(png).format == "PNG"
    label_lines = (output / "labels" / "train" / "fog_bdd_train_fog1.txt").read_text().splitlines()
    assert sorted(line.split()[0] for line in label_lines) == sorted(
        [str(CLASS_NAME_TO_ID["car"]), str(CLASS_NAME_TO_ID["person"])]
    )
    assert (output / "labels" / "train" / "rain_bdd_train_rain2.txt").read_text() == ""  # no objects: empty label file
    assert sorted(subset_filenames(subset)) == sorted(p.name for p in (output / "images" / "train").iterdir())


def test_statistics_count_usable_images(tmp_path):
    root = make_fake_bdd100k(tmp_path)
    stats = split_statistics(root, "train")
    conditions = stats["conditions"]

    assert stats["labeled_images"] == 6 and stats["labeled_and_on_disk"] == 6
    assert (conditions["fog"]["labeled"], conditions["fog"]["usable"], conditions["fog"]["boxes"]) == (1, 1, 2)
    assert (conditions["rain"]["labeled"], conditions["rain"]["usable"]) == (2, 0)  # no boxes
    assert (conditions["night"]["usable"], conditions["night"]["classes"]) == (1, {"motorcycle": 1})
    assert conditions["snow"]["labeled"] == 1 and conditions["snow"]["usable"] == 0  # entry has no labels
    assert conditions[OTHER]["labeled"] == 1
    assert stats["skipped_boxes"] == 2
    assert "adverse total" in format_statistics("train", stats)

    # Counting every class as well: fog1's traffic sign is a box, but still not an ACDC class.
    assert conditions["fog"]["any_class_categories"] == {"car": 1, "traffic sign": 1, "person": 1}
    assert conditions["fog"]["any_class_usable"] == 1
    assert "traffic sign" in format_all_classes_table(stats)

    summary = format_all_weather_summary({"train": stats})
    assert "TOTAL if you use everything" in summary and "other (non-adverse)" in summary

    (root / "images" / "100k" / "train" / "fog1.jpg").unlink()
    assert split_statistics(root, "train")["conditions"]["fog"]["usable"] == 0  # image missing on disk
    assert split_statistics(root, "val") is None  # no val labels


# ---------------------------------------------------------------------------
# Your real data: how many images can be used?
# ---------------------------------------------------------------------------


def real_label_file(split):
    try:
        return BDD100KDetection._find_label_file(BDD100K_ROOT.resolve(), split)
    except FileNotFoundError:
        return None


def skip_reason():
    jpg_counts = {
        split: sum(1 for _ in (BDD100K_ROOT / "100k" / split).glob("*.jpg"))
        if (BDD100K_ROOT / "100k" / split).is_dir() else 0
        for split in ("train", "val")
    }
    return (
        f"No BDD100K detection labels under {BDD100K_ROOT} (JPEGs on disk: train {jpg_counts['train']:,}, "
        f"val {jpg_counts['val']:,}). Extract det_train.json and det_val.json (Detection 2020 Labels), "
        "bdd100k_labels_images_*.json, or the per-image 100k/<split>/*.json files (Labels, 2018) there."
    )


def summarize(dataset, cap):
    """Per-condition image counts for a loaded split."""
    rows = {}
    for condition in CONDITIONS:
        records = [r for r in dataset.records if r["condition"] == condition]
        with_boxes = [r for r in records if r["objects"]]
        rows[condition] = {
            "images": len(records),
            "with_boxes": len(with_boxes),
            "boxes": sum(len(r["objects"]) for r in records),
            "default_export": min(len(records), cap) if cap else len(records),
        }
    return rows


def format_summary(title, role, rows, cap):
    header = f"{'condition':<10}{'images':>9}{'with boxes':>12}{'boxes':>10}{f'export (cap {cap})':>20}"
    lines = [f"\n{title}  ->  {role}", header, "-" * len(header)]
    for condition, row in rows.items():
        lines.append(
            f"{condition:<10}{row['images']:>9,}{row['with_boxes']:>12,}{row['boxes']:>10,}{row['default_export']:>20,}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'total':<10}{sum(r['images'] for r in rows.values()):>9,}"
        f"{sum(r['with_boxes'] for r in rows.values()):>12,}{sum(r['boxes'] for r in rows.values()):>10,}"
        f"{sum(r['default_export'] for r in rows.values()):>20,}"
    )
    return "\n".join(lines)


def format_usable_table(train, val):
    """One table: images that have at least one bounding box, per condition and split."""
    header = f"{'condition':<12}{'train (images)':>16}{'val (images)':>15}{'total':>10}"
    lines = [
        "\nIMAGES WITH BOUNDING BOXES YOU CAN USE (BDD100K, ACDC classes only)",
        header,
        "=" * len(header),
    ]
    for condition in CONDITIONS:
        a, b = train[condition]["with_boxes"], val[condition]["with_boxes"]
        lines.append(f"{condition:<12}{a:>16,}{b:>15,}{a + b:>10,}")
    lines.append("-" * len(header))
    a = sum(row["with_boxes"] for row in train.values())
    b = sum(row["with_boxes"] for row in val.values())
    lines.append(f"{'TOTAL':<12}{a:>16,}{b:>15,}{a + b:>10,}")
    lines.append("=" * len(header))
    lines.append("train = used for training; val = used for validation (ACDC val stays the held-out test set).")
    return "\n".join(lines)


def format_all_weather_summary(stats_by_split):
    """Adverse vs non-adverse images with boxes (ACDC classes) for each split."""
    header = f"{'':<28}" + "".join(f"{split + ' (images)':>16}{split + ' (boxes)':>15}" for split in stats_by_split)
    lines = ["\nALL WEATHER: IMAGES WITH BOUNDING BOXES (ACDC classes only)", header, "=" * len(header)]

    def row(label, picker):
        cells = ""
        for stats in stats_by_split.values():
            images, boxes = picker(stats)
            cells += f"{images:>16,}{boxes:>15,}"
        return f"{label:<28}{cells}"

    def adverse(stats):
        counts = [stats["conditions"][c] for c in CONDITIONS]
        return sum(c["usable"] for c in counts), sum(c["boxes"] for c in counts)

    def other(stats):
        counts = stats["conditions"][OTHER]
        return counts["usable"], counts["boxes"]

    lines.append(row("adverse (fog/night/rain/snow)", adverse))
    lines.append(row("other (non-adverse)", other))
    lines.append("-" * len(header))
    lines.append(row("TOTAL if you use everything", lambda s: tuple(a + b for a, b in zip(adverse(s), other(s)))))
    lines.append("=" * len(header))
    lines.append("'other' = clear, overcast, partly cloudy and undefined weather in daytime or dawn/dusk.")
    return "\n".join(lines)


def format_class_table(dataset_by_split):
    """Bounding boxes per class (adverse images only) for each split."""
    header = f"{'class':<12}" + "".join(f"{split + ' (boxes)':>16}" for split in dataset_by_split)
    lines = ["\nBOUNDING BOXES PER CLASS", header, "=" * len(header)]
    totals = {split: {name: 0 for name in CLASSES} for split in dataset_by_split}
    for split, dataset in dataset_by_split.items():
        for record in dataset.records:
            for obj in record["objects"]:
                totals[split][obj["name"]] += 1
    for name in CLASSES:
        lines.append(f"{name:<12}" + "".join(f"{totals[split][name]:>16,}" for split in dataset_by_split))
    lines.append("-" * len(header))
    lines.append(f"{'TOTAL':<12}" + "".join(f"{sum(totals[split].values()):>16,}" for split in dataset_by_split))
    return "\n".join(lines)


@pytest.fixture(scope="module")
def real_datasets():
    missing = [split for split in ("train", "val") if real_label_file(split) is None]
    if missing:
        pytest.skip(skip_reason())
    return {split: BDD100KDetection(BDD100K_ROOT, split) for split in ("train", "val")}


class TestRealBDD100K:
    def test_report_usable_images(self, real_datasets, capsys):
        train = summarize(real_datasets["train"], DEFAULT_TRAIN_CAP)
        val = summarize(real_datasets["val"], DEFAULT_VAL_CAP)
        with capsys.disabled():
            print("\n" + format_usable_table(train, val))
            print(format_all_weather_summary({
                split: split_statistics(BDD100K_ROOT.resolve(), split) for split in ("train", "val")
            }))
            print(format_class_table(real_datasets))
            print("\n\nIF EVERY BDD100K CLASS COUNTS (not only the 8 ACDC classes; adds traffic light / traffic sign)")
            for split in ("train", "val"):
                print(f"\nBDD100K {split}:")
                print(format_all_classes_table(split_statistics(BDD100K_ROOT.resolve(), split)))
            print("\n\nOTHER (NON-ADVERSE) IMAGES YOU COULD ALSO USE - not exported unless you add them")
            for split in ("train", "val"):
                print(f"\nBDD100K {split}:")
                print(format_other_table(split_statistics(BDD100K_ROOT.resolve(), split)))
            print("\n\nBDD100K images usable by this project (fog / night / rain / snow only; ACDC classes only)")
            print(format_summary("BDD100K train", "TRAINING split", train, DEFAULT_TRAIN_CAP))
            print(format_summary("BDD100K val", "VALIDATION / TESTING (the ACDC val set stays the held-out test set)", val, DEFAULT_VAL_CAP))
            print("\n'with boxes' = images with at least one usable box; 'export' = images "
                  "python -m src.data --bdd100k would copy with the default caps (0 caps = all).\n")

        for rows in (train, val):
            assert sum(row["images"] for row in rows.values()) > 0
            assert sum(row["boxes"] for row in rows.values()) > 0

    def test_every_adverse_condition_is_present_in_training(self, real_datasets):
        counts = summarize(real_datasets["train"], DEFAULT_TRAIN_CAP)
        assert all(counts[condition]["with_boxes"] > 0 for condition in CONDITIONS)

    def test_records_point_at_readable_images_of_the_expected_size(self, real_datasets):
        for dataset in real_datasets.values():
            for record in dataset.records[:: max(1, len(dataset) // 25)]:
                assert Path(record["image_path"]).is_file()
            image, target = dataset[0]
            assert image.size == BDD100K_IMAGE_SIZE
            assert all(obj["name"] in CLASSES for obj in target["objects"])

    def test_stats_script_agrees_with_the_loader(self, real_datasets):
        for split, dataset in real_datasets.items():
            stats = split_statistics(BDD100K_ROOT.resolve(), split)
            for condition in CONDITIONS:
                expected = sum(1 for r in dataset.records if r["condition"] == condition and r["objects"])
                assert stats["conditions"][condition]["usable"] == expected

if __name__ == "__main__":
    arguments = [__file__, "-q", "-rs", "-p", "no:cacheprovider"]
    if "--report" in sys.argv[1:]:
        arguments += ["-k", "test_report_usable_images"]
    raise SystemExit(pytest.main(arguments))
