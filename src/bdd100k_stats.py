"""Count the BDD100K images and boxes this project can actually use.

For each split (train, val) it reports, per ACDC-style condition (fog, night, rain, snow):

* how many labeled images belong to that condition,
* how many of those images exist on disk,
* how many of those also have at least one usable box (one of the eight ACDC classes,
  not a crowd box, at least one pixel in size) - these are the images the export can use,
* how many usable boxes there are, in total and per class.

Usage:
    python -m src.bdd100k_stats                       # data/BDD100K, both splits
    python -m src.bdd100k_stats --root D:\\data\\bdd100k --json stats.json
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from .data import (
    BDD100K_IMAGE_SIZE,
    BDD100K_ROOT,
    BDD100KDetection,
    CLASSES,
    CONDITIONS,
    bdd100k_condition,
    bdd100k_objects,
)

OTHER = "other (clear/daytime, not used)"


def list_image_names(root, image_set):
    """Names of the JPEGs on disk inside any folder called ``image_set`` under ``root``."""
    return {path.name for path in root.rglob("*.jpg") if image_set in path.parent.parts}


def split_statistics(root, image_set):
    """Return a statistics dictionary for one split, or None when its label file is missing."""
    try:
        entries, label_path = BDD100KDetection.load_split_entries(root, image_set)
    except FileNotFoundError:
        return None

    on_disk = list_image_names(root, image_set)

    width, height = BDD100K_IMAGE_SIZE
    groups = list(CONDITIONS) + [OTHER]
    stats = {
        "label_file": str(label_path),
        "labeled_images": len(entries),
        "images_on_disk": len(on_disk),
        "labeled_and_on_disk": 0,
        "conditions": {
            group: {
                "labeled": 0, "on_disk": 0, "usable": 0, "boxes": 0, "classes": Counter(),
                # Same counts when every BDD100K class counts (traffic lights/signs included).
                "any_class_usable": 0, "any_class_boxes": 0, "any_class_categories": Counter(),
            }
            for group in groups
        },
        "skipped_boxes": 0,
        # Non-adverse images by "weather | timeofday", e.g. "clear | daytime".
        "other_breakdown": {},
    }

    for entry in entries:
        name = entry.get("name", "")
        group = bdd100k_condition(entry.get("attributes")) or OTHER
        counts = stats["conditions"][group]
        counts["labeled"] += 1

        present = (name in on_disk) or (f"{name}.jpg" in on_disk)
        stats["labeled_and_on_disk"] += present
        counts["on_disk"] += present

        objects, skipped = bdd100k_objects(entry.get("labels") or [], width, height)
        stats["skipped_boxes"] += skipped
        if group == OTHER:
            attributes = entry.get("attributes") or {}
            key = f"{attributes.get('weather', 'undefined')} | {attributes.get('timeofday', 'undefined')}"
            other = stats["other_breakdown"].setdefault(key, {"labeled": 0, "usable": 0, "boxes": 0})
            other["labeled"] += 1
            other["usable"] += bool(present and objects)
            other["boxes"] += len(objects) if present else 0
        if present:
            every_object, _ = bdd100k_objects(entry.get("labels") or [], width, height, acdc_only=False)
            if every_object:
                counts["any_class_usable"] += 1
                counts["any_class_boxes"] += len(every_object)
                counts["any_class_categories"].update(obj["name"] for obj in every_object)
        if present and objects:
            counts["usable"] += 1
            counts["boxes"] += len(objects)
            counts["classes"].update(obj["name"] for obj in objects)

    for counts in stats["conditions"].values():
        counts["classes"] = dict(counts["classes"])
        counts["any_class_categories"] = dict(counts["any_class_categories"])
    return stats


ALL_CLASSES = list(CLASSES) + ["traffic light", "traffic sign"]


def format_all_classes_table(stats):
    """Images and boxes when every BDD100K class counts, not only the eight ACDC classes."""
    header = f"{'condition':<34}{'ACDC classes only':>19}{'any class':>12}{'extra images':>14}"
    lines = [header, "-" * len(header)]
    totals = Counter()
    for condition in CONDITIONS:
        counts = stats["conditions"][condition]
        extra = counts["any_class_usable"] - counts["usable"]
        lines.append(f"{condition:<34}{counts['usable']:>19,}{counts['any_class_usable']:>12,}{extra:>14,}")
        totals.update(usable=counts["usable"], any=counts["any_class_usable"])
    lines.append("-" * len(header))
    lines.append(f"{'adverse total':<34}{totals['usable']:>19,}{totals['any']:>12,}{totals['any'] - totals['usable']:>14,}")
    lines.append("(images with at least one box; 'extra' = only traffic lights/signs, no ACDC-class box)")

    class_header = f"\n{'boxes per class (all BDD100K classes)':<38}" + "".join(f"{c:>9}" for c in CONDITIONS) + f"{'total':>10}"
    lines += [class_header, "-" * len(class_header.strip("\n"))]
    grand = 0
    for name in ALL_CLASSES:
        per_condition = [stats["conditions"][c]["any_class_categories"].get(name, 0) for c in CONDITIONS]
        grand += sum(per_condition)
        marker = "" if name in CLASSES else "  (not an ACDC class)"
        lines.append(f"{name + marker:<38}" + "".join(f"{n:>9,}" for n in per_condition) + f"{sum(per_condition):>10,}")
    lines.append(f"{'TOTAL':<38}" + " " * (9 * len(CONDITIONS)) + f"{grand:>10,}")
    return "\n".join(lines)


def format_other_table(stats):
    """Table of the non-adverse images (clear, overcast, ...) with their usable counts."""
    header = f"{'weather | time of day':<26}{'images':>9}{'with boxes':>12}{'boxes':>10}"
    lines = [header, "-" * len(header)]
    rows = sorted(stats["other_breakdown"].items(), key=lambda item: -item[1]["usable"])
    for key, row in rows:
        lines.append(f"{key:<26}{row['labeled']:>9,}{row['usable']:>12,}{row['boxes']:>10,}")
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL':<26}{sum(r['labeled'] for r in stats['other_breakdown'].values()):>9,}"
        f"{sum(r['usable'] for r in stats['other_breakdown'].values()):>12,}"
        f"{sum(r['boxes'] for r in stats['other_breakdown'].values()):>10,}"
    )
    return "\n".join(lines)


def format_statistics(image_set, stats):
    lines = [f"\n=== BDD100K {image_set} ===  ({stats['label_file']})"]
    lines.append(
        f"Labeled images: {stats['labeled_images']:,} | JPEGs on disk: {stats['images_on_disk']:,} "
        f"| labeled and on disk: {stats['labeled_and_on_disk']:,}"
    )
    header = f"{'condition':<34}{'labeled':>9}{'on disk':>9}{'usable':>9}{'boxes':>9}"
    lines += ["", header, "-" * len(header)]
    totals = Counter()
    for group, counts in stats["conditions"].items():
        lines.append(
            f"{group:<34}{counts['labeled']:>9,}{counts['on_disk']:>9,}{counts['usable']:>9,}{counts['boxes']:>9,}"
        )
        if group in CONDITIONS:
            totals.update({key: counts[key] for key in ("labeled", "on_disk", "usable", "boxes")})
    lines.append("-" * len(header))
    lines.append(
        f"{'adverse total (fog/night/rain/snow)':<34}{totals['labeled']:>9,}{totals['on_disk']:>9,}"
        f"{totals['usable']:>9,}{totals['boxes']:>9,}"
    )

    lines += ["", "Usable boxes per class in adverse images:"]
    class_header = f"{'class':<12}" + "".join(f"{condition:>9}" for condition in CONDITIONS) + f"{'total':>9}"
    lines += [class_header, "-" * len(class_header)]
    for class_name in CLASSES:
        per_condition = [stats["conditions"][c]["classes"].get(class_name, 0) for c in CONDITIONS]
        lines.append(f"{class_name:<12}" + "".join(f"{n:>9,}" for n in per_condition) + f"{sum(per_condition):>9,}")
    lines += ["", "If every BDD100K class counts (not only the ACDC classes):", format_all_classes_table(stats)]
    lines += ["", "Other (non-adverse) images you could also use, by weather | time of day:", format_other_table(stats)]
    lines.append(f"\nSkipped boxes (crowd or under 1 px): {stats['skipped_boxes']:,}")
    lines.append("'usable' = adverse-condition image on disk with at least one box of an ACDC class.")
    return "\n".join(lines)


def describe_missing_labels(root, image_set):
    on_disk = list_image_names(root, image_set)
    return (
        f"\n=== BDD100K {image_set} ===\n"
        f"No labels (det_{image_set}.json, bdd100k_labels_images_{image_set}.json, or a '{image_set}' folder "
        f"of per-image .json files) found under {root}.\n"
        f"JPEGs on disk: {len(on_disk):,}. Without labels no image can be assigned a condition or boxes, "
        "so none are usable yet."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=BDD100K_ROOT, help="BDD100K folder (default: data/BDD100K).")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--json", type=Path, help="Also write the statistics to this JSON file.")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"{root} does not exist. Download BDD100K there (see README).")

    results = {}
    for image_set in args.splits:
        stats = split_statistics(root, image_set)
        if stats is None:
            print(describe_missing_labels(root, image_set))
            continue
        results[image_set] = stats
        print(format_statistics(image_set, stats))

    if args.json and results:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nStatistics written to {args.json}")


if __name__ == "__main__":
    main()
