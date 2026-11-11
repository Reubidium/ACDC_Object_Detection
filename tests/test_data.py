"""Regression checks for labeled metadata and unlabeled test loading."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.data import ACDCDetection, CLASSES


class ACDCDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.addClassCleanup(cls.temp.cleanup)
        category_ids = [24, 25, 26, 27, 28, 31, 32, 33]
        cls.datasets = {}
        for split, count in (("train", 1600), ("val", 406), ("test", 2000)):
            images = []
            for index in range(count):
                name = f"fog/{split}/sequence/frame_{index:06d}_rgb_anon.png"
                path = cls.root / "rgb_anon" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if index == 0:
                    Image.new("RGB", (20, 10)).save(path)
                else:
                    path.touch()  # Other images are indexed, not decoded in these tests.
                images.append(dict(id=index, file_name=name, width=20, height=10))
            data = dict(images=images, categories=[
                dict(id=i, name=name) for i, name in zip(category_ids, CLASSES)
            ])
            suffix = "image_info" if split == "test" else "gt_detection"
            if split != "test":
                data["annotations"] = [
                    dict(id=71, image_id=0, category_id=24, bbox=[1, 2, 8, 6],
                         area=31, iscrowd=1),
                    dict(id=72, image_id=0, category_id=26, bbox=[10, 2, 4, 3],
                         area=9, iscrowd=0),
                ]
            (cls.root / f"instancesonly_{split}_{suffix}.json").write_text(json.dumps(data))
            cls.datasets[split] = ACDCDetection(cls.root, split)

    def test_preserves_original_metadata_and_crowds(self):
        for split in ("train", "val"):
            with self.subTest(split=split):
                dataset = self.datasets[split]
                obj = dataset.records[0]["objects"][0]
                self.assertEqual(obj, dict(id=71, category_id=24, name="person",
                                          bbox=[1, 2, 8, 6], area=31, iscrowd=1))
                self.assertEqual(dataset.records[0]["objects"][1]["iscrowd"], 0)
                self.assertEqual(dataset.skipped_boxes, 0)
                self.assertTrue(dataset.has_annotations)

    def test_unlabeled_test_differs_from_labeled_empty_image(self):
        test = self.datasets["test"]
        self.assertEqual(len(test), 2000)
        self.assertFalse(test.has_annotations)
        self.assertTrue(all(not r["has_annotations"] and r["objects"] == []
                            for r in test.records))
        empty_labeled = self.datasets["val"].records[1]
        self.assertTrue(empty_labeled["has_annotations"])
        self.assertEqual(empty_labeled["objects"], [])

    def test_getitem_returns_image_and_identifiers_for_each_split(self):
        for split, count in (("train", 1600), ("val", 406), ("test", 2000)):
            with self.subTest(split=split):
                dataset = self.datasets[split]
                self.assertEqual(len(dataset), count)
                image, target = dataset[0]
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (20, 10))
                self.assertEqual(target["image_id"], 0)
                self.assertEqual(target["source_split"], split)
                self.assertEqual(target["has_annotations"], split != "test")


if __name__ == "__main__":
    unittest.main()
