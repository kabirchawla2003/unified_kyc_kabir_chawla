"""Merge the Aadhaar and PAN Roboflow COCO exports.

The output remains valid COCO detection data and adds two fields to every
image record:

    document_class: 0 for Aadhaar, 1 for PAN
    document_class_name: "aadhaar" or "pan"

Only the five field labels required by the assignment are retained.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


SPLITS = ("train", "valid", "test")

FIELD_CATEGORIES = [
    {"id": 1, "name": "sign", "supercategory": "kyc_field"},
    {"id": 2, "name": "name", "supercategory": "kyc_field"},
    {"id": 3, "name": "dob", "supercategory": "kyc_field"},
    {"id": 4, "name": "father name", "supercategory": "kyc_field"},
    {"id": 5, "name": "PII number", "supercategory": "kyc_field"},
]

FIELD_ID_BY_NAME = {category["name"]: category["id"] for category in FIELD_CATEGORIES}

SOURCES = {
    "aadhaar": {
        "document_class": 0,
        "label_map": {
            "AadharNo": "PII number",
            "Name": "name",
            "DOB": "dob",
            "father": "father name",
        },
    },
    "pan": {
        "document_class": 1,
        "label_map": {
            "PAN": "PII number",
            "Name": "name",
            "DOB": "dob",
            "Fname": "father name",
            "Sign": "sign",
        },
    },
}

# Visually confirmed lower-resolution duplicates of train images. Retain the
# train copies and exclude these test copies to prevent evaluation leakage.
EXCLUDED_SOURCE_IMAGES = {
    ("pan", "test", "scan1000211_jpg.rf.0b44e0ab3ca978e078f0c57ca4d95715.jpg"),
    ("pan", "test", "unnamed_jpg.rf.a47c85f6de45da7f3ae274164c3a1f75.jpg"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aadhaar", type=Path, default=Path("aadhar.coco"))
    parser.add_argument("--pan", type=Path, default=Path("pan.coco"))
    parser.add_argument("--output", type=Path, default=Path("unified.coco"))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def valid_bbox(bbox: object, width: int, height: int) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    x, y, box_width, box_height = bbox
    if not all(isinstance(value, (int, float)) for value in bbox):
        return False
    return (
        x >= 0
        and y >= 0
        and box_width > 0
        and box_height > 0
        and x + box_width <= width + 1
        and y + box_height <= height + 1
    )


def merge_split(split: str, source_roots: dict[str, Path], output_root: Path) -> dict:
    output_split = output_root / split
    output_split.mkdir(parents=True, exist_ok=True)

    merged_images: list[dict] = []
    merged_annotations: list[dict] = []
    next_image_id = 0
    next_annotation_id = 1
    skipped_boxes = 0

    for source_name, source_root in source_roots.items():
        source_split = source_root / split
        source_json = source_split / "_annotations.coco.json"
        coco = load_json(source_json)
        source_config = SOURCES[source_name]
        category_name_by_id = {
            int(category["id"]): category["name"] for category in coco["categories"]
        }

        annotations_by_image: dict[int, list[dict]] = {}
        for annotation in coco["annotations"]:
            annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

        for source_image in coco["images"]:
            source_image_id = int(source_image["id"])
            source_filename = source_image["file_name"]
            if (source_name, split, source_filename) in EXCLUDED_SOURCE_IMAGES:
                continue
            source_path = source_split / source_filename
            if not source_path.is_file():
                raise FileNotFoundError(f"Missing image referenced by COCO JSON: {source_path}")

            output_filename = f"{source_name}__{source_filename}"
            shutil.copy2(source_path, output_split / output_filename)

            width = int(source_image["width"])
            height = int(source_image["height"])
            merged_image = dict(source_image)
            merged_image.update(
                {
                    "id": next_image_id,
                    "file_name": output_filename,
                    "document_class": source_config["document_class"],
                    "document_class_name": source_name,
                }
            )
            merged_images.append(merged_image)

            for source_annotation in annotations_by_image.get(source_image_id, []):
                source_label = category_name_by_id[int(source_annotation["category_id"])]
                unified_label = source_config["label_map"].get(source_label)
                if unified_label is None:
                    continue

                bbox = source_annotation.get("bbox")
                if not valid_bbox(bbox, width, height):
                    skipped_boxes += 1
                    continue

                merged_annotation = dict(source_annotation)
                merged_annotation.update(
                    {
                        "id": next_annotation_id,
                        "image_id": next_image_id,
                        "category_id": FIELD_ID_BY_NAME[unified_label],
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": int(source_annotation.get("iscrowd", 0)),
                    }
                )
                merged_annotations.append(merged_annotation)
                next_annotation_id += 1

            next_image_id += 1

    output_coco = {
        "info": {
            "description": "Unified PAN and Aadhaar KYC field detection dataset",
            "document_class_encoding": {"0": "aadhaar", "1": "pan"},
        },
        "licenses": [],
        "document_categories": [
            {"id": 0, "name": "aadhaar"},
            {"id": 1, "name": "pan"},
        ],
        "categories": FIELD_CATEGORIES,
        "images": merged_images,
        "annotations": merged_annotations,
    }

    annotation_path = output_split / "_annotations.coco.json"
    with annotation_path.open("w", encoding="utf-8") as handle:
        json.dump(output_coco, handle, ensure_ascii=False)

    document_counts = Counter(image["document_class_name"] for image in merged_images)
    field_counts = Counter(
        next(category["name"] for category in FIELD_CATEGORIES if category["id"] == annotation["category_id"])
        for annotation in merged_annotations
    )
    return {
        "images": len(merged_images),
        "annotations": len(merged_annotations),
        "documents": dict(sorted(document_counts.items())),
        "fields": dict(sorted(field_counts.items())),
        "skipped_invalid_boxes": skipped_boxes,
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")
        shutil.rmtree(output)

    source_roots = {
        "aadhaar": args.aadhaar.resolve(),
        "pan": args.pan.resolve(),
    }
    for source_root in source_roots.values():
        if not source_root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {source_root}")

    summary = {
        split: merge_split(split, source_roots, output)
        for split in SPLITS
    }
    with (output / "merge_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
