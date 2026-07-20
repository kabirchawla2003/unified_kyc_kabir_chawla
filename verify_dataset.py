"""Verify unified COCO integrity and write a SHA-256 reproducibility manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


SPLITS = ("train", "valid", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("pipeline_config.json"))
    parser.add_argument("--manifest", type=Path, default=Path("reproducibility_manifest.sha256"))
    return parser.parse_args()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_split(root: Path, split: str, expected: dict, field_names: set[str]) -> tuple[int, int]:
    split_root = root / split
    annotation_path = split_root / "_annotations.coco.json"
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    assert set(categories.values()) == field_names, f"Unexpected field classes in {split}"

    image_ids = [int(item["id"]) for item in coco["images"]]
    annotation_ids = [int(item["id"]) for item in coco["annotations"]]
    assert len(image_ids) == len(set(image_ids)), f"Duplicate image IDs in {split}"
    assert len(annotation_ids) == len(set(annotation_ids)), f"Duplicate annotation IDs in {split}"
    image_id_set = set(image_ids)

    document_counts = Counter(item["document_class_name"] for item in coco["images"])
    for image in coco["images"]:
        expected_name = "aadhaar" if int(image["document_class"]) == 0 else "pan"
        assert image["document_class_name"] == expected_name, f"Bad document label: {image['file_name']}"
        assert (split_root / image["file_name"]).is_file(), f"Missing image: {image['file_name']}"

    image_by_id = {int(item["id"]): item for item in coco["images"]}
    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        assert image_id in image_id_set, f"Dangling image_id {image_id} in {split}"
        assert int(annotation["category_id"]) in categories, f"Unknown category in {split}"
        x, y, width, height = map(float, annotation["bbox"])
        image = image_by_id[image_id]
        assert x >= 0 and y >= 0 and width > 0 and height > 0, f"Invalid box in {split}"
        assert x + width <= int(image["width"]) + 1, f"Box exceeds width in {split}"
        assert y + height <= int(image["height"]) + 1, f"Box exceeds height in {split}"

    actual = {
        "images": len(coco["images"]),
        "annotations": len(coco["annotations"]),
        "aadhaar": document_counts["aadhaar"],
        "pan": document_counts["pan"],
    }
    assert actual == expected, f"Count mismatch in {split}: expected {expected}, got {actual}"
    return actual["images"], actual["annotations"]


def write_manifest(workspace: Path, paths: list[Path], manifest_path: Path) -> None:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(item for item in path.rglob("*") if item.is_file())
        elif path.is_file():
            files.append(path)
    unique_files = sorted(set(files), key=lambda item: item.relative_to(workspace).as_posix())
    lines = [f"{file_hash(path)}  {path.relative_to(workspace).as_posix()}" for path in unique_files]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    workspace = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_root = workspace / config["output_dataset"]
    analysis_root = workspace / config["analysis_output"]
    expected = config["expected"]
    field_names = set(config["field_classes"].values())

    total_images = 0
    total_annotations = 0
    for split in SPLITS:
        images, annotations = verify_split(dataset_root, split, expected[split], field_names)
        total_images += images
        total_annotations += annotations
    assert total_images == expected["total_images"]
    assert total_annotations == expected["total_annotations"]

    duplicate_report = json.loads((analysis_root / "duplicate_candidates.json").read_text(encoding="utf-8"))
    duplicate_pairs = len(duplicate_report["exact_cross_split_groups"]) + len(
        duplicate_report["near_cross_split_pairs_dhash_distance_lte_4"]
    )
    assert duplicate_pairs == expected["cross_split_duplicate_pairs"]

    manifest_path = (workspace / args.manifest).resolve()
    write_manifest(
        workspace,
        [
            dataset_root,
            analysis_root,
            workspace / "data_clean.py",
            workspace / "analyze_dataset.py",
            workspace / "preprocessing.py",
            config_path,
            workspace / "requirements-data.txt",
        ] + [workspace / path for path in config.get("manifest_extra_paths", [])],
        manifest_path,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "images": total_images,
                "annotations": total_annotations,
                "cross_split_duplicates": duplicate_pairs,
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
