"""Create a reproducible COCO variant that oversamples 50 difficult train images.

Selection is split-balanced (25 Aadhaar, 25 PAN) and restricted to images with
all document-relevant, non-sign fields annotated.  Validation and test are
copied unchanged.  Each selected image receives three deterministic variants
with bounding boxes transformed alongside geometric augmentation.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from analyze_dataset import blur_score
from preprocessing import coco_xywh_to_xyxy, rotate_image_and_boxes


REQUIRED = {"aadhaar": {"name", "dob", "PII number"}, "pan": {"name", "dob", "father name", "PII number"}}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("unified.coco"))
    parser.add_argument("--output", type=Path, default=Path("unified_aug50.coco"))
    parser.add_argument("--report", type=Path, default=Path("analysis/augmentation_worst_50.json"))
    parser.add_argument("--per-document", type=int, default=25)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def percentile_ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, len(values)) if len(values) > 1 else 0.5
    return ranks


def score_candidates(source: Path, coco: dict) -> list[dict]:
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[int(annotation["image_id"])].append(annotation)

    records = []
    for item in coco["images"]:
        annotations = [a for a in by_image[int(item["id"])] if categories[int(a["category_id"])] != "sign"]
        present = {categories[int(a["category_id"])] for a in annotations}
        document = item["document_class_name"]
        if not REQUIRED[document].issubset(present):
            continue
        path = source / "train" / item["file_name"]
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            gray = np.asarray(image.convert("L"), dtype=np.float32)
            width, height = image.size
        relative_heights = [float(a["bbox"][3]) / height for a in annotations]
        records.append(
            {
                "image": item,
                "annotations": annotations,
                "brightness": float(gray.mean()),
                "contrast": float(gray.std()),
                "blur": blur_score(gray),
                "min_dimension": float(min(width, height)),
                "min_box_relative_height": min(relative_heights),
            }
        )

    for document in ("aadhaar", "pan"):
        subset = [record for record in records if record["image"]["document_class_name"] == document]
        metrics = {
            "blur": percentile_ranks([r["blur"] for r in subset]),
            "contrast": percentile_ranks([r["contrast"] for r in subset]),
            "min_dimension": percentile_ranks([r["min_dimension"] for r in subset]),
            "box_height": percentile_ranks([r["min_box_relative_height"] for r in subset]),
            "brightness_extreme": percentile_ranks([abs(r["brightness"] - 128.0) for r in subset]),
        }
        for index, record in enumerate(subset):
            # Higher means more difficult. Tiny fields receive the largest weight.
            record["difficulty_score"] = float(
                0.30 * (1.0 - metrics["box_height"][index])
                + 0.20 * (1.0 - metrics["blur"][index])
                + 0.15 * (1.0 - metrics["contrast"][index])
                + 0.15 * (1.0 - metrics["min_dimension"][index])
                + 0.20 * metrics["brightness_extreme"][index]
            )
    return records


def augment(image: Image.Image, boxes: np.ndarray, variant: int, rng: random.Random) -> tuple[Image.Image, np.ndarray, np.ndarray, dict]:
    image = image.convert("RGB")
    keep = np.ones(len(boxes), dtype=bool)
    details: dict[str, float | int | str] = {"variant": variant}
    if variant == 0:
        angle = rng.uniform(-6.0, 6.0)
        image, boxes, keep = rotate_image_and_boxes(image, boxes, angle)
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.78, 1.18))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.82, 1.25))
        details.update({"operation": "rotation_brightness_contrast", "angle": angle})
    elif variant == 1:
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.72, 1.12))
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.0)))
        buffer = io.BytesIO()
        quality = rng.randint(48, 72)
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")
        details.update({"operation": "contrast_blur_jpeg", "jpeg_quality": quality})
    else:
        angle = rng.uniform(-3.0, 3.0)
        image, boxes, keep = rotate_image_and_boxes(image, boxes, angle)
        if rng.random() < 0.65:
            image = ImageOps.grayscale(image).convert("RGB")
            mode = "grayscale"
        else:
            mode = "color"
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.88, 1.12))
        details.update({"operation": "mild_rotation_capture_mode", "angle": angle, "mode": mode})
    return image, boxes, keep, details


def main() -> None:
    args = parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    train = json.loads((source / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    candidates = score_candidates(source, train)
    selected = []
    for document in ("aadhaar", "pan"):
        subset = [r for r in candidates if r["image"]["document_class_name"] == document]
        selected.extend(sorted(subset, key=lambda r: (-r["difficulty_score"], r["image"]["file_name"]))[: args.per_document])

    output.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        (output / split).mkdir()
        for path in (source / split).iterdir():
            if path.name != "_annotations.coco.json":
                link_or_copy(path, output / split / path.name)
        if split != "train":
            shutil.copy2(source / split / "_annotations.coco.json", output / split / "_annotations.coco.json")

    next_image_id = max(int(item["id"]) for item in train["images"]) + 1
    next_annotation_id = max(int(item["id"]) for item in train["annotations"]) + 1
    report_items = []
    for selected_index, record in enumerate(selected):
        image_record = record["image"]
        with Image.open(source / "train" / image_record["file_name"]) as opened:
            original = opened.convert("RGB")
        annotations = record["annotations"]
        boxes = coco_xywh_to_xyxy([a["bbox"] for a in annotations])
        for variant in range(args.variants):
            rng = random.Random(args.seed + selected_index * 100 + variant)
            augmented, transformed, keep, details = augment(original, boxes.copy(), variant, rng)
            stem = Path(image_record["file_name"]).stem
            file_name = f"{stem}__hardaug{variant + 1}.jpg"
            augmented.save(output / "train" / file_name, format="JPEG", quality=92)
            new_image = dict(image_record)
            new_image.update({"id": next_image_id, "file_name": file_name, "width": augmented.width, "height": augmented.height})
            new_image["augmentation"] = {"source_image_id": int(image_record["id"]), **details}
            train["images"].append(new_image)
            retained_annotations = [annotation for annotation, retained in zip(annotations, keep) if retained]
            for annotation, box in zip(retained_annotations, transformed):
                x1, y1, x2, y2 = map(float, box)
                new_annotation = dict(annotation)
                new_annotation.update(
                    {
                        "id": next_annotation_id,
                        "image_id": next_image_id,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                    }
                )
                train["annotations"].append(new_annotation)
                next_annotation_id += 1
            next_image_id += 1
        report_items.append(
            {
                "document": image_record["document_class_name"],
                "file_name": image_record["file_name"],
                "difficulty_score": record["difficulty_score"],
                "brightness": record["brightness"],
                "contrast": record["contrast"],
                "blur_score": record["blur"],
                "min_dimension": record["min_dimension"],
                "min_box_relative_height": record["min_box_relative_height"],
            }
        )

    train["info"]["augmentation"] = {
        "method": "worst-50 quality-ranked, annotation-complete, document-balanced",
        "seed": args.seed,
        "selected_originals": len(selected),
        "variants_per_original": args.variants,
    }
    (output / "train" / "_annotations.coco.json").write_text(json.dumps(train), encoding="utf-8")
    args.report.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.report.resolve().write_text(
        json.dumps(
            {
                "source": str(source),
                "output": str(output),
                "seed": args.seed,
                "selected": len(selected),
                "variants_per_image": args.variants,
                "added_images": len(selected) * args.variants,
                "selection": report_items,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"selected": len(selected), "added_images": len(selected) * args.variants, "train_images": len(train["images"]), "train_annotations": len(train["annotations"])}, indent=2))


if __name__ == "__main__":
    main()
