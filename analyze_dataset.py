"""Audit the unified KYC COCO dataset and create compact QA artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SPLITS = ("train", "valid", "test")
COLORS = {
    "sign": "#e41a1c",
    "name": "#377eb8",
    "dob": "#4daf4a",
    "father name": "#984ea3",
    "PII number": "#ff7f00",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("unified.coco"))
    parser.add_argument("--output", type=Path, default=Path("analysis"))
    parser.add_argument("--samples-per-document", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(image: Image.Image, hash_size: int = 8) -> int:
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    differences = pixels[:, 1:] > pixels[:, :-1]
    result = 0
    for bit in differences.ravel():
        result = (result << 1) | int(bit)
    return result


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def blur_score(gray: np.ndarray) -> float:
    # Variance of a discrete Laplacian, implemented without OpenCV.
    center = gray[1:-1, 1:-1] * -4.0
    laplacian = (
        center
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(laplacian)) if laplacian.size else 0.0


def percentile_summary(values: list[float]) -> dict:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(array)),
        "p10": float(np.percentile(array, 10)),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def read_dataset(root: Path) -> tuple[list[dict], list[dict]]:
    records: list[dict] = []
    boxes: list[dict] = []
    for split in SPLITS:
        split_root = root / split
        coco = json.loads((split_root / "_annotations.coco.json").read_text(encoding="utf-8"))
        categories = {int(item["id"]): item["name"] for item in coco["categories"]}
        annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in coco["annotations"]:
            annotations_by_image[int(annotation["image_id"])].append(annotation)

        for image_record in coco["images"]:
            image_id = int(image_record["id"])
            path = split_root / image_record["file_name"]
            with Image.open(path) as source:
                image = source.convert("RGB")
                gray = np.asarray(image.convert("L"), dtype=np.float32)
                width, height = image.size
                image_hash = dhash(image)

            labels = []
            for annotation in annotations_by_image.get(image_id, []):
                x, y, box_width, box_height = map(float, annotation["bbox"])
                label = categories[int(annotation["category_id"])]
                labels.append(label)
                boxes.append(
                    {
                        "split": split,
                        "document_class_name": image_record["document_class_name"],
                        "file_name": image_record["file_name"],
                        "label": label,
                        "relative_width": box_width / width,
                        "relative_height": box_height / height,
                        "relative_area": (box_width * box_height) / (width * height),
                        "aspect_ratio": box_width / box_height,
                    }
                )

            records.append(
                {
                    "split": split,
                    "document_class": int(image_record["document_class"]),
                    "document_class_name": image_record["document_class_name"],
                    "file_name": image_record["file_name"],
                    "path": str(path),
                    "width": width,
                    "height": height,
                    "aspect_ratio": width / height,
                    "brightness": float(np.mean(gray)),
                    "contrast": float(np.std(gray)),
                    "blur_score": blur_score(gray),
                    "box_count": len(labels),
                    "fields_present": sorted(set(labels)),
                    "sha256": sha256(path),
                    "dhash": f"{image_hash:016x}",
                    "dhash_int": image_hash,
                    "annotations": annotations_by_image.get(image_id, []),
                    "category_names": categories,
                }
            )
    return records, boxes


def duplicate_report(records: list[dict], near_threshold: int = 4) -> dict:
    exact_groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        exact_groups[record["sha256"]].append(record)
    exact = [
        [{"split": item["split"], "file_name": item["file_name"]} for item in group]
        for group in exact_groups.values()
        if len(group) > 1 and len({item["split"] for item in group}) > 1
    ]

    near = []
    for index, left in enumerate(records):
        for right in records[index + 1 :]:
            if left["split"] == right["split"] or left["sha256"] == right["sha256"]:
                continue
            distance = hamming(left["dhash_int"], right["dhash_int"])
            if distance <= near_threshold:
                near.append(
                    {
                        "distance": distance,
                        "left": {"split": left["split"], "file_name": left["file_name"]},
                        "right": {"split": right["split"], "file_name": right["file_name"]},
                    }
                )
    near.sort(key=lambda item: item["distance"])
    return {
        "exact_cross_split_groups": exact,
        "near_cross_split_pairs_dhash_distance_lte_4": near,
        "note": "dHash candidates require visual confirmation; similar layouts can create false positives.",
    }


def build_report(records: list[dict], boxes: list[dict], duplicates: dict) -> dict:
    document_counts = Counter((item["split"], item["document_class_name"]) for item in records)
    field_counts = Counter((item["split"], item["label"]) for item in boxes)
    coverage: dict[str, dict[str, dict[str, float]]] = {}
    fields = list(COLORS)
    for split in SPLITS:
        coverage[split] = {}
        for document in ("aadhaar", "pan"):
            subset = [item for item in records if item["split"] == split and item["document_class_name"] == document]
            coverage[split][document] = {
                field: (sum(field in item["fields_present"] for item in subset) / len(subset) if subset else 0.0)
                for field in fields
            }

    box_stats = {}
    for label in fields:
        subset = [item for item in boxes if item["label"] == label]
        box_stats[label] = {
            metric: percentile_summary([item[metric] for item in subset])
            for metric in ("relative_width", "relative_height", "relative_area", "aspect_ratio")
        }

    return {
        "totals": {"images": len(records), "annotations": len(boxes)},
        "documents_by_split": {
            split: {document: document_counts[(split, document)] for document in ("aadhaar", "pan")}
            for split in SPLITS
        },
        "fields_by_split": {
            split: {field: field_counts[(split, field)] for field in fields}
            for split in SPLITS
        },
        "field_presence_rate_per_image": coverage,
        "image_quality": {
            metric: percentile_summary([float(item[metric]) for item in records])
            for metric in ("width", "height", "aspect_ratio", "brightness", "contrast", "blur_score", "box_count")
        },
        "box_statistics": box_stats,
        "duplicate_summary": {
            "exact_cross_split_groups": len(duplicates["exact_cross_split_groups"]),
            "near_cross_split_pairs": len(duplicates["near_cross_split_pairs_dhash_distance_lte_4"]),
        },
        "warnings": ["Only four sign boxes exist, all in train."]
        + (
            ["Near-duplicate dHash results are candidates and need visual review."]
            if duplicates["near_cross_split_pairs_dhash_distance_lte_4"]
            else []
        ),
    }


def write_csv(records: list[dict], output: Path) -> None:
    fields = [
        "split", "document_class", "document_class_name", "file_name", "width", "height",
        "aspect_ratio", "brightness", "contrast", "blur_score", "box_count", "fields_present",
        "sha256", "dhash",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {field: record[field] for field in fields}
            row["fields_present"] = "|".join(record["fields_present"])
            writer.writerow(row)


def draw_sample(record: dict, size: tuple[int, int] = (360, 240)) -> Image.Image:
    with Image.open(record["path"]) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for annotation in record["annotations"]:
        x, y, width, height = annotation["bbox"]
        label = record["category_names"][int(annotation["category_id"])]
        color = COLORS[label]
        draw.rectangle((x, y, x + width, y + height), outline=color, width=max(2, image.width // 300))
        draw.text((x + 2, max(0, y - 12)), label, fill=color, font=ImageFont.load_default())
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(image, ((size[0] - image.width) // 2, 18 + (size[1] - 18 - image.height) // 2))
    ImageDraw.Draw(canvas).text((5, 3), f"{record['document_class_name']} / {record['split']}", fill="black")
    return canvas


def make_contact_sheet(records: list[dict], output: Path, samples_per_document: int, seed: int) -> None:
    randomizer = random.Random(seed)
    selected = []
    for document in ("aadhaar", "pan"):
        candidates = [item for item in records if item["document_class_name"] == document]
        selected.extend(randomizer.sample(candidates, min(samples_per_document, len(candidates))))
    columns = 3
    cell_size = (360, 240)
    rows = math.ceil(len(selected) / columns)
    sheet = Image.new("RGB", (columns * cell_size[0], rows * cell_size[1]), "#dddddd")
    for index, record in enumerate(selected):
        sheet.paste(draw_sample(record, cell_size), ((index % columns) * cell_size[0], (index // columns) * cell_size[1]))
    sheet.save(output, quality=90)


def bar_chart(title: str, labels: list[str], series: list[tuple[str, list[int], str]], output: Path) -> None:
    width, height = 1000, 560
    margin_left, margin_right, margin_top, margin_bottom = 80, 30, 70, 110
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((margin_left, 25), title, fill="black", font=font)
    maximum = max((value for _, values, _ in series for value in values), default=1)
    group_width = chart_width / max(1, len(labels))
    bar_width = group_width * 0.7 / max(1, len(series))
    draw.line((margin_left, margin_top, margin_left, margin_top + chart_height), fill="black", width=2)
    draw.line((margin_left, margin_top + chart_height, width - margin_right, margin_top + chart_height), fill="black", width=2)
    for tick in range(6):
        value = maximum * tick / 5
        y = margin_top + chart_height - chart_height * tick / 5
        draw.line((margin_left - 5, y, width - margin_right, y), fill="#dddddd", width=1)
        draw.text((5, y - 6), f"{value:.0f}", fill="black", font=font)
    for label_index, label in enumerate(labels):
        group_x = margin_left + label_index * group_width
        for series_index, (_, values, color) in enumerate(series):
            value = values[label_index]
            bar_height = chart_height * value / maximum if maximum else 0
            x1 = group_x + group_width * 0.15 + series_index * bar_width
            y1 = margin_top + chart_height - bar_height
            draw.rectangle((x1, y1, x1 + bar_width - 2, margin_top + chart_height), fill=color)
            draw.text((x1, max(margin_top, y1 - 14)), str(value), fill="black", font=font)
        draw.text((group_x + group_width * 0.2, margin_top + chart_height + 15), label, fill="black", font=font)
    legend_x = margin_left
    for name, _, color in series:
        draw.rectangle((legend_x, height - 30, legend_x + 14, height - 16), fill=color)
        draw.text((legend_x + 20, height - 30), name, fill="black", font=font)
        legend_x += 150
    image.save(output)


def make_plots(report: dict, boxes: list[dict], output: Path) -> None:
    bar_chart(
        "Document classes by split",
        list(SPLITS),
        [
            ("aadhaar", [report["documents_by_split"][split]["aadhaar"] for split in SPLITS], "#377eb8"),
            ("pan", [report["documents_by_split"][split]["pan"] for split in SPLITS], "#ff7f00"),
        ],
        output / "document_distribution.png",
    )
    field_totals = Counter(item["label"] for item in boxes)
    labels = list(COLORS)
    bar_chart(
        "Field annotation imbalance",
        labels,
        [("boxes", [field_totals[label] for label in labels], "#4daf4a")],
        output / "field_distribution.png",
    )

    medians = []
    for label in labels:
        values = [item["relative_area"] * 10_000 for item in boxes if item["label"] == label]
        medians.append(int(round(float(np.median(values))))) if values else medians.append(0)
    bar_chart(
        "Median field area (basis points of image area)",
        labels,
        [("median area", medians, "#984ea3")],
        output / "box_relative_area.png",
    )


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    records, boxes = read_dataset(dataset)
    duplicates = duplicate_report(records)
    report = build_report(records, boxes, duplicates)

    (output / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "duplicate_candidates.json").write_text(json.dumps(duplicates, indent=2), encoding="utf-8")
    write_csv(records, output / "image_metrics.csv")
    make_contact_sheet(records, output / "annotation_samples.jpg", args.samples_per_document, args.seed)
    make_plots(report, boxes, output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
