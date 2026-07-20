"""CPU-only unified KYC inference with optional OCR and visualizations."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

# Must be set before importing torch. The final pipeline intentionally never
# uses CUDA, even when a CUDA build and GPU are available.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from windows1_benchmark.models import UnifiedBenchmarkModel


FIELD_NAMES = {2: "name", 3: "dob", 4: "father name", 5: "PII number"}
DOCUMENT_NAMES = {0: "aadhaar", 1: "pan"}
COLORS = {2: "#377eb8", 3: "#4daf4a", 4: "#984ea3", 5: "#ff7f00"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("final_fasterrcnn_convnext_tiny_epoch8.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_inference"))
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--no-ocr", action="store_true")
    return parser.parse_args()


def collect_inputs(items: list[Path]) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = []
    for item in items:
        if item.is_dir():
            paths.extend(path for path in item.rglob("*") if path.suffix.lower() in extensions)
        elif item.suffix.lower() in extensions:
            paths.append(item)
    return sorted(set(path.resolve() for path in paths))


def load_model(checkpoint_path: Path) -> UnifiedBenchmarkModel:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    loss = next(item for item in config["loss_variants"] if item["name"] == "focal")
    model = UnifiedBenchmarkModel(
        checkpoint["detector"], checkpoint["backbone"], False,
        int(config["min_size"]), int(config["max_size"]),
        float(config["score_threshold"]), loss,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(torch.device("cpu")).eval()
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    return model


def image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.transpose(array, (2, 0, 1)).copy())


def normalize_ocr(label: str, text: str, document: str) -> dict:
    cleaned = " ".join(text.split()).strip()
    result = {"text": cleaned, "format_valid": None}
    if label == "PII number":
        compact = re.sub(r"[^A-Za-z0-9]", "", cleaned).upper()
        if document == "pan":
            result.update({"normalized": compact, "format_valid": bool(re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", compact))})
        else:
            digits = re.sub(r"\D", "", cleaned)
            result.update({"normalized": digits, "format_valid": len(digits) == 12})
    return result


def main() -> None:
    args = parse_args()
    paths = collect_inputs(args.inputs)
    if not paths:
        raise SystemExit("No input images found")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint.resolve())
    reader = None
    if not args.no_ocr:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=True)

    results = []
    for path in paths:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        tensor = image_tensor(image)
        started = time.perf_counter()
        with torch.inference_mode():
            prediction = model([tensor])[0]
        model_seconds = time.perf_counter() - started
        document_id = int(prediction["document_prediction"])
        document = DOCUMENT_NAMES[document_id]
        probabilities = prediction["document_probabilities"].detach().cpu().tolist()
        fields = []
        ocr_started = time.perf_counter()
        for box, label_id, score in zip(prediction["boxes"], prediction["labels"], prediction["scores"]):
            label_id, score = int(label_id), float(score)
            if score < args.score_threshold or label_id not in FIELD_NAMES:
                continue
            coords = [float(value) for value in box.detach().cpu().tolist()]
            x1, y1, x2, y2 = coords
            margin_x, margin_y = max(2, 0.03 * (x2 - x1)), max(2, 0.20 * (y2 - y1))
            crop_box = (max(0, int(x1 - margin_x)), max(0, int(y1 - margin_y)), min(image.width, int(x2 + margin_x)), min(image.height, int(y2 + margin_y)))
            field = {"label": FIELD_NAMES[label_id], "confidence": score, "bbox_xyxy": coords}
            if reader is not None and crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
                crop = np.asarray(image.crop(crop_box))
                texts = reader.readtext(crop, detail=0, paragraph=True)
                field["ocr"] = normalize_ocr(field["label"], " ".join(texts), document)
            fields.append(field)
        ocr_seconds = time.perf_counter() - ocr_started if reader is not None else 0.0

        rendered = image.copy()
        draw = ImageDraw.Draw(rendered)
        font = ImageFont.load_default()
        for field in fields:
            box = tuple(field["bbox_xyxy"])
            label_id = next(key for key, name in FIELD_NAMES.items() if name == field["label"])
            caption = f'{field["label"]} {field["confidence"]:.2f}'
            draw.rectangle(box, outline=COLORS[label_id], width=max(2, image.width // 400))
            draw.text((box[0] + 2, max(0, box[1] - 12)), caption, fill=COLORS[label_id], font=font)
        draw.text((8, 8), f"{document} {max(probabilities):.3f} | CPU", fill="red", font=font)
        visualization = output / f"{path.stem}__prediction.jpg"
        rendered.save(visualization, quality=92)
        result = {
            "input": str(path), "visualization": str(visualization),
            "runtime_device": "cpu", "cuda_visible": False,
            "document": {"class": document, "confidence": max(probabilities), "probabilities": {"aadhaar": probabilities[0], "pan": probabilities[1]}},
            "fields": fields, "timing": {"model_seconds": model_seconds, "ocr_seconds": ocr_seconds, "total_seconds": model_seconds + ocr_seconds},
        }
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    (output / "predictions.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary = {
        "images": len(results), "runtime_device": "cpu",
        "mean_model_latency_ms": 1000 * sum(r["timing"]["model_seconds"] for r in results) / len(results),
        "mean_ocr_latency_ms": 1000 * sum(r["timing"]["ocr_seconds"] for r in results) / len(results),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
