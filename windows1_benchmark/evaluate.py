"""Evaluate document classification and field detection from one forward pass."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from kyc_dataset import build_dataloaders
from metrics import match_detections, summarize_classification, summarize_detection
from model import UnifiedKYCModel
from preprocessing import PreprocessConfig


def move_targets(targets: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    return [
        {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in target.items()}
        for target in targets
    ]


@torch.inference_mode()
def evaluate_loader(
    model: UnifiedKYCModel,
    loader,
    device: torch.device,
    *,
    score_threshold: float,
    iou_threshold: float,
    max_batches: int | None = None,
    field_names: dict[int, str] | None = None,
) -> dict:
    model.eval()
    field_names = field_names or {1: "sign", 2: "name", 3: "dob", 4: "father name", 5: "PII number"}
    classification_confusion: Counter = Counter()
    detection_counts: Counter = Counter()
    images_seen = 0
    for batch_index, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = [image.to(device) for image in images]
        device_targets = move_targets(targets, device)
        predictions = model(images)
        for prediction, target in zip(predictions, device_targets):
            actual = int(target["document_class"])
            predicted = int(prediction["document_prediction"])
            if actual == 1 and predicted == 1:
                classification_confusion["tp"] += 1
            elif actual == 0 and predicted == 0:
                classification_confusion["tn"] += 1
            elif actual == 0 and predicted == 1:
                classification_confusion["fp"] += 1
            else:
                classification_confusion["fn"] += 1
            detection_counts.update(
                match_detections(
                    prediction,
                    target,
                    score_threshold=score_threshold,
                    iou_threshold=iou_threshold,
                    field_names=field_names,
                )
            )
            images_seen += 1
    return {
        "images": images_seen,
        "classification": summarize_classification(classification_confusion),
        "detection": summarize_detection(detection_counts, field_names),
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
    }


def build_model_from_config(config: dict, pretrained: bool) -> UnifiedKYCModel:
    return UnifiedKYCModel(
        pretrained_backbone=pretrained,
        num_document_classes=int(config["model"]["num_document_classes"]),
        num_field_classes=int(config["model"]["num_field_classes"]),
        classification_loss_weight=float(config["model"]["classification_loss_weight"]),
        min_size=int(config["data"]["min_size"]),
        max_size=int(config["data"]["max_size"]),
        score_thresh=float(config["evaluation"]["score_threshold"]),
    )


def build_loaders_from_config(config: dict, workspace: Path) -> dict:
    data = config["data"]
    raw_map = config["model"].get("field_id_map")
    field_id_map = {int(old): int(new) for old, new in raw_map.items()} if raw_map else None
    return build_dataloaders(
        workspace / config["dataset_root"],
        train_batch_size=int(data["train_batch_size"]),
        eval_batch_size=int(data["eval_batch_size"]),
        num_workers=int(data["num_workers"]),
        seed=int(config["seed"]),
        balance_document_classes=bool(data["balance_document_classes"]),
        preprocess_config=PreprocessConfig(
            min_size=int(data["min_size"]), max_size=int(data["max_size"]), stride=int(data["stride"])
        ),
        model_handles_preprocessing=True,
        field_id_map=field_id_map,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("train_config.json"))
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--score-threshold", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    workspace = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model_from_config(config, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    loaders = build_loaders_from_config(config, workspace)
    score_threshold = (
        float(args.score_threshold)
        if args.score_threshold is not None
        else float(config["evaluation"]["score_threshold"])
    )
    result = evaluate_loader(
        model,
        loaders[args.split],
        device,
        score_threshold=score_threshold,
        iou_threshold=float(config["evaluation"]["iou_threshold"]),
        max_batches=args.max_batches,
        field_names={int(key): value for key, value in config["model"].get("field_names", {}).items()} or None,
    )
    result.update({"split": args.split, "device": str(device), "checkpoint": str(args.checkpoint.resolve())})
    rendered = json.dumps(result, indent=2)
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
