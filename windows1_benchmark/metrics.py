"""Classification and IoU-matched field-detection metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch


FIELD_NAMES = {
    1: "sign",
    2: "name",
    3: "dob",
    4: "father name",
    5: "PII number",
}


def safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((len(boxes1), len(boxes2)), dtype=torch.float32)
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0)
    intersection_area = intersection[:, :, 0] * intersection[:, :, 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - intersection_area
    return intersection_area / union.clamp(min=1e-8)


def match_detections(
    prediction: dict[str, torch.Tensor],
    target: dict[str, Any],
    *,
    score_threshold: float,
    iou_threshold: float,
    field_names: dict[int, str] = FIELD_NAMES,
) -> Counter:
    counts: Counter = Counter()
    scores = prediction["scores"].detach().cpu()
    keep = scores >= score_threshold
    predicted_boxes = prediction["boxes"].detach().cpu()[keep]
    predicted_labels = prediction["labels"].detach().cpu()[keep]
    predicted_scores = scores[keep]
    target_boxes = target["boxes"].detach().cpu()
    target_labels = target["labels"].detach().cpu()

    for field_id in field_names:
        pred_mask = predicted_labels == field_id
        truth_mask = target_labels == field_id
        boxes_p = predicted_boxes[pred_mask]
        scores_p = predicted_scores[pred_mask]
        boxes_t = target_boxes[truth_mask]
        matched_truth: set[int] = set()
        order = torch.argsort(scores_p, descending=True)
        for pred_index in order.tolist():
            if len(boxes_t) == 0:
                counts[(field_id, "fp")] += 1
                continue
            ious = box_iou(boxes_p[pred_index : pred_index + 1], boxes_t)[0]
            best_iou, best_truth = torch.max(ious, dim=0)
            truth_index = int(best_truth)
            if float(best_iou) >= iou_threshold and truth_index not in matched_truth:
                counts[(field_id, "tp")] += 1
                matched_truth.add(truth_index)
            else:
                counts[(field_id, "fp")] += 1
        counts[(field_id, "fn")] += len(boxes_t) - len(matched_truth)
    return counts


def summarize_classification(confusion: Counter) -> dict:
    tp = confusion["tp"]
    tn = confusion["tn"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    return {
        "positive_class": "pan",
        "accuracy": safe_divide(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": safe_divide(2 * precision * recall, precision + recall),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def summarize_detection(counts: Counter, field_names: dict[int, str] = FIELD_NAMES) -> dict:
    per_class = {}
    totals = Counter()
    for field_id, field_name in field_names.items():
        tp = counts[(field_id, "tp")]
        fp = counts[(field_id, "fp")]
        fn = counts[(field_id, "fn")]
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        per_class[field_name] = {
            "precision": precision,
            "recall": recall,
            "f1": safe_divide(2 * precision * recall, precision + recall),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": None,
        }
        totals.update({"tp": tp, "fp": fp, "fn": fn})
    precision = safe_divide(totals["tp"], totals["tp"] + totals["fp"])
    recall = safe_divide(totals["tp"], totals["tp"] + totals["fn"])
    return {
        "micro": {
            "precision": precision,
            "recall": recall,
            "f1": safe_divide(2 * precision * recall, precision + recall),
            "tp": totals["tp"],
            "fp": totals["fp"],
            "fn": totals["fn"],
            "tn": None,
        },
        "per_class": per_class,
        "note": "True negatives are not defined for object detection because background regions are unbounded.",
    }
