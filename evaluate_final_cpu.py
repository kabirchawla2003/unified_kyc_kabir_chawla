"""Reproducible CPU-only evaluation of the final Unified KYC checkpoint."""

from __future__ import annotations

import json
import os
import sys
import time
import argparse
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "windows1_benchmark"
sys.path.insert(0, str(BENCHMARK))

from benchmark import loaders  # noqa: E402
from evaluate import evaluate_loader  # noqa: E402
from models import UnifiedBenchmarkModel  # noqa: E402
from resource_monitor import ResourceMonitor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "89_fasterrcnn_convnext_tiny_focal.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "final_cpu_test_metrics.json")
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    output_path = args.output.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    loss_config = next(item for item in config["loss_variants"] if item["name"] == "focal")
    device = torch.device("cpu")
    model = UnifiedBenchmarkModel(
        checkpoint["detector"], checkpoint["backbone"], False,
        config["min_size"], config["max_size"], config["score_threshold"], loss_config,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())

    data = loaders(config, ROOT)
    latencies = []
    with ResourceMonitor(interval=0.1) as monitor:
        started = time.perf_counter()
        result = evaluate_loader(
            model, data["test"], device,
            score_threshold=config["score_threshold"],
            iou_threshold=config["iou_threshold"],
            field_names={2: "name", 3: "dob", 4: "father name", 5: "PII number"},
        )
        evaluation_seconds = time.perf_counter() - started
        with torch.inference_mode():
            for images, _ in data["test"]:
                tick = time.perf_counter()
                model([image.to(device) for image in images])
                latencies.append(time.perf_counter() - tick)

    result.update({
        "checkpoint": str(checkpoint_path),
        "runtime_device": "cpu",
        "cuda_visible": False,
        "torch_cuda_available_after_mask": torch.cuda.is_available(),
        "evaluation_seconds": evaluation_seconds,
        "mean_model_latency_ms": 1000.0 * sum(latencies) / len(latencies),
        "images_per_second": len(latencies) / sum(latencies),
        "resources": monitor.summary(),
        "ocr_included_in_metrics": False,
        "note": "Sign is excluded because its source annotations are incomplete; OCR is post-processing and timed separately.",
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
