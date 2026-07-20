"""Resume the selected Unified KYC model on GPU with validation early stopping."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "windows1_benchmark"
sys.path.insert(0, str(BENCHMARK))

from benchmark import loaders  # noqa: E402
from evaluate import evaluate_loader, move_targets  # noqa: E402
from models import UnifiedBenchmarkModel  # noqa: E402
from resource_monitor import ResourceMonitor  # noqa: E402

FIELDS = {2: "name", 3: "dob", 4: "father name", 5: "PII number"}


def deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def evaluate(model, loader, device, config):
    return evaluate_loader(
        model, loader, device,
        score_threshold=float(config["score_threshold"]),
        iou_threshold=float(config["iou_threshold"]),
        field_names=FIELDS,
    )


def score(metrics: dict) -> tuple[float, float]:
    return (
        float(metrics["detection"]["micro"]["f1"]),
        float(metrics["classification"]["f1"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "89_fasterrcnn_convnext_tiny_focal.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "final_gpu_resume")
    parser.add_argument("--start-epoch", type=int, default=3)
    parser.add_argument("--max-total-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Install the CUDA PyTorch build first.")
    device = torch.device("cuda:0")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    deterministic(int(config["seed"]))
    loss_config = next(item for item in config["loss_variants"] if item["name"] == "focal")
    model = UnifiedBenchmarkModel(
        checkpoint["detector"], checkpoint["backbone"], False,
        int(config["min_size"]), int(config["max_size"]),
        float(config["score_threshold"]), loss_config,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    data = loaders(config, ROOT)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=float(config["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=1, min_lr=1e-6)

    baseline = evaluate(model, data["valid"], device, config)
    best_score = score(baseline)
    best_epoch = args.start_epoch
    best_path = output / "best.pt"
    torch.save({**checkpoint, "resume_epoch": best_epoch, "validation": baseline}, best_path)
    history = [{"epoch": best_epoch, "source": "input_checkpoint", "validation": baseline}]
    print("BASELINE", json.dumps(history[-1]), flush=True)

    stale = 0
    started = time.perf_counter()
    with ResourceMonitor(interval=0.25) as monitor:
        for epoch in range(args.start_epoch + 1, args.max_total_epochs + 1):
            data["train"].dataset.set_epoch(epoch - 1)
            model.train()
            losses = []
            for images, targets in data["train"]:
                images = [image.to(device, non_blocking=True) for image in images]
                targets = move_targets(targets, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = model(images, targets)["loss_total"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))

            validation = evaluate(model, data["valid"], device, config)
            current_score = score(validation)
            scheduler.step(current_score[0])
            record = {
                "epoch": epoch,
                "train_loss": sum(losses) / len(losses),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "validation": validation,
            }
            history.append(record)
            print("EPOCH", json.dumps(record), flush=True)
            if current_score > best_score:
                best_score, best_epoch, stale = current_score, epoch, 0
                torch.save({
                    "model": model.state_dict(), "config": config,
                    "detector": checkpoint["detector"], "backbone": checkpoint["backbone"],
                    "resume_epoch": epoch, "validation": validation,
                }, best_path)
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"EARLY_STOP epoch={epoch} best_epoch={best_epoch}", flush=True)
                    break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    test = evaluate(model, data["test"], device, config)
    result = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "start_epoch": args.start_epoch,
        "maximum_total_epochs": args.max_total_epochs,
        "patience": args.patience,
        "resume_learning_rate": args.learning_rate,
        "best_epoch": best_epoch,
        "baseline_validation_score": score(baseline),
        "best_validation_score": best_score,
        "improved_over_input": best_epoch != args.start_epoch,
        "history": history,
        "test": test,
        "training_seconds": time.perf_counter() - started,
        "resources": monitor.summary(),
        "checkpoint": str(best_path),
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("FINAL", json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
