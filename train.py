"""Reproduce the final Unified KYC training run on a CUDA GPU.

Stage 1 trains benchmark rank 89 for three epochs. Stage 2 reloads that
checkpoint, fine-tunes through at most ten total epochs, and retains the
checkpoint with the highest validation field-detection F1.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    print("RUN", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-initial", action="store_true", help="Resume from --checkpoint instead of training epochs 1-3")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-total-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--resume-learning-rate", type=float, default=3e-5)
    args = parser.parse_args()

    if args.skip_initial:
        if args.checkpoint is None:
            parser.error("--skip-initial requires --checkpoint")
        checkpoint = args.checkpoint.resolve()
    else:
        run([
            sys.executable, str(ROOT / "windows1_benchmark" / "benchmark.py"),
            "--config", "final_experiment.json",
            "--only-rank", "89",
            "--device", "cuda",
            "--output-dir", "initial_training",
        ])
        checkpoint = ROOT / "windows1_benchmark" / "initial_training" / "89_fasterrcnn_convnext_tiny_focal.pt"

    run([
        sys.executable, str(ROOT / "resume_final_gpu.py"),
        "--checkpoint", str(checkpoint),
        "--output", str(ROOT / "artifacts" / "final_gpu_resume"),
        "--start-epoch", "3",
        "--max-total-epochs", str(args.max_total_epochs),
        "--patience", str(args.patience),
        "--learning-rate", str(args.resume_learning_rate),
    ])


if __name__ == "__main__":
    main()
