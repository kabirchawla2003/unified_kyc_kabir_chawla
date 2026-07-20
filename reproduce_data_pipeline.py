"""Run the complete deterministic Unified KYC data preparation pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("pipeline_config.json"))
    return parser.parse_args()


def run(command: list[str], workspace: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=workspace, check=True)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    workspace = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    python = sys.executable

    run(
        [
            python,
            "data_clean.py",
            "--aadhaar", config["sources"]["aadhaar"],
            "--pan", config["sources"]["pan"],
            "--output", config["output_dataset"],
            "--overwrite",
        ],
        workspace,
    )
    run(
        [
            python,
            "analyze_dataset.py",
            "--dataset", config["output_dataset"],
            "--output", config["analysis_output"],
            "--seed", str(config["seed"]),
        ],
        workspace,
    )
    run([python, "verify_dataset.py", "--config", str(config_path)], workspace)


if __name__ == "__main__":
    main()
