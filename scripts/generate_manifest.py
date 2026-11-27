"""Generate programmatic experiment manifests from a YAML config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.utils.manifest import generate_experiment_manifest, save_experiment_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate INDIC-MT experiment manifest.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml", help="Path to YAML config.")
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_path = save_experiment_manifest(cfg, args.output)
    manifest = generate_experiment_manifest(cfg)
    print(
        f"Saved manifest for '{cfg.name}' to {out_path}: "
        f"{manifest['num_training_runs']} training runs, "
        f"{manifest['num_evaluation_runs']} evaluation runs."
    )


if __name__ == "__main__":
    main()
