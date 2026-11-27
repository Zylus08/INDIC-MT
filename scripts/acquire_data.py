"""CLI script to acquire FLORES-200 and Samanantar datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.acquire import acquire_flores200, acquire_samanantar, verify_flores_integrity
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire Samanantar and FLORES-200 datasets.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument(
        "--pool-multiplier",
        type=float,
        default=1.5,
        help="Raw Samanantar rows to fetch as a multiple of sample_size before filtering.",
    )
    parser.add_argument("--skip-samanantar", action="store_true")
    parser.add_argument("--skip-flores", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg.data.raw_dir)

    if not args.skip_flores:
        flores_dir = raw_dir / "flores200"
        print(f"Acquiring FLORES-200 into {flores_dir}...")
        acquire_flores200(
            output_dir=flores_dir,
            url=cfg.data.flores_url,
            languages=tuple(cfg.data.languages),
        )
        verify_flores_integrity(flores_dir, languages=tuple(cfg.data.languages))
        print("FLORES-200 acquired and verified.")

    if not args.skip_samanantar:
        sam_dir = raw_dir / "samanantar"
        max_rows = int(cfg.data.sample_size * args.pool_multiplier)
        for lang in cfg.data.languages:
            print(f"Acquiring Samanantar ({lang}, max_rows={max_rows}) into {sam_dir}...")
            acquire_samanantar(
                lang=lang,
                output_dir=sam_dir,
                max_rows=max_rows,
                revision=cfg.data.samanantar_revision,
            )
        print("Samanantar acquisition complete.")


if __name__ == "__main__":
    main()
