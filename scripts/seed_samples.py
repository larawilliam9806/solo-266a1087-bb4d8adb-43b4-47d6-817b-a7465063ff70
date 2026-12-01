"""Generate local sample checkpoints (4-rank layout) under the data root.

Usage:
    python -m scripts.seed_samples [ROOT] [--rows 1000] [--cols 6] [--steps 10,11]

Creates two complete steps by default so the "two newest selectable steps"
rule is immediately visible.  Adding a third step demonstrates reaping of
the oldest one.
"""

from __future__ import annotations

import argparse
import os
import sys

from app.manager import CheckpointManager
from app.converter import SOURCE_RANKS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed sample 4-rank checkpoints")
    parser.add_argument("root", nargs="?", default=os.path.join(os.getcwd(), "data"))
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--steps", default="10,11", help="comma-separated step numbers")
    parser.add_argument("--shards", type=int, default=SOURCE_RANKS)
    args = parser.parse_args(argv)

    manager = CheckpointManager(args.root)
    for i, step in enumerate(int(s) for s in args.steps.split(",") if s.strip()):
        # Deliberately non-divisible row counts exercise remainder handling.
        total_rows = args.rows + i * 7
        manifest = manager.save_checkpoint(
            step=step,
            total_rows=total_rows,
            n_cols=args.cols,
            n_shards=args.shards,
            seed=1000 + step,
        )
        print(
            f"saved step {step}: {manifest['total_rows']} rows, "
            f"{manifest['n_shards']} shards, {manifest['n_cols']} cols -> {args.root}"
        )
    print("selectable steps now:", manager.selectable_steps())
    return 0


if __name__ == "__main__":
    sys.exit(main())
