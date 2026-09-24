"""
Create RE2 and combined validation/test splits (expansion protocol).

Does NOT modify RE1's existing validation_ids.txt / test_ids.txt / validation_folds.json.
Run after all RE2 systems are downloaded locally.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.load_cases import RE2_SYSTEMS, discover_cases
from src.preprocessing.splits import (
    create_combined_splits,
    create_re2_splits,
    load_combined_split_ids,
    load_re2_split_ids,
    load_split_ids,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create RE2 + combined splits")
    parser.add_argument("--data-root", default="data/RE2")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    splits_dir = Path(args.splits_dir)

    cases = discover_cases(data_root, systems=RE2_SYSTEMS)
    print(f"[create] RE2 cases discovered: {len(cases)} (expected 270)")

    re2_manifest = create_re2_splits(
        data_root=data_root,
        splits_dir=splits_dir,
        force=args.force,
    )
    combined_manifest = create_combined_splits(
        splits_dir=splits_dir,
        force=args.force,
    )

    re1_val, re1_test = load_split_ids(splits_dir)
    re2_val, re2_test = load_re2_split_ids(splits_dir)
    comb_val, comb_test = load_combined_split_ids(splits_dir)

    print("\n=== Split summary ===")
    print(f"RE1 validation (frozen): {len(re1_val)}")
    print(f"RE1 test (frozen):         {len(re1_test)}")
    print(f"RE2 validation:            {len(re2_val)}")
    print(f"RE2 test:                  {len(re2_test)}")
    print(f"Combined validation:       {len(comb_val)}")
    print(f"Combined test (locked):    {len(comb_test)}")
    print(f"\nRE2 manifest:      {splits_dir / 're2_split_manifest.json'}")
    print(f"Combined manifest: {splits_dir / 'combined_split_manifest.json'}")


if __name__ == "__main__":
    main()
