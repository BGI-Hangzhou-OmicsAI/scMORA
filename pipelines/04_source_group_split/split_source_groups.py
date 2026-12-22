"""Validate source-group splits and optionally export split manifests.

A split group is the smallest unit that must remain together to prevent source
or donor leakage. The input is the public ``source_tables/library_manifest.tsv``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def validate_manifest(manifest: str | Path) -> pd.DataFrame:
    table = pd.read_csv(manifest, sep="\t", dtype=str, keep_default_na=False)
    required = {"dataset_id", "split", "split_group_id"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"manifest is missing required columns: {sorted(missing)}")
    if table.dataset_id.duplicated().any():
        raise ValueError("dataset_id must be unique")
    if table.split_group_id.eq("").any():
        raise ValueError("split_group_id cannot be empty")
    group_splits = table.groupby("split_group_id").split.nunique()
    leaking = group_splits[group_splits > 1]
    if len(leaking):
        raise ValueError(f"split groups occur in multiple partitions: {leaking.index.tolist()[:10]}")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    table = validate_manifest(args.manifest)
    counts = table.groupby("split", dropna=False).agg(libraries=("dataset_id", "size"), groups=("split_group_id", "nunique"))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for split, chunk in table.groupby("split", dropna=False):
            chunk.to_csv(args.output_dir / f"{split}.tsv", sep="\t", index=False)
    print(counts.to_string())


if __name__ == "__main__":
    main()
