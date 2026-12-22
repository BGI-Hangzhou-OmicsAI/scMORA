"""Download the fixed GSM8392674 benchmark snapshot from a public release."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DEFAULT_FILES = [
    "metadata.json", "cells.tsv.gz", "cell_ids.npy", "atac_features.tsv.gz",
    "rna_features.tsv.gz", "train_rows.npy", "validation_rows.npy", "test_rows.npy",
    "atac/data.npy", "atac/indices.npy", "atac/indptr.npy", "atac/shape.npy",
    "rna/data.npy", "rna/indices.npy", "rna/indptr.npy", "rna/shape.npy",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Hugging Face dataset repository")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--prefix", default="", help="Repository directory prefix for the benchmark asset")
    parser.add_argument("--file", action="append", dest="files", help="Benchmark-relative path, repeated for a selected subset")
    args = parser.parse_args()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first") from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for relative_name in args.files or DEFAULT_FILES:
        relative = Path(relative_name)
        repository_name = Path(args.prefix, relative).as_posix() if args.prefix else relative.as_posix()
        downloaded = Path(hf_hub_download(
            args.repo_id, repository_name, repo_type="dataset", revision=args.revision,
        ))
        destination = args.output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, destination)
        print(destination)


if __name__ == "__main__":
    main()
