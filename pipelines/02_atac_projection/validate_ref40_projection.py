"""Validate one ref40 sparse projection against its native matrix and map.

Example
-------
``python validate_ref40_projection.py --native native.npz --projected projected.npz \
  --mapping source_to_target.parquet --n-reference 1657194 \
  --liftover-input hg38 --liftover-target hg38``

The optional ``--source-bed`` and ``--reference-bed`` arguments independently
recompute the edge list from half-open intervals.  UCSC liftOver is deliberately
not executed here.  If the metadata says a conversion was used, the report
records the archived conversion and its failure count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ref40_projection import annotate_liftover, validate_edge_table, validate_sparse_mean


def _read_intervals(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".tsv", ".txt", ".bed"}:
        return pd.read_csv(path, sep="\t", comment="#")
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="cells x native-peaks scipy sparse .npz")
    parser.add_argument("--projected", type=Path, required=True, help="cells x reference-intervals scipy sparse .npz")
    parser.add_argument("--mapping", type=Path, required=True, help="audited source-to-reference parquet/TSV")
    parser.add_argument("--n-reference", type=int, required=True)
    parser.add_argument("--source-bed", type=Path)
    parser.add_argument("--reference-bed", type=Path)
    parser.add_argument("--min-overlap", type=float, default=0.40)
    parser.add_argument("--liftover-input", default=None)
    parser.add_argument("--liftover-target", default=None)
    parser.add_argument("--liftover-failed", type=int)
    parser.add_argument("--liftover-entering", type=int)
    parser.add_argument("--upstream-liftover", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from scipy import sparse

    native = sparse.load_npz(args.native).tocsr()
    projected = sparse.load_npz(args.projected).tocsr()
    mapping = pd.read_parquet(args.mapping) if args.mapping.suffix.lower() == ".parquet" else pd.read_csv(args.mapping, sep="\t")
    source = _read_intervals(args.source_bed) if args.source_bed else None
    reference = _read_intervals(args.reference_bed) if args.reference_bed else None
    _, audit = validate_edge_table(
        mapping, source_peaks=native.shape[1], reference_intervals=args.n_reference,
        minimum_reference_overlap=args.min_overlap, source_intervals=source, target_intervals=reference,
    )
    validate_sparse_mean(native, projected, mapping, args.n_reference)
    report = {"mapping": audit.__dict__, "native_shape": list(native.shape), "projected_shape": list(projected.shape)}
    if args.liftover_input or args.liftover_target:
        if not args.liftover_input or not args.liftover_target:
            parser.error("--liftover-input and --liftover-target must be supplied together")
        report["liftover"] = annotate_liftover(
            args.liftover_input, args.liftover_target,
            failed_peaks=args.liftover_failed, entering_peaks=args.liftover_entering,
            upstream=args.upstream_liftover,
        )
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
