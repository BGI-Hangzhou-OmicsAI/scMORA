"""Run the scMORA four-threshold and 5-MAD count-QC rule on one library.

The command is intentionally small and does not alter source matrices.  It
writes a per-cell TSV with QC flags and a JSON summary containing the two MAD
rules.  Add ``--scrublet`` to append the optional Scrublet v0.2.3 annotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qc_core import apply_count_qc, cell_count_metrics, run_scrublet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rna", type=Path, required=True, help="RNA cell-by-feature scipy sparse .npz")
    parser.add_argument("--atac", type=Path, required=True, help="native ATAC cell-by-feature scipy sparse .npz")
    parser.add_argument("--output", type=Path, required=True, help="per-cell QC TSV")
    parser.add_argument("--summary", type=Path, help="JSON summary, default next to --output")
    parser.add_argument("--scrublet", action="store_true", help="append Scrublet v0.2.3 annotations")
    args = parser.parse_args()

    from scipy import sparse

    rna = sparse.load_npz(args.rna).tocsr()
    atac = sparse.load_npz(args.atac).tocsr()
    metrics = cell_count_metrics(rna, atac)
    checked, rules = apply_count_qc(metrics)
    if args.scrublet:
        scrublet = run_scrublet(rna)
        if len(scrublet) != len(checked):
            raise ValueError("Scrublet returned a different number of cells")
        checked = checked.join(scrublet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checked.to_csv(args.output, sep="\t", index=False)
    summary = {
        "cells": len(checked),
        "count_qc_pass": int(checked["count_qc_pass"].sum()),
        "high_rna_counts": int(checked["high_rna_counts"].sum()),
        "high_atac_counts": int(checked["high_atac_counts"].sum()),
        "mad_rules": {key: value.__dict__ for key, value in rules.items()},
    }
    if args.scrublet:
        summary.update({
            "doublet_positive": int((checked.predicted_doublet == 1).sum()),
            "doublet_assessed": int(checked.doublet_assessed.sum()),
            "keep_if_excluding_doublets": int(checked.keep_if_excluding_doublets.sum()),
        })
    summary_path = args.summary or args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
