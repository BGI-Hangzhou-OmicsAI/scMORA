"""Validate the self-contained ATAC-to-RNA benchmark outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from load_example import load_counts, split_rows, predict_atac


def validate_self(root: str | Path) -> dict:
    root = Path(root)
    data, output = root / "data", root / "output"
    x = load_counts(data, "atac")
    rows = split_rows(data)
    pred = np.load(output / "predicted_rna.npy", allow_pickle=False)
    observed = np.load(output / "observed_rna.npy", allow_pickle=False)
    with np.load(output / "model.npz", allow_pickle=False) as model:
        replay = predict_atac(x[rows["test"]], model)
    np.testing.assert_allclose(replay, pred, rtol=1e-10, atol=1e-10)
    if pred.shape != observed.shape or not np.isfinite(pred).all():
        raise ValueError("prediction output is not finite or does not match observed RNA shape")
    metrics = json.loads((output / "metrics.json").read_text())
    report = {
        "passed": True,
        "n_test_cells": int(pred.shape[0]),
        "n_target_genes": int(pred.shape[1]),
        "saved_model_replay_verified": True,
        "median_gene_pearson": metrics.get("median_gene_pearson"),
        "median_cell_pearson": metrics.get("median_cell_pearson"),
    }
    (root / "validation").mkdir(exist_ok=True)
    (root / "validation" / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--native-example", type=Path)
    args = parser.parse_args()
    if args.native_example:
        from validate_projected_example import run
        run(args.root, args.native_example)
    else:
        validate_self(args.root)


if __name__ == "__main__":
    main()
