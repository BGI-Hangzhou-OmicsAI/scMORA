"""Refresh the S6 projection table from a validated ref40 manifest.

The renderer is loaded from the public release by default. Pass ``--renderer``
when using a separate figure checkout. This script only reformats an existing
manifest and does not perform coordinate conversion.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ref40_projection import PROJECTION_RULE


def _load_renderer(path: Path):
    spec = importlib.util.spec_from_file_location("scmora_figs6_renderer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Figure S6 renderer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refresh(folder: Path, *, table: Path | None = None, renderer_path: Path | None = None,
            output_prefix: str = "07_resource/scmora_projection_ref40_20261217") -> Path:
    folder = Path(folder)
    default_renderer = Path(__file__).resolve().parents[2] / "figures/supplementary/figs6_render.py"
    renderer = _load_renderer(Path(renderer_path) if renderer_path else default_renderer)
    table = Path(table) if table else Path(renderer.TABLE)
    renderer.TABLE = table
    manifest = folder / "manifest.tsv"
    checks = json.loads((folder / "validation.json").read_text())
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == checks["manifest_sha256"]
    key = "library_accession"

    def read(path):
        return pd.read_csv(path, sep="\t", float_precision="round_trip").set_index(key, verify_integrity=True)

    data = read(manifest)
    old = read(table)
    assert set(data.index) == set(old.index) and len(data) == 1321
    data = data.loc[old.index]
    assert data.projection_rule.eq(PROJECTION_RULE).all()
    for old_name, new_name in [("cells_retained", "cells"), ("native_total_count", "native_total_count"),
                               ("source_peaks", "source_peaks"), ("study_accession", "study_accession"),
                               ("species", "species"), ("projection_liftover", "projection_liftover")]:
        assert old[old_name].eq(data[new_name]).all(), old_name
    original = old.columns.to_list()
    fields = ["species", "study_accession", "source_peaks", "mapped_source_peaks",
              "multi_target_source_peaks", "mapping_edges", "reference_intervals",
              "structurally_covered_intervals", "projected_nonzero_columns", "native_total_count",
              "mapped_native_count", "projection_liftover", "projection_rule", "multi_source_targets",
              "projected_total_signal"]
    refreshed = data[fields].copy()
    refreshed["dataset_id"] = old.dataset_id
    refreshed["cells_retained"] = data.cells
    refreshed["source_peak_mapped_fraction"] = data.mapped_source_peaks / data.source_peaks
    refreshed["source_count_mapped_fraction"] = data.mapped_native_count / data.native_total_count
    refreshed["projected_to_native_signal_ratio"] = data.projected_total_signal / data.native_total_count
    refreshed["projected_to_native_count_ratio"] = refreshed.projected_to_native_signal_ratio
    refreshed["projected_total_count"] = refreshed.projected_to_native_signal_ratio * data.native_total_count
    refreshed["multi_target_peak_fraction"] = data.multi_target_source_peaks / data.source_peaks
    refreshed["mean_reference_targets_per_mapped_peak"] = data.mapping_edges / data.mapped_source_peaks
    refreshed["reference_structural_coverage"] = data.structurally_covered_intervals / data.reference_intervals
    refreshed["projected_nonzero_column_fraction"] = data.projected_nonzero_columns / data.reference_intervals
    for column in ("source_peak_mapped_fraction", "source_count_mapped_fraction",
                   "projected_to_native_signal_ratio", "reference_structural_coverage"):
        np.testing.assert_allclose(refreshed[column], data[column], rtol=1e-12)
    failures = data["liftover_failures"] if "liftover_failures" in data else pd.Series(pd.NA, index=data.index)
    refreshed["projection_liftover_failed_peaks"] = failures.where(data.projection_liftover.ne("none"))
    refreshed["projection_liftover_loss_fraction"] = refreshed.projection_liftover_failed_peaks / data.source_peaks
    for column in ("upstream_native_liftover", "upstream_liftover_input_peaks", "upstream_liftover_failed_peaks"):
        refreshed[column] = old[column]
    upstream = refreshed.upstream_native_liftover.ne("none")
    assert (refreshed.upstream_liftover_input_peaks - refreshed.upstream_liftover_failed_peaks)[upstream].eq(
        refreshed.source_peaks[upstream]
    ).all()
    refreshed["upstream_liftover_loss_fraction"] = (
        refreshed.upstream_liftover_failed_peaks / refreshed.upstream_liftover_input_peaks
    )
    for destination, source in [("mapping_table_path", "mapping_path"), ("projected_matrix_path", "matrix_path")]:
        refreshed[destination] = output_prefix.rstrip("/") + "/" + data[source]
    refreshed = refreshed[original + [column for column in refreshed if column not in original]].reset_index()
    renderer.summarize(refreshed)
    table.parent.mkdir(parents=True, exist_ok=True)
    refreshed.to_csv(table, sep="\t", index=False)
    renderer.main()
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Path to scmora_projection_ref40_20261217")
    parser.add_argument("--table", type=Path, help="Existing Table_S_projection_QC.tsv to refresh")
    parser.add_argument("--renderer", type=Path, help="Figure S6 renderer, default figures/supplementary/figs6_render.py")
    parser.add_argument("--output-prefix", default="07_resource/scmora_projection_ref40_20261217")
    args = parser.parse_args()
    refresh(args.release, table=args.table, renderer_path=args.renderer, output_prefix=args.output_prefix)
