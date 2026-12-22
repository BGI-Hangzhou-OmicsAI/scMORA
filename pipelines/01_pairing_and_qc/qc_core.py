"""Reusable count-QC and optional Scrublet helpers used by scMORA.

The count-QC rule follows the manuscript exactly.  The four hard lower bounds
are applied first.  Per-library RNA and ATAC total counts are then transformed
as ``log1p(count)``.  A cell below ``median - 5 * MAD`` in either modality is
excluded, where MAD is the *unscaled* median absolute deviation.  Cells above
``median + 5 * MAD`` are retained and only flagged as high-count observations.

Matrices are expected to have cells in rows.  The functions accept dense
NumPy-like arrays and SciPy sparse matrices without densifying sparse input.
Scrublet is optional because it is a relatively heavy analysis dependency.  If
it is requested without the pinned package installed, an actionable ImportError
is raised instead of silently returning an empty result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd


COUNT_THRESHOLDS: Mapping[str, int] = {
    "rna_n_genes": 200,
    "rna_counts": 500,
    "atac_n_peaks": 500,
    "atac_counts": 1000,
}
_COUNT_COLUMN_ALIASES: Mapping[str, tuple[str, ...]] = {
    "rna_n_genes": ("rna_n_genes", "rna_genes", "n_genes"),
    "rna_counts": ("rna_counts", "rna_total_counts", "total_rna_counts"),
    "atac_n_peaks": ("atac_n_peaks", "atac_peaks", "n_peaks"),
    "atac_counts": ("atac_counts", "atac_total_counts", "total_atac_counts"),
}


@dataclass(frozen=True)
class MADRule:
    """Summary of a log1p count threshold for one library and modality."""

    median: float
    mad: float
    lower: float
    upper: float


def _row_sum(matrix: Any) -> np.ndarray:
    values = matrix.sum(axis=1)
    return np.asarray(values).reshape(-1)


def _row_nnz(matrix: Any) -> np.ndarray:
    getnnz = getattr(matrix, "getnnz", None)
    if getnnz is not None:
        return np.asarray(getnnz(axis=1)).reshape(-1)
    return np.count_nonzero(np.asarray(matrix), axis=1)


def cell_count_metrics(rna_counts: Any, atac_counts: Any) -> pd.DataFrame:
    """Return the four per-cell count metrics used by scMORA count QC.

    Both matrices must be two-dimensional with the same number of cell rows.
    Values must be non-negative and finite.  Counts are retained as floating
    point values in the result so integer and fractional source matrices can be
    audited with the same code.
    """

    rna_ndim = getattr(rna_counts, "ndim", None)
    atac_ndim = getattr(atac_counts, "ndim", None)
    if rna_ndim is None:
        rna_ndim = np.asarray(rna_counts).ndim
    if atac_ndim is None:
        atac_ndim = np.asarray(atac_counts).ndim
    if rna_ndim != 2:
        raise ValueError("rna_counts must be a two-dimensional cell-by-feature matrix")
    if atac_ndim != 2:
        raise ValueError("atac_counts must be a two-dimensional cell-by-feature matrix")
    n_cells = int(rna_counts.shape[0])
    if int(atac_counts.shape[0]) != n_cells:
        raise ValueError("RNA and ATAC matrices must have identical cell rows")
    rna_counts_total = _row_sum(rna_counts).astype(float, copy=False)
    atac_counts_total = _row_sum(atac_counts).astype(float, copy=False)
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (rna_counts_total, atac_counts_total)):
        raise ValueError("count matrices must contain finite, non-negative values")
    return pd.DataFrame(
        {
            "rna_n_genes": _row_nnz(rna_counts).astype(np.int64, copy=False),
            "rna_counts": rna_counts_total,
            "atac_n_peaks": _row_nnz(atac_counts).astype(np.int64, copy=False),
            "atac_counts": atac_counts_total,
        }
    )


def _mad_rule(values: np.ndarray, multiplier: float = 5.0) -> tuple[np.ndarray, np.ndarray, MADRule]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("count metric must be a finite, non-negative one-dimensional array")
    transformed = np.log1p(values)
    median = float(np.median(transformed))
    mad = float(np.median(np.abs(transformed - median)))
    rule = MADRule(median=median, mad=mad,
                   lower=median - float(multiplier) * mad,
                   upper=median + float(multiplier) * mad)
    return transformed >= rule.lower, transformed > rule.upper, rule


def apply_count_qc(metrics: pd.DataFrame, mad_multiplier: float = 5.0) -> tuple[pd.DataFrame, dict[str, MADRule]]:
    """Apply hard count bounds and the per-modality 5-MAD rule.

    Returns a copy of ``metrics`` with ``count_qc_pass``, ``high_rna_counts``
    and ``high_atac_counts`` columns, plus the two log1p/MAD summaries.  The
    hard bounds are inclusive, matching the manuscript's ``≥`` wording.
    """

    columns = {
        name: next((candidate for candidate in aliases if candidate in metrics), None)
        for name, aliases in _COUNT_COLUMN_ALIASES.items()
    }
    missing = [name for name, column in columns.items() if column is None]
    if missing:
        raise ValueError(f"metrics is missing required columns: {', '.join(missing)}")
    out = metrics.copy()
    hard = np.ones(len(out), dtype=bool)
    for name, minimum in COUNT_THRESHOLDS.items():
        values = pd.to_numeric(out[columns[name]], errors="coerce").to_numpy(dtype=float)
        hard &= np.isfinite(values) & (values >= minimum)
    rna_pass, rna_high, rna_rule = _mad_rule(out[columns["rna_counts"]].to_numpy(), mad_multiplier)
    atac_pass, atac_high, atac_rule = _mad_rule(out[columns["atac_counts"]].to_numpy(), mad_multiplier)
    out["high_rna_counts"] = rna_high
    out["high_atac_counts"] = atac_high
    out["count_qc_pass"] = hard & rna_pass & atac_pass
    return out, {"rna": rna_rule, "atac": atac_rule}


def run_scrublet(
    rna_counts: Any,
    *,
    expected_doublet_rate: float = 0.10,
    sim_doublet_ratio: float = 2.0,
    n_prin_comps: int = 30,
    random_state: int = 1,
) -> pd.DataFrame:
    """Run Scrublet v0.2.3 with the manuscript's parameters.

    ``predicted_doublet`` is encoded as 1 for a positive call, 0 for an
    assessed negative call and -1 when Scrublet did not produce an automatic
    threshold.  ``keep_if_excluding_doublets`` excludes only positive calls,
    so unassessed cells remain available for downstream reuse.
    """

    try:
        import scrublet as scr
    except ImportError as exc:  # pragma: no cover - exercised in dependency checks
        raise ImportError(
            "Scrublet v0.2.3 is required for doublet annotations. "
            "Install `scrublet==0.2.3` in the analysis environment."
        ) from exc
    matrix = rna_counts
    matrix_ndim = getattr(matrix, "ndim", None)
    if matrix_ndim is None:
        matrix_ndim = np.asarray(matrix).ndim
    if matrix_ndim != 2:
        raise ValueError("rna_counts must be a two-dimensional cell-by-gene matrix")
    scrub = scr.Scrublet(
        matrix,
        sim_doublet_ratio=sim_doublet_ratio,
        expected_doublet_rate=expected_doublet_rate,
        random_state=random_state,
    )
    # Scrublet 0.2.3 takes the simulation ratio and random seed on the
    # constructor.  ``n_prin_comps`` belongs to the analysis call.
    scores, predicted = scrub.scrub_doublets(n_prin_comps=n_prin_comps)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (matrix.shape[0],):
        raise ValueError("Scrublet returned a score vector with the wrong number of cells")
    threshold = getattr(scrub, "threshold_", None)
    automatic = threshold is not None and np.isfinite(float(threshold))
    if automatic:
        calls = np.asarray(predicted, dtype=bool).astype(np.int8)
        assessed = np.ones(len(calls), dtype=bool)
        threshold_value = float(threshold)
    else:
        calls = np.full(matrix.shape[0], -1, dtype=np.int8)
        assessed = np.zeros(matrix.shape[0], dtype=bool)
        threshold_value = np.nan
    return pd.DataFrame(
        {
            "doublet_score": scores,
            "predicted_doublet": calls,
            "doublet_assessed": assessed,
            "doublet_threshold": threshold_value,
            "keep_if_excluding_doublets": calls != 1,
        }
    )


def attach_scrublet_annotations(cell_table: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Attach ordered Scrublet output to a retained-cell table safely.

    Scrublet itself receives only the matrix row order.  This helper requires
    unique ``cell_id`` and ``source_row`` columns, verifies the row count and
    returns the table with annotations aligned to that order.  The resulting
    keys make the library/source-row/cell-ID join auditable when annotations
    are merged back into a companion metadata object.
    """

    required = {"cell_id", "source_row"}
    if not required.issubset(cell_table.columns):
        raise ValueError("cell_table must contain unique cell_id and source_row columns")
    if not cell_table.cell_id.is_unique or not cell_table.source_row.is_unique:
        raise ValueError("cell_id and source_row must be unique before Scrublet attachment")
    if len(cell_table) != len(annotations):
        raise ValueError("Scrublet annotation rows do not match the cell table")
    out = cell_table.reset_index(drop=True).copy()
    values = annotations.reset_index(drop=True)
    overlap = set(out.columns) & set(values.columns)
    if overlap:
        raise ValueError(f"annotation columns already exist in cell_table: {', '.join(sorted(overlap))}")
    return pd.concat([out, values], axis=1)


__all__ = [
    "COUNT_THRESHOLDS", "MADRule", "apply_count_qc", "attach_scrublet_annotations",
    "cell_count_metrics", "run_scrublet"
]
