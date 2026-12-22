"""Validation and reconstruction helpers for the scMORA ref40 projection.

The canonical projection uses a source-to-reference edge list.  A source peak
is linked to every target interval where its base-pair overlap divided by the
*target interval length* is at least 0.40.  For each cell and target interval,
the projected value is the arithmetic mean of all linked source peaks,
including source peaks whose count is zero.  A source peak can therefore fan
out to multiple targets and a target can receive multiple source peaks.

The public release normally supplies the audited edge list.  The interval
mapper below is a small, dependency-light verifier for cases where source and
reference BED-like tables are available.  It uses half-open intervals and
does not perform UCSC liftOver.  Assembly conversion must happen upstream,
with its failed-peak count recorded in metadata.  ``annotate_liftover`` makes
that distinction explicit in validation reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


REF40 = 0.40
PROJECTION_RULE = "ref40_mean_20261217"
LIFTOVER_MIN_MATCH = 0.95


@dataclass(frozen=True)
class MappingAudit:
    source_peaks: int
    mapped_source_peaks: int
    mapping_edges: int
    reference_intervals: int
    covered_reference_intervals: int
    multi_target_source_peaks: int
    method: str
    minimum_reference_overlap: float


def _interval_columns(table: pd.DataFrame, prefix: str) -> tuple[str, str, str]:
    aliases = {
        "chrom": (f"{prefix}chrom", f"{prefix}chromosome", f"{prefix}seqname", "chrom", "chromosome", "seqname"),
        "start": (f"{prefix}start", f"{prefix}chromStart", "start", "chromStart"),
        "end": (f"{prefix}end", f"{prefix}chromEnd", "end", "chromEnd"),
    }
    found = []
    for key in ("chrom", "start", "end"):
        candidate = next((name for name in aliases[key] if name in table), None)
        if candidate is None:
            raise ValueError(f"interval table lacks {key} column for prefix {prefix!r}")
        found.append(candidate)
    return tuple(found)  # type: ignore[return-value]


def _normalise_intervals(table: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    chrom, start, end = _interval_columns(table, prefix)
    out = pd.DataFrame(
        {
            "chrom": table[chrom].astype(str).str.removeprefix("chr").to_numpy(),
            "start": pd.to_numeric(table[start], errors="raise").to_numpy(),
            "end": pd.to_numeric(table[end], errors="raise").to_numpy(),
        },
        index=np.arange(len(table)),
    )
    if out["start"].isna().any() or out["end"].isna().any():
        raise ValueError("interval coordinates must be numeric")
    if (out["start"] < 0).any() or (out["end"] <= out["start"]).any():
        raise ValueError("intervals must be non-empty, zero-based, half-open ranges")
    return out.astype({"start": np.int64, "end": np.int64})


def build_ref40_mapping(
    source_intervals: pd.DataFrame,
    reference_intervals: pd.DataFrame,
    *,
    minimum_reference_overlap: float = REF40,
) -> pd.DataFrame:
    """Build a source-to-reference edge table from half-open intervals.

    The returned table has one row per qualifying edge and zero-based source
    and target column indices.  A simple chromosome-grouped sweep is used so
    the verifier remains independent of pybedtools or an external UCSC binary.
    """

    threshold = float(minimum_reference_overlap)
    if not 0 < threshold <= 1:
        raise ValueError("minimum_reference_overlap must be in (0, 1]")
    source = _normalise_intervals(source_intervals, "source_")
    target = _normalise_intervals(reference_intervals, "reference_")
    edges: list[tuple[int, int, int]] = []
    for chrom, source_group in source.groupby("chrom", sort=False):
        target_group = target[target.chrom.eq(chrom)]
        if target_group.empty:
            continue
        for source_index, source_row in source_group.iterrows():
            candidates = target_group[(target_group.end > source_row.start) &
                                      (target_group.start < source_row.end)]
            if candidates.empty:
                continue
            overlap = np.minimum(candidates.end.to_numpy(), source_row.end) - np.maximum(
                candidates.start.to_numpy(), source_row.start
            )
            qualifies = overlap / (candidates.end.to_numpy() - candidates.start.to_numpy()) >= threshold
            candidate_indices = candidates.index.to_numpy(dtype=np.int64)
            for target_index, overlap_bp in zip(candidate_indices[qualifies], overlap[qualifies]):
                edges.append((int(source_index), int(target_index), int(overlap_bp)))
    return pd.DataFrame(edges, columns=["source_column_index", "target_column_index", "overlap_bp"])


def validate_edge_table(
    edges: pd.DataFrame,
    *,
    source_peaks: int,
    reference_intervals: int,
    minimum_reference_overlap: float = REF40,
    source_intervals: pd.DataFrame | None = None,
    target_intervals: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, MappingAudit]:
    """Validate an audited edge list, optionally against interval overlap.

    If both interval tables are supplied, their recomputed edge set must equal
    the supplied source/target pairs.  This catches stale maps while allowing
    release consumers to validate the parquet edge table without downloading
    the full coordinate registries.
    """

    source_col = next((c for c in ("source_column_index", "source_index") if c in edges), None)
    target_col = next((c for c in ("target_column_index", "cpeak_column_index", "ccre_column_index") if c in edges), None)
    if source_col is None or target_col is None:
        raise ValueError("edge table requires source and target column-index fields")
    pairs = edges[[source_col, target_col]].copy()
    pairs.columns = ["source_column_index", "target_column_index"]
    pairs = pairs.dropna()
    pairs = pairs.astype(np.int64)
    if pairs.duplicated().any():
        raise ValueError("edge table contains duplicate source-target pairs")
    if (pairs.source_column_index < 0).any() or (pairs.source_column_index >= source_peaks).any():
        raise ValueError("source column index outside native peak axis")
    if (pairs.target_column_index < 0).any() or (pairs.target_column_index >= reference_intervals).any():
        raise ValueError("target column index outside reference axis")
    if source_intervals is not None or target_intervals is not None:
        if source_intervals is None or target_intervals is None:
            raise ValueError("both source_intervals and target_intervals are required for overlap validation")
        expected = build_ref40_mapping(source_intervals, target_intervals,
                                       minimum_reference_overlap=minimum_reference_overlap)
        expected_pairs = expected[["source_column_index", "target_column_index"]]
        observed_set = set(map(tuple, pairs.to_numpy()))
        expected_set = set(map(tuple, expected_pairs.to_numpy()))
        if observed_set != expected_set:
            raise ValueError(
                f"edge table differs from interval-overlap mapping ({len(observed_set)} vs {len(expected_set)} edges)"
            )
        method = "audited_edge_table+interval_overlap"
    else:
        method = "audited_edge_table"
    degree = pairs.source_column_index.value_counts()
    covered = int(pairs.target_column_index.nunique())
    audit = MappingAudit(
        source_peaks=int(source_peaks), mapped_source_peaks=int(degree.size),
        mapping_edges=int(len(pairs)), reference_intervals=int(reference_intervals),
        covered_reference_intervals=covered, multi_target_source_peaks=int((degree >= 2).sum()),
        method=method, minimum_reference_overlap=float(minimum_reference_overlap),
    )
    return pairs, audit


def project_sparse_mean(native_counts, edges: pd.DataFrame, reference_intervals: int):
    """Project a cell-by-native-peak sparse matrix by ref40 arithmetic means.

    Source peaks with zero counts are included in each target denominator.  The
    result is a CSR matrix with the same cell rows and ``reference_intervals``
    target columns.  This function imports SciPy lazily so interval-only audits
    remain usable in lightweight environments.
    """

    from scipy import sparse

    if not sparse.issparse(native_counts):
        native_counts = sparse.csr_matrix(np.asarray(native_counts))
    native_counts = native_counts.tocsr()
    if not np.isfinite(native_counts.data).all() or (native_counts.data < 0).any():
        raise ValueError("native matrix contains non-finite or negative values")
    pairs, _ = validate_edge_table(edges, source_peaks=native_counts.shape[1],
                                   reference_intervals=reference_intervals)
    adjacency = sparse.csc_matrix(
        (np.ones(len(pairs), dtype=float),
         (pairs.source_column_index.to_numpy(), pairs.target_column_index.to_numpy())),
        shape=(native_counts.shape[1], reference_intervals),
    )
    denominator = np.asarray(adjacency.sum(axis=0)).reshape(-1)
    if (denominator == 0).any():
        # Empty target columns are valid and remain all-zero.  Avoid creating
        # infinities in a diagonal scaling matrix for those columns.
        scale = np.zeros_like(denominator, dtype=float)
        occupied = denominator > 0
        scale[occupied] = 1.0 / denominator[occupied]
    else:
        scale = 1.0 / denominator
    projected = (native_counts @ adjacency) @ sparse.diags(scale, format="csc")
    return projected.tocsr()


def validate_sparse_mean(native_counts, projected_counts, edges: pd.DataFrame, reference_intervals: int,
                         *, rtol: float = 1e-10, atol: float = 1e-12) -> MappingAudit:
    """Recompute and compare a projected CSR matrix against the ref40 rule."""

    expected = project_sparse_mean(native_counts, edges, reference_intervals)
    from scipy import sparse

    observed = projected_counts.tocsr() if sparse.issparse(projected_counts) else sparse.csr_matrix(projected_counts)
    if expected.shape != observed.shape:
        raise ValueError(f"projected matrix shape {observed.shape} does not match {expected.shape}")
    if not np.isfinite(observed.data).all() or (observed.data < 0).any():
        raise ValueError("projected matrix contains non-finite or negative values")
    delta = (expected - observed).tocsr()
    if delta.nnz and not np.allclose(delta.data, 0, rtol=rtol, atol=atol):
        raise ValueError("projected values do not equal ref40 arithmetic means")
    _, audit = validate_edge_table(edges, source_peaks=native_counts.shape[1], reference_intervals=reference_intervals)
    return audit


def annotate_liftover(input_assembly: str, target_assembly: str, *, failed_peaks: int | None = None,
                      entering_peaks: int | None = None, upstream: bool = False) -> dict[str, object]:
    """Describe assembly conversion provenance without running UCSC liftOver.

    The release's 20 projection-stage conversions used UCSC liftOver with
    ``minMatch=0.95``.  Seventeen additional libraries carry archived upstream
    conversion counts.  This helper records those facts and refuses to label an
    unknown conversion as direct.
    """

    aliases = {"GRCh37": "hg19", "GRCh38": "hg38", "hg19": "hg19", "hg38": "hg38",
               "GRCm38": "mm10", "GRCm39": "mm39", "mm10": "mm10", "mm39": "mm39"}
    source = aliases.get(str(input_assembly), str(input_assembly))
    target = aliases.get(str(target_assembly), str(target_assembly))
    if source == target:
        method, status = "none", "direct"
    elif (source, target) == ("hg19", "hg38"):
        method, status = "hg19_to_hg38", "archived_upstream" if upstream else "archived_projection_stage"
    elif (source, target) == ("mm39", "mm10"):
        method, status = "mm39_to_mm10", "archived_upstream" if upstream else "archived_projection_stage"
    else:
        raise ValueError(f"unsupported or unverified assembly conversion: {source!r} -> {target!r}")
    result: dict[str, object] = {
        "projection_liftover": method,
        "liftover_status": status,
        "liftover_min_match": None if method == "none" else LIFTOVER_MIN_MATCH,
        "liftover_failed_peaks": failed_peaks,
        "liftover_entering_peaks": entering_peaks,
        "liftover_loss_fraction": (None if not entering_peaks or failed_peaks is None else failed_peaks / entering_peaks),
        "liftover_executed_by_release_code": False,
    }
    return result


__all__ = [
    "REF40", "PROJECTION_RULE", "LIFTOVER_MIN_MATCH", "MappingAudit", "annotate_liftover",
    "build_ref40_mapping", "project_sparse_mean", "validate_edge_table", "validate_sparse_mean",
]
