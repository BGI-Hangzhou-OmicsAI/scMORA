import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ref40_projection import (
    annotate_liftover,
    build_ref40_mapping,
    project_sparse_mean,
    validate_edge_table,
)


def test_ref40_overlap_and_mapping_audit():
    source = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1"], "start": [0, 100, 300], "end": [100, 200, 400]})
    reference = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 150], "end": [150, 250]})
    edges = build_ref40_mapping(source, reference)
    # source 0 covers 100/150 of target 0, source 1 covers 50/100 of target 1,
    # and source 2 does not overlap either target.
    assert set(map(tuple, edges[["source_column_index", "target_column_index"]].to_numpy())) == {(0, 0), (1, 1)}
    _, audit = validate_edge_table(edges, source_peaks=3, reference_intervals=2)
    assert audit.mapping_edges == 2
    assert audit.covered_reference_intervals == 2


def test_sparse_projection_includes_zero_source_values():
    scipy = pytest.importorskip("scipy")
    from scipy import sparse

    native = sparse.csr_matrix(np.array([[2, 0, 4], [0, 6, 0]], dtype=float))
    edges = pd.DataFrame({"source_column_index": [0, 1, 2], "target_column_index": [0, 0, 1]})
    projected = project_sparse_mean(native, edges, 2).toarray()
    np.testing.assert_allclose(projected, [[1.0, 4.0], [3.0, 0.0]])


def test_liftover_is_reported_as_archived_provenance():
    direct = annotate_liftover("hg38", "hg38")
    assert direct["projection_liftover"] == "none"
    converted = annotate_liftover("GRCh37", "hg38", failed_peaks=2, entering_peaks=100)
    assert converted["projection_liftover"] == "hg19_to_hg38"
    assert converted["liftover_min_match"] == 0.95
    assert converted["liftover_loss_fraction"] == 0.02
