import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qc_core import COUNT_THRESHOLDS, apply_count_qc, attach_scrublet_annotations, cell_count_metrics


def test_count_metrics_and_four_hard_bounds():
    rna = np.array([[1, 1, 0], [200, 200, 100], [500, 0, 0], [300, 300, 300]], dtype=float)
    atac = np.array([[1, 1], [500, 1], [500, 500], [600, 600]], dtype=float)
    metrics = cell_count_metrics(rna, atac)
    assert set(COUNT_THRESHOLDS) == {"rna_n_genes", "rna_counts", "atac_n_peaks", "atac_counts"}
    assert metrics.loc[0, "rna_n_genes"] == 2
    assert metrics.loc[2, "rna_counts"] == 500
    checked, rules = apply_count_qc(metrics)
    assert set(rules) == {"rna", "atac"}
    assert checked.loc[0, "count_qc_pass"] is False or not bool(checked.loc[0, "count_qc_pass"])
    assert checked.loc[2, "count_qc_pass"] is False or not bool(checked.loc[2, "count_qc_pass"])


def test_five_mad_flags_high_counts_without_exclusion():
    # Hard bounds pass every cell.  The final cell is a high-count flag only.
    metrics = pd.DataFrame({
        "rna_n_genes": [600] * 5, "rna_counts": [600, 600, 600, 600, 60000],
        "atac_n_peaks": [1200] * 5, "atac_counts": [1200, 1200, 1200, 1200, 120000],
    })
    checked, rules = apply_count_qc(metrics)
    assert rules["rna"].mad == 0
    assert checked.count_qc_pass.all()
    assert checked.high_rna_counts.iloc[-1]
    assert checked.high_atac_counts.iloc[-1]


def test_metric_aliases_are_accepted():
    metrics = pd.DataFrame({
        "rna_genes": [200, 200], "rna_total_counts": [500, 500],
        "atac_peaks": [500, 500], "atac_total_counts": [1000, 1000],
    })
    checked, _ = apply_count_qc(metrics)
    assert checked.count_qc_pass.all()


def test_scrublet_annotations_preserve_source_join_keys():
    cells = pd.DataFrame({"cell_id": ["a", "b"], "source_row": [4, 9]})
    annotations = pd.DataFrame({"doublet_score": [0.1, 0.9], "predicted_doublet": [0, 1]})
    out = attach_scrublet_annotations(cells, annotations)
    assert out.cell_id.tolist() == ["a", "b"]
    assert out.source_row.tolist() == [4, 9]
    assert out.predicted_doublet.tolist() == [0, 1]
