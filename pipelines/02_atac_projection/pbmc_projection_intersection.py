"""Reproduce the human PBMC projection example without remapping peaks.

select --s1 Table_S1_library_metadata.tsv --qc Table_S_projection_QC.tsv
       --manifest ref40_manifest.tsv --classes marker_classes.tsv --out projection_intersection
measure --data-root /path/to/multiome_data --out projection_intersection

The QC table supplies only the dataset-to-accession crosswalk. All projection
statistics, files and checksums come from the ref40 manifest.
marker_classes.tsv is the Fig. 2 marker-screen class census. Transfer the
resulting candidate_libraries.tsv with the script if measuring on another host.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ref40_projection import PROJECTION_RULE


CLASSES = ["B cell", "T cell", "Myeloid cell"]
SUPPORT = ["broad_supported", "marker_supported"]
PLATFORM = "10x Genomics Multiome ATAC + Gene Expression"


def save(table, path):
    table.to_csv(path, sep="\t", index=False, float_format="%.17g")


def select(args):
    columns = ["dataset_id", "analysis_id", "study_id", "library_id", "split_group_id",
               "species", "tissue_raw", "health_context_group", "technology", "treatment_raw",
               "atac_assembly_label_reviewed", "reuse_native_unadjusted_counts",
               "reuse_sample_mapping_verified", "cell_table", "cell_table_sha256"]
    catalog = pd.read_csv(args.s1, sep="\t", usecols=columns)
    links = pd.read_csv(args.qc, sep="\t", usecols=["dataset_id", "library_accession",
                        "upstream_native_liftover"])
    manifest = pd.read_csv(args.manifest, sep="\t", usecols=[
        "library_accession", "projection_rule", "projection_liftover", "cells",
        "reference_intervals", "structurally_covered_intervals", "projected_total_signal",
        "mapping_path", "matrix_path", "npz_sha256", "mapping_sha256"])
    assert manifest.projection_rule.eq(PROJECTION_RULE).all()
    manifest.rename(columns={"cells": "cells_retained", "mapping_path": "mapping_table_path",
                             "matrix_path": "projected_matrix_path"}, inplace=True)
    qc = links.merge(manifest, on="library_accession", validate="one_to_one")
    for name in ["mapping_table_path", "projected_matrix_path"]:
        qc[name] = args.projection_prefix.rstrip("/") + "/" + qc[name]
    classes = pd.read_csv(args.classes, sep="\t")
    counts = classes.pivot(index="analysis_id", columns="cell_type_major", values="n_cells")[CLASSES]
    pbmc = catalog[catalog.species.eq("Homo_sapiens") & catalog.tissue_raw.eq("PBMC")]
    pool = pbmc.merge(qc, on="dataset_id", how="left", validate="one_to_one")
    assert pool.library_accession.notna().all()
    pool = pool.join(counts, on="analysis_id", validate="many_to_one")
    pool[CLASSES] = pool[CLASSES].fillna(0).astype(int)
    pool = pool.sort_values("library_accession")
    pool["eligible"] = (pool.health_context_group.eq("Healthy or control") &
                        pool.technology.eq(PLATFORM) & pool.reuse_native_unadjusted_counts &
                        pool.reuse_sample_mapping_verified &
                        pool.atac_assembly_label_reviewed.isin(["GRCh38", "hg38"]) &
                        pool.projection_liftover.eq("none") & pool.upstream_native_liftover.eq("none") &
                        pool[CLASSES].ge(50).all(axis=1))
    chosen = pool[pool.eligible].drop_duplicates("study_id").sort_values("library_accession")
    if len(chosen) != 2 or chosen.split_group_id.nunique() != 2:
        raise ValueError("Expected two eligible PBMC studies in different source groups")
    pool["selected"] = pool.library_accession.isin(chosen.library_accession)
    save(pool, args.out / "candidate_libraries.tsv")


def check_hash(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def projected_inputs(root, row):
    matrix = root / row.projected_matrix_path
    mapping = root / row.mapping_table_path
    meta = json.loads((matrix.parent / "metadata.json").read_text())
    assert meta["library_accession"] == row.library_accession and meta["assembly"] == "hg38"
    assert meta["minimum_reference_overlap"] == .40 and meta["projection_rule"] == row.projection_rule
    assert meta["npz_sha256"] == row.npz_sha256 and meta["mapping_sha256"] == row.mapping_sha256
    check_hash(matrix, row.npz_sha256)
    check_hash(mapping, row.mapping_sha256)
    edges = pd.read_parquet(mapping, columns=["cpeak_column_index", "matches_after_threshold"])
    assert edges.cpeak_column_index.notna().equals(edges.matches_after_threshold.gt(0))
    mapped_columns = edges.cpeak_column_index.dropna()
    assert (mapped_columns % 1 == 0).all()
    targets = np.unique(mapped_columns.to_numpy(dtype=int))
    assert targets.size == row.structurally_covered_intervals
    reference = matrix.parents[2] / meta["reference_path"]
    provenance = json.loads(reference.with_suffix(".provenance.json").read_text())
    assert provenance["axis_sha256"] == meta["reference_sha256"]
    assert targets.min() >= 0 and targets.max() < provenance["columns"] == row.reference_intervals
    return matrix, meta, targets, reference, provenance


def count_profiles(root, row, matrix_path, meta, targets, shared, cell_resource):
    from scipy import sparse

    accession = row.library_accession
    row_file = matrix_path.parents[2] / meta["cell_index_path"]
    check_hash(row_file, meta["cell_index_sha256"])
    index = pd.read_parquet(row_file).sort_values("row_index")
    cell_file = root / cell_resource / row.cell_table
    check_hash(cell_file, row.cell_table_sha256)
    cells = pd.read_parquet(cell_file, columns=["cell_id", "source_row", "retained",
                                                "cell_type_major", "annotation_status"])
    cells = cells[cells.retained]
    assert len(index) == len(cells) == row.cells_retained
    assert np.array_equal(index.row_index, np.arange(len(index)))
    assert index.cell_id.is_unique and index.source_row.is_unique
    joined = index.merge(cells, on=["cell_id", "source_row"], how="left",
                         validate="one_to_one", indicator=True).sort_values("row_index")
    assert joined["_merge"].eq("both").all()
    matrix = sparse.load_npz(matrix_path)
    assert matrix.format == "csr" and matrix.shape == (len(index), row.reference_intervals)
    assert str(matrix.dtype) == meta["dtype"] == "float64" and matrix.data.min() >= 0
    assert np.isfinite(matrix.data).all() and matrix.nnz == meta["projected_nnz"]
    assert np.isclose(matrix.sum(), row.projected_total_signal, rtol=1e-11)
    mapped = np.zeros(row.reference_intervals, dtype=bool)
    mapped[targets] = True
    assert mapped[matrix.indices].all()
    group = pd.Categorical(joined.cell_type_major, categories=CLASSES).codes.copy()
    group[~joined.annotation_status.isin(SUPPORT)] = -1
    rows = np.flatnonzero(group >= 0)
    selectors = sparse.csr_matrix((np.ones(len(rows), dtype=np.int64), (group[rows], rows)),
                                  shape=(len(CLASSES), len(index)))
    sums = (selectors @ matrix)[:, shared].toarray()
    class_sizes = np.bincount(group[rows], minlength=len(CLASSES))
    assert np.array_equal(class_sizes, row[CLASSES].astype(int))
    totals = sums.sum(axis=1)
    assert (totals > 0).all()
    sizes = [dict(library_accession=accession, study_id=row.study_id, cell_class=cl,
                  cells=int(n), intersection_pseudobulk_signal=float(total))
             for cl, n, total in zip(CLASSES, class_sizes, totals)]
    return sums, np.log1p(10000 * sums.astype(float) / totals[:, None]), sizes


def measure(args):
    from scipy import stats

    pool = pd.read_csv(args.out / "candidate_libraries.tsv", sep="\t")
    pair = pool[pool.selected].sort_values("library_accession")
    assert len(pair) == pair.study_id.nunique() == pair.split_group_id.nunique() == 2
    first, second = pair.library_accession
    records = [projected_inputs(args.data_root, row) for _, row in pair.iterrows()]
    (_, _, targets_a, reference, provenance), (_, _, targets_b, ref_b, prov_b) = records
    assert reference == ref_b and provenance == prov_b
    check_hash(reference, provenance["axis_sha256"])
    ref_axis = pd.read_parquet(reference, columns=["column_index", "ID"])
    assert np.array_equal(ref_axis.column_index, np.arange(provenance["columns"])) and ref_axis.ID.is_unique
    shared = np.intersect1d(targets_a, targets_b, assume_unique=True)
    union_size = len(targets_a) + len(targets_b) - len(shared)
    assert shared.size > 0

    profiles = []
    counts = []
    coverage = []
    raw = ref_axis.iloc[shared].copy()
    for (_, row), (matrix, meta, targets, _, _) in zip(pair.iterrows(), records):
        sums, norm, sizes = count_profiles(args.data_root, row, matrix, meta, targets, shared, args.cell_resource)
        for cl, values in zip(CLASSES, sums):
            raw[f"{row.library_accession} {cl}"] = values
        profiles.append(norm)
        counts.extend(sizes)
        coverage.append(dict(dataset_id=row.dataset_id, library_accession=row.library_accession,
                             study_id=row.study_id, structural_intervals=len(targets),
                             reference_intervals=row.reference_intervals, intersection_intervals=len(shared),
                             union_intervals=union_size, structural_over_reference=len(targets)/row.reference_intervals,
                             intersection_over_structural=len(shared)/len(targets),
                             intersection_over_reference=len(shared)/row.reference_intervals,
                             jaccard=len(shared)/union_size))
    corr = []
    for a, profile_a in zip(CLASSES, profiles[0]):
        for b, profile_b in zip(CLASSES, profiles[1]):
            corr.append(dict(library_a=first, library_b=second, class_a=a, class_b=b,
                             spearman=stats.spearmanr(profile_a, profile_b).statistic,
                             pearson=stats.pearsonr(profile_a, profile_b).statistic,
                             intervals=len(shared), zero_in_both=int(((profile_a == 0) & (profile_b == 0)).sum())))
    correlations = pd.DataFrame(corr)
    assert np.isfinite(correlations[["spearman", "pearson"]]).all().all()
    save(raw, args.out / "intersection_pseudobulk_counts.tsv.gz")
    save(pd.DataFrame(coverage), args.out / "pair_coverage.tsv")
    save(pd.DataFrame(counts), args.out / "class_counts.tsv")
    save(correlations, args.out / "correlations.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select")
    for flag in ("s1", "qc", "manifest", "classes", "out"):
        choose.add_argument("--" + flag, type=Path, required=True)
    choose.add_argument("--projection-prefix", default="07_resource/scmora_projection_ref40_20261217",
                        help="Path prefix stored in candidate_libraries.tsv")
    run = commands.add_parser("measure")
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cell-resource", default="07_resource/v1",
                     help="Path below --data-root containing canonical cell tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "select":
        select(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
