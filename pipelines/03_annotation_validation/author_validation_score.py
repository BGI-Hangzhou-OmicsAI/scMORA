"""Compare previously published scMORA calls with author GEO cell labels."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from author_validation_cohorts import FILES, RULES, author_frame, retained_frame, source_url


def metrics(scored, group):
    truth = scored.author_major
    pred = scored.cell_type_major.fillna("Unresolved")
    class_stats = []
    for name in sorted(truth.unique()):
        total = truth.eq(name).sum()
        correct = (truth.eq(name) & pred.eq(name)).sum()
        predicted = pred.eq(name).sum()
        class_stats.append(dict(**group, author_major=name, author_cells=total, predicted_cells=predicted,
                                correct_cells=correct, recall=correct / total,
                                precision=correct / predicted if predicted else 0,
                                f1=2 * correct / (total + predicted)))
    return ({"author_classes": len(class_stats), "scored_cells": len(scored), "correct_cells": truth.eq(pred).sum(),
             "accuracy": truth.eq(pred).mean(), "macro_f1": np.mean([v["f1"] for v in class_stats]) if class_stats else np.nan},
            class_stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--paper", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    tables = args.paper / "tables"
    base = tables / "author_validation"
    base.mkdir(exist_ok=True)
    catalog = pd.read_csv(tables / "Table_S1_library_metadata.tsv", sep="\t", low_memory=False)
    evidence = pd.read_csv(tables / "R11_cluster_evidence.tsv", sep="\t", usecols=["study_id", "retained","author_broad_label"], low_memory=False)
    key = ["sample_key", "barcode_key"]
    cohorts, receipts, maps = [], [], []
    for study, (filename, field) in FILES.items():
        path = args.cache / filename
        if study == "GSE268807" and not path.is_file():
            raise FileNotFoundError("Extract the author H5AD obs using author_validation_cortex_obs.py before scoring.")
        if not path.is_file():
            urlretrieve(source_url(study), path)
        author = author_frame(args.cache, study)
        retained = retained_frame(args.cache, study, catalog)
        assert len(retained) == catalog.loc[catalog.study_id.eq(study), "cells_retained"].sum()
        for frame in (author, retained):
            if frame[key].isna().any().any() or frame.duplicated(key).any():
                raise ValueError(f"Non-unique or incomplete source cell key in {study}")
        full = retained.merge(author, how="left", on=key, validate="one_to_one", indicator=True)
        full["matched"] = full._merge.eq("both")
        full["scored"] = full.matched & full.author_major.ne("Unmappable")
        if study == "GSE268807":
            checked_rows = full.loc[full.matched].copy()
            checked_rows["same_rna_total"] = checked_rows.qc_rna_total_counts.eq(checked_rows.author_rna_counts)
            checked_rows["same_rna_genes"] = checked_rows.qc_rna_n_genes.eq(checked_rows.author_rna_genes)
            checked_rows.groupby(["sample_uuid","sample_key","library_id"]).agg(
                matched_cells=("cell_id","size"), same_rna_total=("same_rna_total","sum"),
                same_rna_genes=("same_rna_genes","sum")).reset_index().to_csv(
                    base / "author_validation_cortex_sample_links.tsv", sep="\t", index=False)
        cohorts.append(full)
        counts = author.author_label.value_counts()
        for target, labels in RULES[study].items():
            for label in labels:
                maps.append({"study_id": study, "author_field": field, "author_label": label,
                             "author_major": target, "source_rows": int(counts.get(label, 0))})
        checked = evidence.loc[evidence.study_id.eq(study) & evidence.retained]
        assert len(checked) and checked.author_broad_label.isna().all()
        local_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        download_hash = "ebeb8aa42f6ec78dca97a5f4b462193e6c9ee1d72586b4c198bcc74c33a241e9" if study == "GSE268807" else local_hash
        receipts.append({"study_id": study, "url": source_url(study), "download_sha256": download_hash,"scored_table_sha256":local_hash,
                         "author_field": field, "source_rows": len(author), "retained_cells": len(full),
                         "one_to_one_matches": full.matched.sum(), "author_only_rows": len(author) - full.matched.sum(),
                         "retained_without_author_row": (~full.matched).sum(), "matched_unmappable": (full.matched & ~full.scored).sum(),
                         "release_clusters": len(checked), "clusters_with_recorded_author_broad_input": checked.author_broad_label.notna().sum()})
    full = pd.concat(cohorts, ignore_index=True)
    groups = [({"scope": "panel", "group": "All"}, full)]
    for scope, columns in [("species", ["species"]), ("study", ["study_id"]), ("study_tissue", ["study_id","tissue"]),
                           ("library", ["dataset_id"])]:
        for values, sub in full.groupby(columns, sort=True):
            groups.append(({"scope": scope, "group": " / ".join(values)}, sub))
    summary, per_class, confusion = [], [], []
    for group, sub in groups:
        scored = sub.loc[sub.scored]
        stats, by_class = metrics(scored, group)
        per_class.extend(by_class)
        # 'low' is counted only when recorded, and is distinct from moderate or unresolved.
        summary.append({**group, "species": ",".join(sorted(sub.species.unique())),
                        "study_id": ",".join(sorted(sub.study_id.unique())), "tissue": ",".join(sorted(sub.tissue.unique())),
                        "libraries": sub.dataset_id.nunique(), "scored_libraries": scored.dataset_id.nunique(),
                        "retained_cells": len(sub), "matched_rows": sub.matched.sum(),
                        "matched_unmappable": (sub.matched & ~sub.scored).sum(), "retained_without_author_row": (~sub.matched).sum(),
                        "unresolved_retained": sub.cell_type_major.fillna("Unresolved").eq("Unresolved").sum(),
                        "low_confidence_retained": sub.confidence.eq("low").sum(),
                        "moderate_confidence_retained": sub.confidence.eq("moderate").sum(),
                        "high_confidence_retained": sub.confidence.eq("high").sum(),
                        "unresolved_confidence_retained": sub.confidence.eq("unresolved").sum(),
                        "unresolved_scored": scored.cell_type_major.fillna("Unresolved").eq("Unresolved").sum(), **stats})
        for field in ("matched_rows", "matched_unmappable", "retained_without_author_row", "scored_cells",
                      "unresolved_retained", "low_confidence_retained", "moderate_confidence_retained",
                      "high_confidence_retained", "unresolved_confidence_retained"):
            summary[-1][field + "_fraction_of_retained"] = summary[-1][field] / len(sub)
        counts = scored.groupby(["author_major", "cell_type_major"], dropna=False).size()
        for (a, b), n in counts.items():
            confusion.append({**group, "author_major": a, "scmora_major": b, "cells": n})
        if group["scope"] in ("panel","study"):
            subset = scored[scored.annotation_method.eq("RNA_cluster_markers")]
            strict, _ = metrics(subset, group)
            summary[-1].update({"rna_cluster_markers_only_" + name: value for name, value in strict.items()})
    for name, records in [("metrics", summary), ("class_recall", per_class), ("confusion", confusion),
                          ("sources", receipts), ("author_label_map", maps)]:
        pd.DataFrame(records).to_csv(base / f"author_validation_{name}.tsv", sep="\t", index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
