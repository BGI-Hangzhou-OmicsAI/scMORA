"""Summarize mitochondrial and promoter-peak fractions for each library and species."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def distribution(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    q = np.quantile(finite, [0.05, 0.25, 0.50, 0.75, 0.95]) if finite.size else [np.nan] * 5
    return dict(zip(["n", "p05", "p25", "median", "p75", "p95"], [finite.size, *q]))


def summarize(root, work, accessions, cell_archive=False):
    cat = pd.read_parquet(root / "catalog/datasets.parquet")
    ids = pd.read_csv(accessions, sep="\t", usecols=["dataset_id", "library_accession"])
    cat = cat.merge(ids, on="dataset_id", validate="one_to_one", how="left")
    if cat.library_accession.isna().any():
        raise ValueError("Missing canonical library accession")
    rows, summaries = [], []
    pools = defaultdict(list)
    for rec in cat.itertuples():
        base = work / "cells" / rec.dataset_id
        meta = json.loads(base.with_suffix(".json").read_text())
        df = pd.read_parquet(base.with_suffix(".parquet"),
                             columns=["cell_id", "pct_mito", "promoter_peak_fraction"])
        if (not df.cell_id.is_unique or len(df) != rec.cells_retained
                or meta["dataset_id"] != rec.dataset_id or meta["cells_retained"] != len(df)):
            raise ValueError(f"Retained cell or dataset mismatch in {rec.dataset_id}")
        tag = {"library_accession": rec.library_accession, "dataset_id": rec.dataset_id, "species": rec.species}
        info = dict(meta, **{"library_accession": rec.library_accession})
        info.pop("high_any_cells", None)
        rows.append(info)
        for metric, maximum in [("pct_mito", 100), ("promoter_peak_fraction", 1)]:
            x = df[metric].to_numpy()
            if np.any((x < 0) | (x > maximum + 1e-8)) or np.isinf(x).any():
                raise ValueError(f"Out-of-bounds {metric}: {rec.dataset_id}")
            v = x[np.isfinite(x)]
            summaries.append({**tag, "metric": metric, "group": "all", **distribution(v)})
            if v.size:
                pools[(rec.species, metric)].append(v)
    target = work / "tables"
    def save(frame, name):
        frame.to_csv(target / name, sep="\t", index=False, float_format="%.8g", na_rep="NA")
    save(pd.DataFrame(rows), "matrix_qc_library_coverage.tsv")
    save(pd.DataFrame(summaries), "matrix_qc_library_distributions.tsv")
    pooled = []
    for species, metric in list(pools):
        pools[("All", metric)].extend(pools[species, metric])
    for (species, metric), groups in sorted(pools.items()):
        pooled.append({"species": species, "metric": metric, "group": "all", "libraries_with_measurements": len(groups),
                       **distribution(np.concatenate(groups))})
    save(pd.DataFrame(pooled), "matrix_qc_pooled_distributions.tsv")
    if cell_archive:
        # Parquet columns are already zstd-compressed.
        staged = target / "retained_cell_qc.zip.tmp"
        with ZipFile(staged, "w") as archive:
            for dataset_id in sorted(cat.dataset_id):
                path = work / "cells" / f"{dataset_id}.parquet"
                archive.write(path, arcname=path.name)
        staged.replace(target / "retained_cell_qc.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("resource", "workdir", "accessions"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--cell-archive", action="store_true")
    params = parser.parse_args()
    summarize(params.resource, params.workdir, params.accessions, params.cell_archive)
