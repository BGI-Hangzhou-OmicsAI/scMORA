"""Export published cell fields and the GEO kidney title crosswalk without reading matrices."""
import argparse
import gzip
from pathlib import Path

import pandas as pd

STUDIES = ("GSE268494", "GSE268807", "GSE270788", "GSE287551", "GSE290616", "GSE317321", "GSE319044")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    release = args.data_root / "07_resource/v1/datasets"
    columns = ["cell_id", "original_barcode", "library_id", "dataset_id", "study_id",
               "cell_type_major", "annotation_method", "annotation_status", "confidence",
               "qc_rna_total_counts", "qc_rna_n_genes"]
    for study in STUDIES:
        paths = sorted(release.glob(f"*/{study}/*/cells.parquet"))
        if not paths:
            raise ValueError(study)
        frame = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
        assert frame.cell_id.is_unique
        frame.to_parquet(args.destination / f"{study}.parquet", index=False)
    soft = args.data_root / "06_reports/ncbi_metadata_20261109/evidence/GSE268494_family.soft.gz"
    records = []
    with gzip.open(soft, "rt") as source:
        for line in source:
            if line.startswith("^SAMPLE = "):
                gsm = line.rstrip().split(" = ", 1)[1]
            elif line.startswith("!Sample_title = "):
                records.append((gsm, line.rstrip().split(" = ", 1)[1]))
    pd.DataFrame(records, columns=["gsm", "title"]).to_csv(args.destination / "kidney_titles.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
