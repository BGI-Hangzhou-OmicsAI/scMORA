"""Export the original cell barcodes, source sample keys and labels from the public GSE268807 H5AD."""
import argparse
from pathlib import Path

import h5py
import pandas as pd


def extract(source, destination):
    columns = ["_index", "author_cell_type", "cell_type", "mapped_reference_annotation",
               "donor_id", "library_uuid", "sample_uuid", "histological_assessment",
               "nCount_RNA", "nFeature_RNA"]
    with h5py.File(source, "r") as handle:
        result = {}
        for column in columns:
            node = handle["obs"][column]
            if isinstance(node, h5py.Group):
                categories = node["categories"].asstr()[:]
                result[column] = pd.Categorical.from_codes(node["codes"][:], categories)
            else:
                result[column] = node.asstr()[:] if h5py.check_string_dtype(node.dtype) else node[:]
    frame = pd.DataFrame(result)
    assert frame._index.is_unique and len(frame) == 61525
    frame.to_csv(destination, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("tsv_gz", type=Path)
    args = parser.parse_args()
    extract(args.h5ad, args.tsv_gz)
