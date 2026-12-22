# scMORA data schema

This release separates the lightweight code repository from the count matrices. The
loaders accept files downloaded from the public Hugging Face dataset or the portal.
They never assume a private server path.

## Shared cell axis

Each paired library has one row axis. RNA and ATAC matrices are stored as **cells by
features**, and the cell index table uses the same order. A loader rejects a row-count
mismatch, duplicated IDs, or an explicitly supplied ID axis that differs in order.
The first ID column found in the following order is used for the check:
`cell_id`, `cell_ids`, `barcode`, `barcodes`, `obs_names`, `cell`.

The matrix payload is either a SciPy CSR `.npz` archive or a CSR directory containing
four NumPy arrays named `data.npy`, `indices.npy`, `indptr.npy` and `shape.npy`.
`shape.npy` has two values `(n_cells, n_features)`. `indptr` has length
`n_cells + 1`, starts at zero and is monotone. `indices` are zero-based feature
indices. The Python loader accepts both payload forms. The R local loader reads the
four-array directory with `RcppCNPy`, while R access to SciPy `.npz` files goes
through the Python loader with `reticulate`.

## Hugging Face files and manifest

The local preparation manifest is named `huggingface_manifest.tsv`. The public data release may expose the same table as `manifest.tsv`. Use the exact manifest file supplied by the release. Its
required columns for loading are

| Manifest column | Meaning |
|---|---|
| `library_accession` | Stable library ID, for example the observed first-row ID `SCMORA-L000001` |
| `rna_counts` | Relative path to the RNA CSR `.npz` file |
| `atac_counts` | Relative path to the ATAC CSR `.npz` file |
| `cell_index` | Relative path to the cell Parquet table |
| `rna_features_file` | Relative path to the RNA feature Parquet table |
| `atac_features_file` | Relative path to the ATAC feature Parquet table |

The observed manifest path pattern is
`libraries/SCMORA-L000001/SCMORA-L000001.rna.counts.npz`, the matching
`.atac.counts.npz`, `.cells.parquet`, `.rna.features.parquet` and
`.atac.features.parquet`. The loader reads the path strings from the manifest instead
of constructing filenames from an accession. This matters for libraries whose files
have a different release layout.

The doublet annotations are distributed separately when present. A companion
`<library>.metadata.npz` contains `cell_id`, `row_index`, `predicted_doublet`,
`doublet_assessed`, `doublet_threshold` and `keep_if_excluding_doublets`. The
metadata sidecar must have the same `cell_id` sequence and zero-based
`row_index = 0, ..., n_cells - 1` as the matrix and cell table. Pass its exact
path as `metadata_file` to `load_library()` or `load_library_from_manifest()`.
The loader derives the keep mask from `predicted_doublet != 1` when the explicit
mask is absent, preserving `-1` unassessed cells.
`source_tables/library_manifest.tsv` in this code repository is a sanitized catalog
for analysis and figure scripts. It has metadata and provenance fields such as
`library_id`, `cells_before`, `cells_retained`, `technology`, `split_group_id`,
`rna_count_unit_verified`, `atac_count_unit_verified` and the projection fields. It
does not contain the Hugging Face payload paths, so pass the data-release manifest to
`load_library_from_manifest()`.

Python manifest example, with the manifest and downloaded files supplied by the
release:

```python
import os
from loaders.python.load_hf_npz import load_library_from_manifest
manifest_file = os.environ["SCMORA_HF_MANIFEST"]
b = load_library_from_manifest("SCMORA-L000001", manifest_file=manifest_file, local_dir=os.environ["SCMORA_HF_ROOT"], metadata_file=os.environ.get("SCMORA_METADATA"), keep_if_excluding_doublets=True)
print(b["rna"].shape, b["atac"].shape, len(b["cells"]))
```

For a local unpacked library, `load_library(local_dir=...)` expects `rna/`, `atac/`
and `cells.parquet` below that directory. Explicit `rna_file`, `atac_file` and
`cells_file` arguments can point to a different downloaded layout.

## Cell filtering

`keep_if_excluding_doublets` is optional cell metadata. The Python NPZ and H5MU
loaders, and the R loaders, apply it only when the caller requests filtering. The
accepted values include booleans, `0`/`1`, and strings such as `True`, `False`,
`keep`, `drop`, `retain` and `exclude`. In particular, the string `"False"` is
false. Missing mask values are retained with a warning. If the mask is absent from
the cell table, the loaders use a supplied metadata NPZ or `predicted_doublet`.
When both are absent, filtering is skipped with a warning. Invalid non-missing values
raise an error so a malformed mask cannot silently alter cell counts.

## H5MU downloads

Portal download records use paths of the form
`datasets/<species>/<study>/<dataset>/source_qc.h5mu`, for example the observed
`datasets/Mus_musculus/GSE226277/DATASET_b8144ea7a92e21948adc/source_qc.h5mu`.
The exact path is supplied by the portal record or download manifest. A `.h5mu`
object is read with `muon.read_h5mu`. Its global `obs_names` must be unique, and each
modality in `mdata.mod` must have the same `obs_names` in the same order. The loader
returns the MuData object and optionally filters its shared observation axis with the
same mask rules above. If the explicit keep mask is absent, it derives the mask from
`predicted_doublet != 1`, preserving `-1` unassessed cells.

R users can call `load_scmora_h5mu()` through `reticulate`. `load_scmora_npz()` reads
the local CSR-directory form without Python, and `load_scmora_hf()` delegates both
manifest-driven Hugging Face loading and SciPy `.npz` conversion to
`loaders/python/load_hf_npz.py`. `as_seurat()` and `load_scmora_seurat()` transpose
cell-by-feature matrices to the feature-by-cell orientation required by Seurat and
can attach an ATAC assay through Signac.

## Projection metadata

The sanitized catalog records the feature-space version used by projected ATAC
matrices. Relevant fields are `projection_release`, `projection_feature_space`,
`projection_overlap_basis`, `projection_overlap_threshold`,
`projection_aggregation_rule`, `projection_reference_intervals`,
`projection_matrix_format` and `projection_scope_figures`. The manuscript's standard
projection uses at least 40 percent overlap of each reference interval and an
arithmetic mean over qualifying source peaks, including zero counts. Native ATAC
matrices remain distinguishable from projected matrices through the manifest and
catalog metadata.

## REST API

The checked-in `portal/openapi.json` describes the read-only public API. The loader
examples use the deployed base URL from the manuscript and read-only routes such as
`/api/summary`, `/api/libraries`, `/api/libraries/{analysis_id}/overview` and
`/api/filters`. Set `SCMORA_API_BASE` to another deployment when needed.






