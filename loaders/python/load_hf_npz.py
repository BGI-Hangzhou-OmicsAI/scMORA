"""Load one paired scMORA library from the public sparse export.

The loader understands both layouts used by the release:

* a local unpacked library with ``rna/``, ``atac/`` and ``cells.parquet``;
* a Hugging Face repository whose manifest supplies the exact paths for a library.

Matrices are cells by features.  Cell order is checked against the metadata table
and, when supplied, an explicit cell-ID file.  The optional
``keep_if_excluding_doublets`` mask is parsed safely, including string values such
as ``"False"``.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
try:
    from scipy import sparse
except ImportError:  # keep --help and metadata inspection usable before dependencies are installed
    sparse = None

_TRUE = {"1", "true", "t", "yes", "y", "on", "keep", "retain"}
_FALSE = {"0", "false", "f", "no", "n", "off", "drop", "exclude"}
_ID_COLUMNS = ("cell_id", "cell_ids", "barcode", "barcodes", "obs_names", "cell")


def load_sparse_npz(path: str | Path) -> Any:
    """Load a SciPy CSR archive or a directory of four CSR ``.npy`` arrays."""
    if sparse is None:
        raise ImportError("scipy is required to load sparse NPZ matrices")
    path = Path(path)
    if path.is_dir():
        parts = {name: path / f"{name}.npy" for name in ("data", "indices", "indptr", "shape")}
        missing = [str(p) for p in parts.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"CSR directory is missing {missing}")
        arrays = {name: np.load(p, mmap_mode="r", allow_pickle=False) for name, p in parts.items()}
    elif path.is_file() and path.suffix == ".npz":
        try:
            return sparse.load_npz(path).tocsr()
        except (ValueError, KeyError, OSError):
            with np.load(path, allow_pickle=False) as values:
                needed = {"data", "indices", "indptr", "shape"}
                if not needed.issubset(values.files):
                    raise ValueError(f"{path} is neither a SciPy CSR archive nor a CSR-array NPZ")
                arrays = {name: values[name] for name in needed}
    else:
        raise FileNotFoundError(f"Expected a CSR directory or .npz file, got {path}")

    shape = tuple(np.asarray(arrays["shape"], dtype=np.int64).tolist())
    if len(shape) != 2 or any(int(x) < 0 for x in shape):
        raise ValueError(f"Invalid CSR shape in {path}: {shape}")
    data = np.asarray(arrays["data"])
    indices = np.asarray(arrays["indices"], dtype=np.int64)
    indptr = np.asarray(arrays["indptr"], dtype=np.int64)
    if len(indptr) != shape[0] + 1 or len(indices) != len(data):
        raise ValueError(f"CSR arrays have inconsistent lengths in {path}")
    if len(indptr) and (indptr[0] != 0 or indptr[-1] != len(data) or np.any(np.diff(indptr) < 0)):
        raise ValueError(f"Invalid CSR indptr in {path}")
    if len(indices) and (indices.min() < 0 or indices.max() >= shape[1]):
        raise ValueError(f"CSR column indices are outside shape {shape} in {path}")
    return sparse.csr_matrix((data, indices, indptr), shape=shape)


def _download_or_local(
    filename: str | Path,
    repo_id: str | None,
    revision: str | None,
    local_dir: str | Path | None,
    cache_dir: str | Path | None,
) -> Path:
    filename = Path(filename)
    if local_dir is not None:
        direct = filename if filename.is_absolute() else Path(local_dir) / filename
        if direct.exists():
            return direct
        raise FileNotFoundError(direct)
    if not repo_id:
        raise ValueError("Provide local_dir or repo_id")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("Install huggingface_hub to download from Hugging Face") from exc
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename.as_posix(),
            repo_type="dataset",
            revision=revision,
            cache_dir=cache_dir,
        )
    )


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".tsv", ".gz"} or path.name.endswith(".tsv.gz"):
        return pd.read_csv(path, sep="\t")
    raise ValueError(f"Expected a Parquet or TSV metadata table, got {path}")


def _cell_id_column(cells: pd.DataFrame) -> str | None:
    return next((name for name in _ID_COLUMNS if name in cells.columns), None)


def _string_ids(values: Any) -> np.ndarray:
    ids = np.asarray(values)
    if ids.dtype.kind == "S":
        ids = ids.astype("U")
    return ids.astype(str)


def _validate_row_axis(
    cells: pd.DataFrame,
    n_rows: int,
    *,
    expected_cell_ids: np.ndarray | list[str] | None = None,
) -> None:
    if len(cells) != n_rows:
        raise ValueError(f"cells metadata has {len(cells)} rows, but matrices have {n_rows}")
    id_column = _cell_id_column(cells)
    if id_column is not None:
        ids = _string_ids(cells[id_column].to_numpy())
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Cell IDs in {id_column!r} are not unique")
        if expected_cell_ids is not None:
            expected = _string_ids(expected_cell_ids)
            if expected.shape != ids.shape or not np.array_equal(expected, ids):
                raise ValueError("Cell IDs do not match the metadata row order")
    elif expected_cell_ids is not None:
        raise ValueError("An expected cell-ID axis was supplied, but cells metadata has no cell-ID column")


def _coerce_keep_mask(values: Any, *, field: str) -> np.ndarray:
    """Convert bool, numeric and string flags without treating ``"False"`` as true."""
    series = pd.Series(values)
    result = np.ones(len(series), dtype=bool)
    missing = 0
    for index, value in enumerate(series.tolist()):
        if pd.isna(value):
            missing += 1
            continue
        if isinstance(value, (bool, np.bool_)):
            result[index] = bool(value)
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value in (0, 1):
                result[index] = bool(value)
                continue
            raise ValueError(f"Unexpected numeric value {value!r} in {field}")
        text = str(value).strip().lower()
        if text in _TRUE:
            result[index] = True
        elif text in _FALSE:
            result[index] = False
        else:
            raise ValueError(f"Unexpected value {value!r} in {field}")
    if missing:
        warnings.warn(
            f"{field!r} contains {missing} missing value(s). Missing values are retained.",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


def _coerce_predicted_mask(values: Any, *, field: str = "predicted_doublet") -> np.ndarray:
    """Convert Scrublet calls to a keep mask, retaining unassessed values."""
    series = pd.Series(values)
    result = np.ones(len(series), dtype=bool)
    for index, value in enumerate(series.tolist()):
        if pd.isna(value):
            continue
        if isinstance(value, (bool, np.bool_)):
            result[index] = not bool(value)
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value in (-1, 0, 1):
                result[index] = value != 1
                continue
            raise ValueError(f"Unexpected numeric value {value!r} in {field}")
        text = str(value).strip().lower()
        if text in {"-1", "unassessed", "unknown", "na", "nan", ""}:
            continue
        if text in _TRUE or text in _FALSE:
            result[index] = not _coerce_keep_mask([value], field=field)[0]
            continue
        raise ValueError(f"Unexpected value {value!r} in {field}")
    return result


def _apply_doublet_filter(
    rna: Any,
    atac: Any,
    cells: pd.DataFrame,
    enabled: bool,
    mask_values: Any | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, pd.DataFrame, bool]:
    if not enabled:
        return rna, atac, cells.reset_index(drop=True), False
    column = "keep_if_excluding_doublets"
    if column in cells.columns:
        mask = _coerce_keep_mask(cells[column], field=column)
    elif mask_values is not None:
        mask = _coerce_keep_mask(mask_values, field=column)
    else:
        warnings.warn(f"{column!r} is absent. No doublet filtering was applied.", RuntimeWarning, stacklevel=2)
        return rna, atac, cells.reset_index(drop=True), False
    if len(mask) != len(cells):
        raise ValueError(f"{column!r} has {len(mask)} values, but cells metadata has {len(cells)} rows")
    return rna[mask], atac[mask], cells.loc[mask].reset_index(drop=True), True


def _read_doublet_metadata(
    path: Path,
    *,
    n_rows: int,
    cells: pd.DataFrame,
) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    """Read a companion metadata NPZ and verify its cell row axis.

    The released doublet metadata stores ``cell_id``, ``row_index`` and an
    int8 ``predicted_doublet`` array alongside ``keep_if_excluding_doublets``.
    The latter is preferred when present.  Otherwise the mask is derived from
    ``predicted_doublet != 1`` so unassessed cells encoded as ``-1`` remain.
    """
    if path.suffix != ".npz":
        raise ValueError(f"Doublet metadata must be an NPZ file, got {path}")
    with np.load(path, allow_pickle=False) as values:
        arrays = {name: np.asarray(values[name]) for name in values.files}
    for name in ("keep_if_excluding_doublets", "predicted_doublet", "cell_id", "row_index"):
        if name in arrays and arrays[name].ndim == 0:
            arrays[name] = arrays[name].reshape(1)
    if "row_index" in arrays:
        row_index = np.asarray(arrays["row_index"], dtype=np.int64).reshape(-1)
        if row_index.shape != (n_rows,) or not np.array_equal(row_index, np.arange(n_rows)):
            raise ValueError("Doublet metadata row_index does not match the matrix row order")
    if "cell_id" in arrays:
        metadata_ids = _string_ids(arrays["cell_id"]).reshape(-1)
        if metadata_ids.shape != (n_rows,):
            raise ValueError("Doublet metadata cell_id has a different row count")
        id_column = _cell_id_column(cells)
        if id_column is None:
            raise ValueError("Doublet metadata has cell_id but cells metadata has no cell-ID column")
        cell_ids = _string_ids(cells[id_column].to_numpy())
        if not np.array_equal(metadata_ids, cell_ids):
            raise ValueError("Doublet metadata cell_id order does not match the cells table")
    mask = None
    if "keep_if_excluding_doublets" in arrays:
        mask = _coerce_keep_mask(arrays["keep_if_excluding_doublets"].reshape(-1), field="keep_if_excluding_doublets")
    elif "predicted_doublet" in arrays:
        predicted = arrays["predicted_doublet"].reshape(-1)
        if predicted.shape != (n_rows,):
            raise ValueError("predicted_doublet has a different row count")
        mask = _coerce_predicted_mask(predicted, field="predicted_doublet")
    if mask is not None and len(mask) != n_rows:
        raise ValueError("Doublet metadata mask has a different row count")
    return mask, arrays


def _resolve_optional(
    filename: str | Path | None,
    *,
    repo_id: str | None,
    revision: str | None,
    local_dir: str | Path | None,
    cache_dir: str | Path | None,
) -> Path | None:
    if filename in (None, ""):
        return None
    return _download_or_local(filename, repo_id, revision, local_dir, cache_dir)


def load_library(
    *,
    repo_id: str | None = None,
    rna_file: str | Path | None = None,
    atac_file: str | Path | None = None,
    cells_file: str | Path | None = None,
    rna_features_file: str | Path | None = None,
    atac_features_file: str | Path | None = None,
    cell_ids_file: str | Path | None = None,
    metadata_file: str | Path | None = None,
    revision: str | None = None,
    local_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    keep_if_excluding_doublets: bool = False,
) -> dict[str, Any]:
    """Load one paired library from explicit paths or a local unpacked layout.

    When file paths are omitted, the local layout is ``rna/``, ``atac/`` and
    ``cells.parquet``. For a Hugging Face dataset, prefer
    :func:`load_library_from_manifest`, because the manifest contains the exact
    public paths for each library.
    """
    rna_file = rna_file or "rna"
    atac_file = atac_file or "atac"
    cells_file = cells_file or "cells.parquet"
    rna_path = _download_or_local(rna_file, repo_id, revision, local_dir, cache_dir)
    atac_path = _download_or_local(atac_file, repo_id, revision, local_dir, cache_dir)
    cells_path = _download_or_local(cells_file, repo_id, revision, local_dir, cache_dir)
    rna = load_sparse_npz(rna_path)
    atac = load_sparse_npz(atac_path)
    cells = _read_table(cells_path)
    expected = None
    if cell_ids_file is not None:
        expected_path = _download_or_local(cell_ids_file, repo_id, revision, local_dir, cache_dir)
        expected = np.load(expected_path, allow_pickle=False)
    if rna.shape[0] != atac.shape[0]:
        raise ValueError("RNA and ATAC matrices must share the same cell row count")
    _validate_row_axis(cells, rna.shape[0], expected_cell_ids=expected)
    sidecar_mask = None
    metadata_arrays: dict[str, np.ndarray] = {}
    metadata_path = _resolve_optional(
        metadata_file,
        repo_id=repo_id,
        revision=revision,
        local_dir=local_dir,
        cache_dir=cache_dir,
    )
    if metadata_path is not None:
        sidecar_mask, metadata_arrays = _read_doublet_metadata(metadata_path, n_rows=len(cells), cells=cells)
    if sidecar_mask is not None and "keep_if_excluding_doublets" in cells.columns:
        table_mask = _coerce_keep_mask(cells["keep_if_excluding_doublets"], field="keep_if_excluding_doublets")
        if not np.array_equal(table_mask, sidecar_mask):
            raise ValueError("cells metadata and doublet metadata use different keep masks")
    rna, atac, cells, filtered = _apply_doublet_filter(
        rna, atac, cells, keep_if_excluding_doublets, mask_values=sidecar_mask
    )
    result: dict[str, Any] = {
        "rna": rna,
        "atac": atac,
        "cells": cells,
        "doublet_filter_applied": filtered,
        "files": {"rna": str(rna_path), "atac": str(atac_path), "cells": str(cells_path)},
    }
    if metadata_path is not None:
        result["metadata"] = metadata_arrays
        result["files"]["metadata"] = str(metadata_path)
    for key, filename in (("rna_features", rna_features_file), ("atac_features", atac_features_file)):
        path = _resolve_optional(filename, repo_id=repo_id, revision=revision, local_dir=local_dir, cache_dir=cache_dir)
        if path is not None:
            result[key] = _read_table(path)
            result["files"][key] = str(path)
    return result


def load_library_from_manifest(
    library_accession: str,
    *,
    manifest_file: str | Path,
    repo_id: str | None = None,
    revision: str | None = None,
    local_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    metadata_file: str | Path | None = None,
    keep_if_excluding_doublets: bool = False,
) -> dict[str, Any]:
    """Load a library using the release manifest's ``*_counts`` and cell paths."""
    manifest_path = _download_or_local(manifest_file, repo_id, revision, local_dir, cache_dir)
    manifest = pd.read_csv(manifest_path, sep="\t")
    id_col = "library_accession" if "library_accession" in manifest.columns else "library_id"
    if id_col not in manifest.columns:
        raise ValueError("Manifest must contain library_accession or library_id")
    matches = manifest.loc[manifest[id_col].astype(str) == str(library_accession)]
    if len(matches) != 1:
        raise KeyError(f"Expected one manifest row for {library_accession!r}, found {len(matches)}")
    row = matches.iloc[0]
    def required(name: str) -> str:
        value = row.get(name)
        if pd.isna(value) or not str(value):
            raise ValueError(f"Manifest row has no {name!r} path")
        return str(value)
    if metadata_file is None:
        for candidate_name in ("metadata_file", "metadata_npz", "metadata_path", "qc_metadata"):
            candidate = row.get(candidate_name)
            if candidate_name in row.index and pd.notna(candidate) and str(candidate):
                metadata_file = str(candidate)
                break
    return load_library(
        repo_id=repo_id,
        revision=revision,
        local_dir=local_dir,
        cache_dir=cache_dir,
        rna_file=required("rna_counts"),
        atac_file=required("atac_counts"),
        cells_file=required("cell_index"),
        rna_features_file=str(row.get("rna_features_file")) if "rna_features_file" in row and pd.notna(row.get("rna_features_file")) else None,
        atac_features_file=str(row.get("atac_features_file")) if "atac_features_file" in row and pd.notna(row.get("atac_features_file")) else None,
        metadata_file=metadata_file,
        keep_if_excluding_doublets=keep_if_excluding_doublets,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-accession")
    parser.add_argument("--manifest-file")
    parser.add_argument("--repo-id")
    parser.add_argument("--revision")
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--rna-file")
    parser.add_argument("--atac-file")
    parser.add_argument("--cells-file")
    parser.add_argument("--cell-ids-file")
    parser.add_argument("--metadata-file")
    parser.add_argument("--keep-if-excluding-doublets", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.library_accession or args.manifest_file:
        if not (args.library_accession and args.manifest_file):
            parser.error("--library-accession and --manifest-file must be supplied together")
        loaded = load_library_from_manifest(
            args.library_accession,
            manifest_file=args.manifest_file,
            repo_id=args.repo_id,
            revision=args.revision,
            local_dir=args.local_dir,
            cache_dir=args.cache_dir,
            metadata_file=args.metadata_file,
            keep_if_excluding_doublets=args.keep_if_excluding_doublets,
        )
    else:
        loaded = load_library(
            repo_id=args.repo_id,
            revision=args.revision,
            local_dir=args.local_dir,
            cache_dir=args.cache_dir,
            rna_file=args.rna_file,
            atac_file=args.atac_file,
            cells_file=args.cells_file,
            cell_ids_file=args.cell_ids_file,
            metadata_file=args.metadata_file,
            keep_if_excluding_doublets=args.keep_if_excluding_doublets,
        )
    print(json.dumps({"rna_shape": loaded["rna"].shape, "atac_shape": loaded["atac"].shape,
                      "cells": len(loaded["cells"]), "doublet_filter_applied": loaded["doublet_filter_applied"],
                      "files": loaded["files"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
