"""Read a scMORA MuData/H5MU object with optional doublet filtering."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .load_hf_npz import _coerce_keep_mask, _coerce_predicted_mask
except ImportError:
    from load_hf_npz import _coerce_keep_mask, _coerce_predicted_mask


def _validate_obs_axis(obj: Any) -> None:
    obs_names = np.asarray(obj.obs_names).astype(str)
    if len(np.unique(obs_names)) != len(obs_names):
        raise ValueError("H5MU obs_names are not unique")
    for key, modality in obj.mod.items():
        modality_names = np.asarray(modality.obs_names).astype(str)
        if modality_names.shape != obs_names.shape or not np.array_equal(modality_names, obs_names):
            raise ValueError(f"Modality {key!r} does not use the same obs row order as mdata.obs")


def load_h5mu(path: str | Path, *, keep_if_excluding_doublets: bool = False) -> Any:
    """Return a MuData object and optionally apply ``keep_if_excluding_doublets``.

    A missing mask column falls back to ``predicted_doublet`` when that Scrublet
    field is present. If both fields are absent the object is unchanged with a
    warning. Missing values retain those cells. String values such as
    ``"False"`` are parsed as false rather than cast by Python truthiness.
    """
    try:
        import muon as mu
    except ImportError as exc:
        raise ImportError("Install muon and anndata to read .h5mu files") from exc
    obj = mu.read_h5mu(path)
    _validate_obs_axis(obj)
    if keep_if_excluding_doublets:
        column = "keep_if_excluding_doublets"
        if column in obj.obs.columns:
            mask = _coerce_keep_mask(obj.obs[column], field=column)
            obj = obj[mask].copy()
        elif "predicted_doublet" in obj.obs.columns:
            mask = _coerce_predicted_mask(obj.obs["predicted_doublet"], field="predicted_doublet")
            obj = obj[mask].copy()
        else:
            import warnings
            warnings.warn(f"{column!r} and predicted_doublet are absent. No doublet filtering was applied.", RuntimeWarning, stacklevel=2)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--keep-if-excluding-doublets", action="store_true")
    args = parser.parse_args()
    obj = load_h5mu(args.path, keep_if_excluding_doublets=args.keep_if_excluding_doublets)
    print(json.dumps({"path": str(args.path), "n_obs": int(obj.n_obs),
                      "modalities": list(obj.mod.keys()), "obs_columns": list(obj.obs.columns)}, indent=2))


if __name__ == "__main__":
    main()
