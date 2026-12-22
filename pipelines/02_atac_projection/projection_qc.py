"""Read archived projection products; use worker(s) then collect in the same work directory.

python projection_qc.py worker --root /path/to/multiome_data --work /path/to/work
python projection_qc.py collect --root /path/to/multiome_data --work /path/to/work
"""
import argparse
import json
import zipfile
from pathlib import Path

from filelock import FileLock, Timeout
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ref40_projection import PROJECTION_RULE, annotate_liftover, validate_edge_table


PACKAGES = {
    "Homo_sapiens": ("scmora_human_cpeaks_hg38_20261203", "cpeak_column_index", 1657194),
    "Mus_musculus": ("scmora_mouse_encode4_ccre_mm10_20261203", "ccre_column_index", 926843),
}


def load_inputs(root, *, resource_dir=None, registry_path=None, native_manifest=None, replay_path=None):
    """Load the projection packages from an explicit resource layout.

    Defaults mirror the release bundle's ``07_resource`` and
    ``05_metadata/scmora_accessions`` layout.  Every path can be overridden for
    a downloaded subset or a reviewer-provided staging directory.
    """
    root = Path(root)
    resource = Path(resource_dir) if resource_dir else root / "07_resource"
    registry_path = Path(registry_path) if registry_path else root / "05_metadata/scmora_accessions/libraries.tsv"
    native_manifest = Path(native_manifest) if native_manifest else resource / "scmora_counts_npz_20261202/manifest.tsv"
    replay_path = Path(replay_path) if replay_path else resource / "v1/reports/counts_pairing_review/liftover_replay_checks.json"
    registry = pd.read_csv(registry_path,
                           sep="\t").set_index("library_accession", verify_integrity=True)
    native = pd.read_csv(native_manifest,
                         sep="\t").set_index("library_accession", verify_integrity=True)
    datasets = {}
    for species, (package, target, nref) in PACKAGES.items():
        folder = resource / package
        manifest = pd.read_csv(folder / "manifest.tsv", sep="\t")
        for record in manifest.to_dict("records"):
            lib = record["library_accession"]
            assert lib not in datasets and native.loc[lib, "species"] == species
            datasets[lib] = (species, folder, target, nref, record, native.loc[lib],
                             registry.loc[lib, "dataset_id"])
    replay = json.loads(Path(replay_path).read_text())
    replay = {row["dataset_id"]: row for row in replay}
    assert len(replay) == 17 and len(datasets) == 1321
    return datasets, replay


def open_vector(arc, name, length):
    member = arc.open(name + ".npy")
    version = np.lib.format.read_magic(member)
    reader = {(1, 0): np.lib.format.read_array_header_1_0,
              (2, 0): np.lib.format.read_array_header_2_0}[version]
    shape, _, dtype = reader(member)
    assert shape == (length,)
    return member, dtype


def measure_projection(path, retained, nref, nnz):
    occupied = np.zeros(nref, dtype=bool)
    total = 0
    with zipfile.ZipFile(path) as arc:
        for key, expected in [("format", b"csr"), ("shape", [retained, nref])]:
            with arc.open(key + ".npy") as f:
                assert np.array_equal(np.load(f, allow_pickle=False), expected)
        with arc.open("indptr.npy") as f:
            ptr = np.load(f, allow_pickle=False)
            assert len(ptr) == retained + 1 and ptr[0] == 0 and ptr[-1] == nnz
            assert np.all(np.diff(ptr) >= 0)
        indices, idtype = open_vector(arc, "indices", nnz)
        values, vdtype = open_vector(arc, "data", nnz)
        with indices, values:
            for start in range(0, nnz, 1048576):
                n = min(1048576, nnz - start)
                cols = np.frombuffer(indices.read(n * idtype.itemsize), idtype, count=n)
                vals = np.frombuffer(values.read(n * vdtype.itemsize), vdtype, count=n)
                assert cols.min() >= 0 and cols.max() < nref
                assert np.isfinite(vals).all() and vals.min() >= 0
                if vals.min() > 0:
                    occupied[cols] = True
                else:
                    occupied[cols[vals > 0]] = True
                total += vals.sum(dtype=np.float64).item()
            assert not indices.read(1) and not values.read(1)
    return occupied, total


def check_native_counts(path, cells, degree, native_total, matched_total, projected_total):
    """Independently check native, matched and degree-weighted totals without projecting cells."""
    native = matched = weighted = 0
    with zipfile.ZipFile(path) as arc:
        with arc.open("shape.npy") as f:
            assert np.array_equal(np.load(f, allow_pickle=False), [cells, len(degree)])
        with arc.open("indptr.npy") as f:
            nnz = int(np.load(f, allow_pickle=False)[-1])
        indices, idtype = open_vector(arc, "indices", nnz)
        values, vdtype = open_vector(arc, "data", nnz)
        assert vdtype.kind in "iu"
        with indices, values:
            for start in range(0, nnz, 1048576):
                n = min(1048576, nnz - start)
                cols = np.frombuffer(indices.read(n * idtype.itemsize), idtype, count=n)
                vals = np.frombuffer(values.read(n * vdtype.itemsize), vdtype, count=n)
                assert np.all(vals >= 0)
                fanout = degree[cols]
                native += int(vals.sum(dtype=np.int64))
                matched += int(vals[fanout > 0].sum(dtype=np.int64))
                weighted += int((vals * fanout).sum(dtype=np.int64))
            assert not indices.read(1) and not values.read(1)
    assert (native, matched, weighted) == (native_total, matched_total, projected_total)


def measure(lib, info, replay, check_native=False):
    species, package, target_col, nref, archived, native, dataset = info
    folder = package / "libraries" / lib
    meta = json.loads((folder / "metadata.json").read_text())
    cells = int(native.cells)
    peaks = int(native.atac_features)
    human = species == "Homo_sapiens"
    assert peaks == meta["source_peaks"] and cells == meta["cells" if human else "retained_cells"]
    if "projection_rule" in meta:
        assert meta["projection_rule"] == PROJECTION_RULE
    if "minimum_reference_overlap" in meta:
        assert float(meta["minimum_reference_overlap"]) == 0.40
    edgefile, = folder.glob("*.atac.peak_to_*.parquet")
    mapdata = pq.read_table(edgefile, columns=["source_column_index", target_col]).to_pandas()
    assert mapdata.source_column_index.min() == 0 and mapdata.source_column_index.max() == peaks - 1
    assert mapdata.source_column_index.nunique() == peaks
    edges = mapdata.dropna(subset=[target_col])
    assert not edges.duplicated().any()
    edge_audit = validate_edge_table(
        mapdata.rename(columns={target_col: "target_column_index"}),
        source_peaks=peaks, reference_intervals=nref,
    )[1]
    degree = np.bincount(edges.source_column_index, minlength=peaks)
    mapped = int((degree > 0).sum())
    multiple = int((degree >= 2).sum())
    structural = np.zeros(nref, dtype=bool)
    refs = edges[target_col].to_numpy(dtype=np.int64)
    assert refs.min() >= 0 and refs.max() < nref
    structural[refs] = True
    covered = int(structural.sum())
    assert (mapped, multiple, len(edges), covered) == (
        meta["matched_peaks"], meta["multiple_peaks"], meta["mapping_edges"],
        meta["covered_cpeaks" if human else "covered_ccres"])
    npz = folder / (lib + (".atac.cpeaks.projected.npz" if human else ".atac.encode4_ccre.mm10.counts.npz"))
    occupied, total = measure_projection(npz, cells, nref, meta["projected_nnz"])
    assert not (occupied & ~structural).any()
    native_total, mapped_total = meta["native_signal"], meta["matched_native_signal"]
    for key in ["native_signal", "matched_native_signal", "projected_signal"]:
        assert archived[key] == meta[key]
    assert meta["dtype"] == "int64" and total == meta["projected_signal"]
    assert 0 < mapped_total <= native_total < 2**53 and 0 < total < 2**53
    assert all(value == int(value) for value in (native_total, mapped_total, total))
    if check_native:
        native_npz = package.parent / "scmora_counts_npz_20261202/libraries" / lib / (lib + ".atac.counts.npz")
        check_native_counts(native_npz, cells, degree, native_total, mapped_total, total)
    if human:
        input_assembly = meta.get("input_build", "hg38")
        failed = meta.get("failed_peaks") if str(input_assembly) in {"GRCh37", "hg19"} else None
        lift_info = annotate_liftover(input_assembly, "hg38", failed_peaks=failed, entering_peaks=peaks)
    else:
        input_assembly = meta.get("source_assembly", "mm10")
        failed = meta.get("liftover_failed_peaks") if str(input_assembly) in {"GRCm39", "mm39"} else None
        lift_info = annotate_liftover(input_assembly, "mm10", failed_peaks=failed, entering_peaks=peaks)
    lift, failed = lift_info["projection_liftover"], lift_info["liftover_failed_peaks"]
    upstream = replay.get(dataset)
    if upstream:
        assert upstream["passed"] and upstream["current_peaks"] == peaks
    return dict(
        library_accession=lib, dataset_id=dataset, study_accession=meta["study_accession"],
        species=species, cells_retained=cells, source_peaks=peaks, mapped_source_peaks=mapped,
        multi_target_source_peaks=multiple, mapping_edges=len(edges), reference_intervals=nref,
        structurally_covered_intervals=covered, projected_nonzero_columns=int(occupied.sum()),
        native_total_count=native_total, mapped_native_count=mapped_total, projected_total_count=total,
        source_peak_mapped_fraction=mapped / peaks, source_count_mapped_fraction=mapped_total / native_total,
        projected_to_native_count_ratio=total / native_total, multi_target_peak_fraction=multiple / peaks,
        mean_reference_targets_per_mapped_peak=len(edges) / mapped,
        reference_structural_coverage=covered / nref,
        projected_nonzero_column_fraction=int(occupied.sum()) / nref,
        projection_liftover=lift, projection_liftover_failed_peaks=failed,
        projection_liftover_loss_fraction=None if failed is None else failed / peaks,
        projection_liftover_min_match=lift_info["liftover_min_match"],
        mapping_validation_method=edge_audit.method,
        upstream_native_liftover="replayed_hg19_to_hg38" if upstream else "none",
        upstream_liftover_input_peaks=upstream["source_peaks"] if upstream else None,
        upstream_liftover_failed_peaks=upstream["dropped_peaks"] if upstream else None,
        upstream_liftover_loss_fraction=upstream["dropped_peaks"] / upstream["source_peaks"] if upstream else None,
        mapping_table_path=str(edgefile.relative_to(package.parent.parent)),
        projected_matrix_path=str(npz.relative_to(package.parent.parent)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["worker", "collect", "check-native"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--library", help="Measure a single library")
    parser.add_argument("--resource-dir", type=Path, help="Override the root/07_resource directory")
    parser.add_argument("--registry", type=Path, help="Override the library accession registry TSV")
    parser.add_argument("--native-manifest", type=Path, help="Override the native count manifest TSV")
    parser.add_argument("--liftover-replay", type=Path, help="Override the archived liftover replay JSON")
    args = parser.parse_args()
    datasets, replay = load_inputs(
        args.root, resource_dir=args.resource_dir, registry_path=args.registry,
        native_manifest=args.native_manifest, replay_path=args.liftover_replay,
    )
    if args.action == "check-native":
        if not args.library:
            parser.error("check-native requires --library")
        measure(args.library, datasets[args.library], replay, check_native=True)
        print(args.library, "native totals independently verified")
        return
    records = args.work / "records"
    locks = args.work / "locks"
    for folder in (records, locks):
        folder.mkdir(parents=True, exist_ok=True)
    if args.action == "worker":
        # The advisory lock is released automatically if a worker exits.
        order = [args.library] if args.library else sorted(
            datasets, key=lambda key: datasets[key][4]["projected_nnz"], reverse=True)
        for lib in order:
            dest = records / (lib + ".json")
            if dest.exists():
                continue
            try:
                lock = FileLock(str(locks / f"{lib}.lock"), timeout=0)
                with lock:
                    if dest.exists():
                        continue
                    row = measure(lib, datasets[lib], replay)
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row, allow_nan=False))
                    tmp.replace(dest)
            except Timeout:
                continue
        return
    rows = [json.loads((records / (lib + ".json")).read_text()) for lib in sorted(datasets)]
    table = pd.DataFrame(rows)
    for field in ["native_total_count", "mapped_native_count", "projected_total_count",
                  "projection_liftover_failed_peaks", "upstream_liftover_input_peaks",
                  "upstream_liftover_failed_peaks"]:
        table[field] = table[field].astype("Int64")
    assert table.species.value_counts().to_dict() == {"Homo_sapiens": 909, "Mus_musculus": 412}
    assert table.projection_liftover.value_counts().to_dict() == {"none": 1301, "hg19_to_hg38": 10, "mm39_to_mm10": 10}
    assert table.upstream_native_liftover.ne("none").sum() == 17
    assert table.cells_retained.sum() == 8356534
    table.to_csv(args.work / "Table_S_projection_QC.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
