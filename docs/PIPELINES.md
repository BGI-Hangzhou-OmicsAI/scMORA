# Pipeline reference

This document records the release-facing implementations behind the quality
control and ATAC projection methods.  Paths in commands are relative to the
repository root.  Large matrices and coordinate registries are downloaded
from the public resource bundle and are not committed to this repository.

## Count QC and pairing

`pipelines/01_pairing_and_qc/qc_core.py` implements the cell-level count rule
used before display selection.

| Metric | Required value |
| --- | ---: |
| Detected RNA genes | `>= 200` |
| Total RNA counts | `>= 500` |
| Detected native ATAC peaks | `>= 500` |
| Total native ATAC peak-matrix counts | `>= 1,000` |

For each library, RNA and ATAC total counts are transformed as `log1p(c)`.  The
median `m` and unscaled median absolute deviation `d = median(abs(x - m))` are
computed separately for the two modalities.  A cell passes the count-QC layer
when it satisfies all four hard bounds and `x >= m - 5*d` in both modalities.
The upper rule `x > m + 5*d` produces `high_rna_counts` and
`high_atac_counts` flags.  High-count flags do not remove cells.

The core API accepts cell-by-feature matrices with cells in rows.

```python
import sys
sys.path.insert(0, "pipelines/01_pairing_and_qc")
from qc_core import cell_count_metrics, apply_count_qc

metrics = cell_count_metrics(rna_counts, native_atac_counts)
checked, mad_rules = apply_count_qc(metrics)
retained = checked["count_qc_pass"].to_numpy()
```

The same rule can be run on two sparse NPZ matrices with
`run_count_qc.py`.

```bash
python pipelines/01_pairing_and_qc/run_count_qc.py \
  --rna rna.npz --atac native_atac.npz --output count_qc.tsv
```

For source-row verification, `audit_joint_pairing_rows.py` compares canonical
sparse RNA and ATAC rows with the archived joint object and writes one JSON
record per library.  Concurrent workers use `filelock.FileLock` with a zero
second timeout.  A busy library is skipped, and no no-op lock fallback is used.

```bash
python pipelines/01_pairing_and_qc/audit_joint_pairing_rows.py \
  selected_libraries.tsv pairing_audit/ --root /path/to/resource
```

`matrix_qc_mito.py` computes mitochondrial RNA fractions from the native feature
axis.  `matrix_qc_promoter.py` computes native ATAC fractions over RefSeq TSS
windows of `+-2 kb`, using the pinned eight-assembly reference tables.  These
metrics are summaries after count QC and do not introduce a universal
mitochondrial, TSS-enrichment or doublet exclusion rule.

### Optional Scrublet annotations

`run_scrublet` in `qc_core.py` wraps Scrublet `0.2.3` with the manuscript
settings.  It runs independently for each library after count QC, with two
simulated doublets per observed cell, expected doublet rate `0.10`, 30 PCs and
random seed `1`.  Its output uses the release encoding `1` for positive,
`0` for assessed negative and `-1` for no automatic threshold.  The
`keep_if_excluding_doublets` mask excludes only positive calls, so unassessed
cells remain available.  Scrublet calls are annotations and do not alter the
canonical retained-cell population.

Use `attach_scrublet_annotations(cell_table, annotations)` before writing the
companion metadata.  It requires unique `cell_id` and `source_row` keys and
checks that Scrublet rows remain aligned with the retained cell order.

Install `scrublet==0.2.3` before calling this function.  The release does not
silently substitute a heuristic when Scrublet is unavailable.

## ref40 ATAC projection

`pipelines/02_atac_projection/ref40_projection.py` contains the independent
projection verifier.  The standard rule is `ref40_mean_20261217`.

1. Coordinates are zero-based, half-open intervals in the target assembly.
2. A source peak is linked to every reference interval for which
   `overlap_bp / reference_interval_length >= 0.40`.
3. For each cell and target interval, the projected value is the arithmetic
   mean across all linked source peaks.  Zero-valued source peaks remain in the
   denominator.
4. A source peak may fan out to multiple targets.  A target may receive more
   than one source peak.

The audited parquet map can be checked directly.  If source and reference BED
tables are available, supplying both to `validate_edge_table` recomputes the
interval-overlap map and requires the edge sets to be identical.

```python
import sys
sys.path.insert(0, "pipelines/02_atac_projection")
from ref40_projection import validate_edge_table, validate_sparse_mean

edges, audit = validate_edge_table(
    mapping, source_peaks=native.shape[1], reference_intervals=n_reference,
    source_intervals=source_bed, target_intervals=reference_bed,
)
validate_sparse_mean(native, projected, edges, n_reference)
```

For a command-line check, use `validate_ref40_projection.py`.

```bash
python pipelines/02_atac_projection/validate_ref40_projection.py \
  --native native.npz --projected projected.npz \
  --mapping source_to_reference.parquet --n-reference 1657194 \
  --source-bed native_peaks.bed --reference-bed hg38_cpeaks.bed \
  --liftover-input hg38 --liftover-target hg38
```

The release verifier does not execute UCSC liftOver.  The 20 projection-stage
assembly conversions in the manuscript used archived UCSC liftOver records
with `minMatch=0.95`, and 17 additional libraries carry archived upstream
conversion counts.  `annotate_liftover` reports `hg19_to_hg38` or
`mm39_to_mm10`, the archived status, entering and failed peak counts and the
loss fraction.  It reports `none` for direct target-assembly coordinates.  An
unknown assembly pair raises an error instead of being labelled direct.

`pbmc_projection_intersection.py` keeps the two-stage audit explicit.  Its
`select` command stores paths from the manifest under
`--projection-prefix` (default `07_resource/scmora_projection_ref40_20261217`)
and its `measure` command accepts `--cell-resource` (default `07_resource/v1`)
for a staged resource bundle.

`projection_qc.py` performs the full release audit over the human hg38 cPeak
and mouse mm10 cCRE packages.  It validates map bounds, fan-out, structural
coverage, projected CSR shape and signal totals.  The worker mode uses the
same `filelock.FileLock` mechanism as the pairing audit.

The default data layout is `root/07_resource` plus
`root/05_metadata/scmora_accessions/libraries.tsv`.  Use `--resource-dir`,
`--registry`, `--native-manifest` and `--liftover-replay` when staging these
inputs elsewhere.

## Tests

The independent small tests exercise the four hard bounds, 5-MAD flags,
interval mapping, sparse mean semantics and liftOver provenance reporting.

```bash
pytest -q pipelines/01_pairing_and_qc/tests pipelines/02_atac_projection/tests
```

The sparse projection test is skipped when SciPy is absent.  Full matrix audits
also require `numpy`, `pandas`, `scipy`, `pyarrow`, `h5py`, `threadpoolctl` and
`filelock`.  Scrublet tests and runs additionally require `scrublet==0.2.3`.
