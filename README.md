# scMORA

scMORA is a source-traceable multi-species resource for paired single-cell RNA and ATAC profiles. This release is organised around the five code modules used in the manuscript and keeps public examples separate from internal deployment material.

## Release contents

| Directory | Manuscript role |
|---|---|
| `loaders/` | Python and R loading examples for sparse Hugging Face exports, H5MU objects and the REST API |
| `pipelines/` | Pairing, count QC, 5-MAD checks, Scrublet checks, native mitochondrial and promoter fractions, ref40 projection QC and annotation validation |
| `analysis/glial_cross_species/` | Human and mouse discovery, six-species extension, macaque sensitivity and the rat *Trpm3* locus audit |
| `analysis/atac_to_rna_benchmark/` | The GSM8392674 ATAC-to-RNA ridge-regression benchmark used for Figure 5 |
| `figures/` | Main and supplementary figure scripts with lightweight source tables |

`portal/openapi.json` records the public API contract. The API example uses `https://www.scmora.cn` by default.

## Installation

The pinned Python versions used for the release are listed in `environment.yml` and `requirements.txt`. A minimal installation is

```bash
python -m pip install -r requirements.txt
```

## Quick start

The public data files are distributed through the [Hugging Face dataset release](https://huggingface.co/datasets/BGI-Hangzhou-OmicsAI/scMORA) and the scMORA portal. The current public repository identifier is `BGI-Hangzhou-OmicsAI/scMORA`. Keep the repository revision pinned in a formal release when archiving a paper version.

```python
from loaders.python.load_hf_npz import load_library
bundle = load_library(
    repo_id="BGI-Hangzhou-OmicsAI/scMORA",
    rna_file="libraries/SCMORA-L000523/SCMORA-L000523.rna.counts.npz",
    atac_file="libraries/SCMORA-L000523/SCMORA-L000523.atac.counts.npz",
    cells_file="libraries/SCMORA-L000523/SCMORA-L000523.cells.parquet",
    keep_if_excluding_doublets=True,
)
print(bundle["rna"].shape, bundle["atac"].shape, len(bundle["cells"]))
```

The manifest-driven form avoids repeating accession-prefixed filenames.

```python
from loaders.python.load_hf_npz import load_library_from_manifest
bundle = load_library_from_manifest("SCMORA-L000523", manifest_file="manifest.tsv", repo_id="BGI-Hangzhou-OmicsAI/scMORA", keep_if_excluding_doublets=True)
```

A local unpacked library uses the same loader.

```python
from loaders.python.load_hf_npz import load_library
bundle = load_library(local_dir="/path/to/library", keep_if_excluding_doublets=True)
```

A portal H5MU object can be read with

```python
from loaders.python.load_h5mu import load_h5mu
mdata = load_h5mu("/path/to/library.h5mu", keep_if_excluding_doublets=True)
```

The REST example is read-only.

```python
from loaders.python.query_rest_api import get_summary, get_library_overview
summary = get_summary()
overview = get_library_overview("Homo_sapiens__GSE272082__GSM8392674_NIH01")
```

The R entry point reads the same unpacked CSR-array layout. It uses `RcppCNPy`, `Matrix`, `arrow` and `jsonlite`, and can query the API through `query_scmora_api()`.

## Projection and provenance conventions

The standard human and mouse ATAC projection is the `ref40_mean` release. A source peak is assigned to a reference interval when the overlap length divided by the reference interval length is at least 40 percent. A cell-level reference value is the arithmetic mean over all qualifying source peaks, including zero counts. The public manifest records the projection release, feature space, threshold and aggregation rule for each library.

The portal H5MU files are convenient paired objects and may carry a legacy projection version. Scripts and tables identify the projection release explicitly so that results are not silently mixed.

## Figure reproduction

The script-to-figure mapping is in `docs/FIGURE_REPRODUCIBILITY.md`. Main figures are `figures/main/fig1_assemble.py`, `fig2_render.py`, `fig3_portal.py`, `fig4_glial.py` and `fig5_benchmark.py`. Supplementary scripts are in `figures/supplementary/`.

The Figure 5 benchmark can be run after the fixed GSM8392674 snapshot has been published as a small release asset and downloaded into `analysis/atac_to_rna_benchmark/data`. The current scMORA Hugging Face tree exposes the library NPZ/Parquet files, while this separate benchmark snapshot is still a publication input. The downloader accepts the final public repository identifier and an optional path prefix.

```bash
python analysis/atac_to_rna_benchmark/download_example.py --repo-id BGI-Hangzhou-OmicsAI/scMORA --prefix benchmarks/GSM8392674
python analysis/atac_to_rna_benchmark/run_example.py --root analysis/atac_to_rna_benchmark
```

On the frozen local GSM8392674 snapshot used for the manuscript, this workflow produced a median gene Pearson correlation of 0.426 and a median cell Pearson correlation of 0.637. The downloaded asset must contain the files listed in `analysis/atac_to_rna_benchmark/download_example.py` under the selected prefix.

Publication details for the separate snapshot asset, including its staging archive checksum, are in `docs/BENCHMARK_RELEASE.md`.

## Data policy

Large matrices, H5MU files, NPZ arrays and Parquet blocks are downloaded from the public data hosts. The repository contains code, small source tables, an API schema and the benchmark metadata needed to document the calculations. Internal server paths, deployment scripts, tokens and manuscript drafts are excluded.

The glial workflows require the corresponding public resource bundle and reference files. Set `SCMORA_RESOURCE_ROOT` and, when needed, `SCMORA_REPORT_ROOT` before running those workflows. The scripts no longer contain an institutional filesystem path.

## Citation and release status

`CITATION.cff` provides the software metadata. The repository URL and Zenodo DOI should be filled after the public repository and Release tag are created. The current directory is a clean release staging tree.
