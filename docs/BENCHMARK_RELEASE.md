# Figure 5 benchmark asset

The Figure 5 example uses a fixed GSM8392674 single-library snapshot. The large
arrays are kept outside the code repository and should be published as a small
dataset asset alongside the tagged code release.

The staging archive is named
`scMORA_benchmark_snapshot_GSM8392674_1.0.0.zip`. Its SHA-256 is
`b2debbc4b02040d699e21a1884f6b8d2dfaba48aa7ca48e6f626da7af811c47a`.

Upload the files below the repository prefix `benchmarks/GSM8392674/`. The
download command in the root README then copies them into the local benchmark
directory.

```bash
python analysis/atac_to_rna_benchmark/download_example.py \
  --repo-id BGI-Hangzhou-OmicsAI/scMORA \
  --prefix benchmarks/GSM8392674
python analysis/atac_to_rna_benchmark/run_example.py \
  --root analysis/atac_to_rna_benchmark
```

The required files are listed in
`analysis/atac_to_rna_benchmark/download_example.py`. The asset also includes
the cell-type arrays and `SHA256SUMS.json` for independent integrity checks.
