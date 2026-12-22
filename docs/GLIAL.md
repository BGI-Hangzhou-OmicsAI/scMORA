# Glial cross-species reproduction

The release keeps the glial calculations in three layers.

- `source_tables/glial_discovery/` contains the five-study human and mouse discovery tables.
- `source_tables/glial_extension/` contains the rat, cat, cow and macaque extension tables.
- `source_tables/glial_sensitivity/` contains age, marker-exclusion, candidate-window and rat-locus sensitivity tables.

The lightweight verifier checks the central frozen denominators without opening an H5MU or sparse count matrix.

```bash
python analysis/glial_cross_species/verify_lightweight_results.py \
  --release-root . \
  --output glial_lightweight_verification.json
```

The current release passes the following checks.

| Check | Result |
|---|---:|
| Human and mouse joint preference genes | 268 |
| Strict genes shared across rat, cat and cow | 93 |
| Extension libraries | 8 |
| Fetal macaque libraries kept as a separate cohort | 2 |
| Rat *Trpm3* libraries | 2 |
| Rat *Trpm3* TSS sites | 2 |
| Frozen native-locus test rows | 276 |
| Frozen replication rows | 116 |

The strict five-species table requires complete RNA and ATAC calls for Rat, Cat and Cow. Fetal macaque is kept in the separate eight-library extension cohort and is not folded into the five-species strict denominator.

## Figure commands

Figure 4 can be rendered from the lightweight tables. The output variables keep generated files outside the repository.

```powershell
$env:SCMORA_RELEASE_ROOT = (Get-Location).Path
$env:SCMORA_GLIAL_ANALYSIS_TABLES = Join-Path $env:SCMORA_RELEASE_ROOT 'source_tables/glial_extension'
$env:SCMORA_GLIAL_DISCOVERY_TABLES = Join-Path $env:SCMORA_RELEASE_ROOT 'source_tables/glial_discovery'
$env:SCMORA_GLIAL_SUPPORT = Join-Path $env:SCMORA_RELEASE_ROOT 'figures/main/fig4_assets/supporting_info'
$env:SCMORA_FIGURE_OUTPUT_DIR = Join-Path $env:TEMP 'scmora_fig4/figures'
$env:SCMORA_FIGURE_SUPPORT_DIR = Join-Path $env:TEMP 'scmora_fig4/supporting_info'
python figures/main/fig4_glial.py
```

Supplementary Figure S5 uses the same release tables and the frozen rat-locus summaries.

```powershell
$env:SCMORA_S5_ROOT = Join-Path $env:TEMP 'scmora_s5'
$env:SCMORA_GLIAL_ANALYSIS_TABLES = Join-Path (Get-Location) 'source_tables/glial_extension'
$env:SCMORA_GLIAL_SENSITIVITY_TABLES = Join-Path (Get-Location) 'source_tables/glial_sensitivity'
$env:SCMORA_GLIAL_SUPPORT = Join-Path (Get-Location) 'figures/main/fig4_assets/supporting_info'
python figures/supplementary/figs5_render.py
```

The S5 renderer can draw transcript spans from the frozen `TRPM3_rn7_transcripts.tsv` table. If an exact rn7 annotation bundle is available, set `SCMORA_GLIAL_REFERENCE_ROOT` to use exon-level outlines.

## Matrix-level rat locus permutation

The original rat locus script uses 20,000 label permutations per tested peak, with seed `20261207`. The release contains the resulting native-locus and replication tables. The lightweight verifier records this declared setting and checks the two TSS sites, two rat libraries and frozen row counts. A numerical replay of the 20,000 permutations still requires the raw rat RNA and ATAC matrices, because the frozen summary tables do not contain the cell-level residual vectors.

`fig4_core_analysis.py` and the extension quantifiers likewise require the public resource bundle when raw profiles or reference annotations are requested. Their input and output roots are controlled with `SCMORA_*` environment variables.
