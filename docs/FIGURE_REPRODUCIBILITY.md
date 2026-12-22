# Figure reproducibility map

The table maps manuscript figures to the public entry points and their lightweight inputs.

| Figure | Entry point | Main inputs |
|---|---|---|
| Figure 1 | `figures/main/fig1_assemble.py` | `fig1_assets/`, `source_tables/library_manifest.tsv` |
| Figure 2 | `figures/main/fig2_render.py` | `fig2_assets/`, marker and QC tables |
| Figure 3 | `figures/main/fig3_portal.py` | portal screenshots supplied by the user, `portal/openapi.json` |
| Figure 4 | `figures/main/fig4_glial.py` and `analysis/glial_cross_species/` | glial discovery and extension tables, public resource/reference bundle |
| Figure 5 | `figures/main/fig5_benchmark.py` and `analysis/atac_to_rna_benchmark/run_example.py` | GSM8392674 benchmark arrays and split metadata |
| Supplementary Figure S1 | `figures/supplementary/figs1_render.py` | source tables for anatomy and library counts |
| Supplementary Figure S2 | `figures/supplementary/figs2_render.py` | QC and pairing summary tables |
| Supplementary Figure S3 | `figures/supplementary/figs3_render.py` | source tables supplied with the final manuscript |
| Supplementary Figure S4 | `figures/supplementary/figs4_render.py` | glial extension summary tables |
| Supplementary Figure S5 | `figures/supplementary/figs5_render.py` | glial sensitivity tables |
| Supplementary Figure S6 | `figures/supplementary/figs6_render.py` | ref40 projection QC and PBMC intersection tables |
| Supplementary Figure S7 | `figures/supplementary/figs7_render.py` | PBMC intersection and source metadata tables |

The rendering scripts write outputs to a user-selected directory or to a local `figures/` directory. They do not copy files to an institutional output tree.


## Required external inputs

Figure 1 and the Figure 5 benchmark have lightweight assets in this release. Figure 3 requires the portal screenshot crops used by the vector compositor. S1–S3 require `SCMORA_CATALOG_PATH` and, for S1, `SCMORA_SUMMARY_JSON`. S4 requires the marker-profile table and the Figure 2 support SVG. S5 requires the public glial tables. An `rn7` reference bundle enables exon-level outlines, while the frozen `TRPM3_rn7_transcripts.tsv` table provides the documented fallback. S6 and S7 require the projection and intersection tables under `source_tables/`. These inputs are described explicitly so a fresh checkout fails with a useful message instead of silently selecting a local path.
