# Figure 2D | Major-class RNA expression and promoter accessibility in scMORA

**Release** — scMORA canonical reuse, 2026-11-09. The discovery universe comprises 1,520 deduplicated libraries and 9,608,137 retained paired cells. Figure 2D now estimates within-library contrasts for 16 prespecified markers. The historical class-wise heatmap tables remain available for comparison.

## Eligibility and denominators

Screen all 1,520 libraries. Use mammals with a frozen one-to-one marker mapping to human and a compatible native-assembly promoter annotation in the designated reference snapshots. The supported assemblies were hg19, hg38, mm10, mm39, rn7, rheMac10, felCat9 and bosTau9. Require a verified zero-based half-open ATAC coordinate convention and no flagged reference conflict. For the three cat and one cattle library use the previously curated assembly accessions in `source_tables/glial_extension/selected_new_libraries.tsv` to resolve inconsistent text in the release catalog. RNA uses the native feature identity and does not require the RNA and ATAC assemblies to carry identical release names.

Count retained, marker-supported or broad-supported cells within each library and major class. Keep library–class groups with at least 50 cells, then select the eight major classes represented in the largest numbers of reference-compatible libraries. Rank classes before inspecting molecular profiles. Keep B and T cells as separate catalog classes. Thresholds apply per class within a library.

| Stage | Libraries |
| --- | ---: |
| Catalog | 1,520 |
| Reference-compatible | 1,370 |
| With a qualifying selected class | 1,274 |
| With a jointly measurable marker in at least one qualifying class | 1,274 |

The union contributing to at least one tile contains **6,480,468 unique library-assigned retained cells**, **209 studies** and **6 species**. Species (contributing libraries): Bos taurus (1), Felis catus (3), Homo sapiens (832), Macaca mulatta (13), Mus musculus (393), Rattus norvegicus (32). A specific tile draws on 4–637 libraries, depending on native feature coverage. The all-library screen, per-library values and untransformed tile medians with library/study/species/cell counts accompany this figure. Cell counts for different genes overlap; do not sum tile denominators.

## Markers and native features

The 16 marker identities in `marker_panel.json` were fixed before inspecting these heatmaps. External marker records were taken from the human and mouse PanglaoDB marker collection; `external_marker_records.tsv` preserves all source records for the selected genes, including labels outside their target class. For example, AQP4 and PLP1 represent different glial lineages. A broad class can contain cells without its displayed markers. See [PanglaoDB marker records](https://panglaodb.se/markers.html) and [Franzén et al., 2019](https://doi.org/10.1093/database/baz046).

Human markers are matched by identity. The Mouse Genome Informatics HOM_MouseHumanSequence release provides mouse mappings for homology groups containing a single human and single mouse symbol. For rat, cat, cattle and rhesus macaque require a single Ensembl BioMart ortholog_one2one entry. Prefer a unique native RNA symbol; also recognize exact stable Ensembl identifiers, including version-suffixed feature IDs. Mouse stable IDs are joined to the mapped mouse symbols using concordant native feature annotations. Ensembl mappings, frozen promoter annotations, and the two source catalog tables are fingerprinted in the reproduction directory. Orthology is a gene-level relationship; cell-class specificity across species was not assumed to be identical.

ATAC uses native released peak-layer counts. For each gene and compatible assembly, take all UCSC refGene or ncbiRefSeq transcript TSSs on numbered chromosomes, X or Y. For half-open intervals the plus-strand TSS is txStart and the minus-strand TSS is txEnd minus 1. Select distinct native peaks intersecting the union of ±2,000-bp windows (inclusive limits). A peak overlapping several transcript windows contributes once to that gene. The signal measures promoter-associated accessibility; fragments, basewise coverage, distal peaks and an inferred gene-activity model are not used.

## Class measurements and historical aggregation

The website's on-demand feature cache does not cover the release. For each eligible library–class group the two native H5MU count layers were evaluated on the same retained cell IDs. Within each modality compute log(1 + 10,000 × sum of target counts / sum of all modality counts in those cells). This is pseudobulk depth normalization. A missing or ambiguous RNA feature or absence of native promoter peaks yields NA for that modality. A mapped assay target with a zero count retains the observed zero.

For each class and gene restrict both assays to the same libraries where both values exist. Take the median over libraries independently per modality, giving each library one vote. Standardize those medians by gene across eligible classes for each modality separately, using sample standard deviation. Tiles with fewer than three libraries or zero row variance are missing; hue intensity saturates at −2 and +2 for display. Numerical tables retain uncapped Z-scores. Different classes can draw on different studies and tissues. These are descriptive values, without donor-, study- or species-balancing. Species and tissue composition and differences in native peak availability can influence comparisons.

## Recorded annotation overlap and sensitivity

RNA-derived labels and published canonical markers can overlap. In each library–class, screen supporting genes, chosen evidence, candidate evidence and archived differential genes from qualifying annotation clusters for these marker symbols (case-insensitive, whole symbols). All 16 markers occur in the archived evidence for at least one library–class combination. For a sensitivity analysis, omit each library–class–gene combination in which the marker was recorded, then recalculate both heatmaps using the same rules. The sensitivity plot has 1 missing tiles per modality. A target with insufficient data is excluded from that row's expected-class comparison. The symbol-based overlap audit cannot recover unarchived features or guarantee that labels are independent; the analysis quantifies molecular concordance, not cell annotation accuracy. Library classes with no independent author annotations stay eligible for the descriptive main map.

| Unique maximum in the expected class | RNA markers | ATAC markers |
| --- | ---: | ---: |
| All eligible observations | 16/16 | 16/16 |
| Excluding recorded library–class–gene reuse | 9/15 | 14/15 |

These denominators count markers with a measurable target class and at least one other measurable class. Per-marker outcomes are in `marker_class_maxima.tsv`.

## Reproduction

For the current paired analysis, run `within_library_markers.py` followed by `render_figure_s4.py` under [the paper code directory](../../../pipelines/03_annotation_validation). Both use the released measurements and retain the existing Fig. 2A–C design. [The S4 methods](../../figures/supplementary/figs4_assets) define the controls, inclusion rules and effect intervals. The numbered steps below describe how the underlying measurements and historical heatmap were generated.

1. In a working directory containing the scripts, run `python d_prepare.py OUTPUTS_ROOT` against the canonical catalog and R11 evidence. The resulting screening tables, marker panel and overlap flags are bundled.
2. On the project server in that directory run `python d_mouse_axis.py`, `python d_compute.py 24`, `python d_merge.py` and `python d_audit.py`. Start with an empty `part` directory for a fresh calculation. The native-matrix and reference roots are declared at the top of the scripts. The independent audit selects one human T-cell group and checks the raw RNA and ATAC CSR rows, denominators, peak interval matches and cell barcodes; its numeric results are in `audit.log`.
3. Transfer `marker_measurements.tsv.gz` and `orthology.tsv` alongside the preparation inputs and frozen PanglaoDB file. To use the released results directly, use `library_class_marker_measurements.tsv.gz` as the source of the ten original columns (dataset_id, species, study, class, cells, gene, rna_features, atac_peaks, rna, atac).
4. Run `python d_render.py OUTPUTS_ROOT`. This uses the previous A–C SVG from the project archive, the existing Figure 2 caption template, Microsoft Edge via Playwright, and Poppler. The output is an editable vector SVG and a one-page portrait A4 PDF. Numeric computation requires h5py, NumPy, pandas and pyarrow. The old author-agreement figure is kept in `previous_author_comparison`.
