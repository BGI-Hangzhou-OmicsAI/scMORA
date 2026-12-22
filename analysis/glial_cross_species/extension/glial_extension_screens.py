"""Reproduce Fig. 4 screen comparisons from archived quantitative profiles.

Run with Python, pandas, numpy and pyarrow. All paths are relative to this file.
The screen groups partition the RNA-positive discovery genes. "RNA alone"
means that only the RNA criterion passed; it excludes the "RNA+ATAC" genes.
Both extension endpoints use the discovery RNA class as their fixed target.
RNA-margin bins are [0.15, 0.30], (0.30, 0.50] and (0.50, infinity).
Expression and detection bins use pooled discovery-side medians in the 593
eligible candidates, with ties assigned to the low bin. The RNA measure is
mean log1p counts per 10,000 RNA counts. ATAC detection is the fraction of
cells with positive counts in peaks overlapping the gene's TSS windows.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER = RELEASE_ROOT / "source_tables"
DISCOVERY = RELEASE_ROOT / "source_tables" / "glial_discovery"
TABLES = Path(os.environ.get("SCMORA_GLIAL_SCREEN_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
OUT = Path(os.environ.get("SCMORA_GLIAL_SCREEN_OUTPUT", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
SPECIES = {"Rattus_norvegicus": "rat", "Felis_catus": "cat", "Bos_taurus": "cow"}
CLASSES = ["Astrocyte", "Oligodendrocyte", "OPC"]
THRESHOLDS = {"rna": 0.15, "atac": 0.10}


def read(path):
    return pd.read_csv(path, sep="\t")


def write(frame, name):
    frame.to_csv(OUT / name, sep="\t", index=False, float_format="%.12g")


def score_screens():
    pref = read(DISCOVERY / "gene_preference_all_studies.tsv").set_index("human_symbol", verify_integrity=True)
    background = read(TABLES / "five_species_assessable_background.tsv").human_symbol
    joint = "both_modalities_same_preference_all_studies"
    assert len(background) == background.nunique() == 3662
    assert pref[joint].sum() == 268
    pref = pref.loc[background]
    hits = pref.loc[pref.rna_preference_shared_all_5_studies]
    genes = pd.DataFrame(index=hits.index)
    genes["cell_class"] = hits.GSE193688_rna_preferred_type
    genes["screen"] = np.where(hits[joint], "RNA+ATAC", "RNA alone")
    margins = hits.filter(regex="_rna_relative_margin$")
    assert margins.shape[1] == 5 and margins.notna().all().all()
    genes["min_discovery_rna_margin"] = margins.min(axis=1)
    genes["margin_bin"] = pd.cut(genes.min_discovery_rna_margin, [0.15, 0.30, 0.50, np.inf],
                                 labels=["0.15-0.30", "0.30-0.50", ">0.50"], include_lowest=True)
    profiles = read(TABLES / "new_species_mean_profiles.tsv")
    profiles = profiles[profiles.human_symbol.isin(genes.index)]
    for mod, cutoff in THRESHOLDS.items():
        species_hits = []
        for sp, label in SPECIES.items():
            data = profiles.loc[profiles.species.eq(sp) & profiles.modality.eq(mod)]
            assert data.eligible_both.all()
            x = data.pivot(index="human_symbol", columns="cell_type", values="mean_log1p").loc[genes.index, CLASSES]
            assert x.notna().all().all()
            ranks = np.sort(x.to_numpy(), axis=1)
            margin = (ranks[:, -1] - ranks[:, -2]) / np.maximum(ranks[:, -1], 1e-12)
            winner = x.idxmax(axis=1)
            genes[f"{label}_{mod}_winner"] = winner
            genes[f"{label}_{mod}_margin"] = margin
            species_hits.append(winner.eq(genes.cell_class) & (margin >= cutoff))
        genes[f"{mod}_strict"] = np.logical_and.reduce(species_hits)
    genes["joint_strict"] = genes.rna_strict & genes.atac_strict
    strict = read(TABLES / "five_species_93_genes.tsv")
    joint_genes = genes[genes.screen.eq("RNA+ATAC") & genes.joint_strict]
    assert set(joint_genes.index) == set(strict.human_symbol)
    return genes


def discovery_abundance(genes):
    """Average over three classes, then libraries in a study, then five studies."""
    cols = ["dataset_id", "study_id", "human_symbol", "cell_type", "rna_mean_log1p", "atac_detected_fraction"]
    profiles = []
    selected = read(DISCOVERY / "selected_libraries.tsv")
    for did in selected.dataset_id:
        frame = pd.read_parquet(DISCOVERY / "profiles" / f"{did}.parquet", columns=cols)
        frame = frame[frame.cell_type.isin(CLASSES)]
        if frame.cell_type.nunique() == len(CLASSES):
            profiles.append(frame[frame.human_symbol.isin(genes.index)])
    frame = pd.concat(profiles)
    assert frame.dataset_id.nunique() == 37 and frame.study_id.nunique() == 5
    values = ["rna_mean_log1p", "atac_detected_fraction"]
    libraries = frame.groupby(["study_id", "dataset_id", "human_symbol"])[values].mean()
    studies = libraries.groupby(["study_id", "human_symbol"]).mean()
    assert studies.groupby("human_symbol")[values].count().eq(5).all().all()
    result = studies.groupby("human_symbol").mean().add_prefix("discovery_")
    genes = genes.join(result, validate="one_to_one")
    assert genes[result.columns].notna().all().all()
    # Split at pooled medians before inspecting extension outcomes. Includes ties in low.
    rna_high = genes.discovery_rna_mean_log1p > genes.discovery_rna_mean_log1p.median()
    atac_high = genes.discovery_atac_detected_fraction > genes.discovery_atac_detected_fraction.median()
    genes["expression_detection_bin"] = [
        f"RNA {'high' if r else 'low'} / ATAC {'high' if a else 'low'}" for r, a in zip(rna_high, atac_high)
    ]
    return genes


def summarize(genes):
    parts = []
    for name, column in [("overall", "overall"), ("cell_class", "cell_class"),
                         ("min_rna_margin", "margin_bin"), ("expression_detection", "expression_detection_bin")]:
        grouped = genes.assign(overall="all").groupby([column, "screen"], observed=True)
        table = grouped.agg(genes=("cell_class", "size"), joint_strict=("joint_strict", "sum"),
                            rna_strict=("rna_strict", "sum"), median_min_rna_margin=("min_discovery_rna_margin", "median"))
        for endpoint in ["joint", "rna"]:
            table[f"{endpoint}_fraction"] = table[f"{endpoint}_strict"] / table.genes
        table = table.reset_index().rename(columns={column: "level"})
        table.insert(0, "stratum", name)
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def audit_libraries():
    strict = read(TABLES / "five_species_93_genes.tsv")[["human_symbol", "expected_type"]]
    libs = read(TABLES / "library_gene_preferences.tsv")
    libs = libs[libs.species.isin(SPECIES)].merge(strict, on="human_symbol", validate="many_to_one")
    ids = libs[["dataset_id", "species"]].drop_duplicates()
    assert len(ids) == 6
    all_rows = strict.merge(ids, how="cross").merge(libs, how="left", validate="one_to_one")
    all_rows["assessable"] = all_rows.rna_margin.notna() & all_rows.atac_margin.notna()
    same = all_rows.rna_preferred_type.eq(all_rows.expected_type) & all_rows.atac_preferred_type.eq(all_rows.expected_type)
    direction = same & all_rows.rna_margin.gt(0) & all_rows.atac_margin.gt(0)
    strict_hit = same & all_rows.rna_margin.ge(0.15) & all_rows.atac_margin.ge(0.10)
    all_rows["joint_direction"] = direction.astype("boolean").where(all_rows.assessable)
    all_rows["joint_strict"] = strict_hit.astype("boolean").where(all_rows.assessable)
    counts = all_rows.groupby("human_symbol")[["assessable", "joint_direction", "joint_strict"]].sum()
    assert counts.eq(6).sum().tolist() == [87, 72, 62]
    return all_rows.drop(columns="expected_program").sort_values(["human_symbol", "dataset_id"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    genes = discovery_abundance(score_screens())
    write(genes.reset_index(), "genes.tsv")
    write(summarize(genes), "screen_replication.tsv")
    write(audit_libraries(), "core93_per_library.tsv")
    for field in ["discovery_rna_mean_log1p", "discovery_atac_detected_fraction"]:
        print(field, "median", genes[field].median())


if __name__ == "__main__":
    main()
