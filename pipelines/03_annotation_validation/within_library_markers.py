"""Build Figure 2D/S4 paired contrasts from the archived measurement-level table."""
import os
from pathlib import Path
import numpy as np
import pandas as pd


RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
SOURCE = Path(os.environ.get("SCMORA_MARKER_PROFILE_DIR", str(RELEASE_ROOT / "source_tables" / "marker_profiles"))).resolve()
TABLES = Path(os.environ.get("SCMORA_MARKER_TABLE_OUTPUT", str(RELEASE_ROOT / "source_tables" / "paper"))).resolve()
TABLES.mkdir(parents=True, exist_ok=True)
HUMAN_MOUSE = ["Homo_sapiens", "Mus_musculus"]
MODALITIES = ["rna", "atac"]


def paired_values(rows, meta, marker_targets):
    rows = rows.assign(target=rows.gene.map(marker_targets))
    keys = ["dataset_id", "study", "species", "gene", "target"]
    target = rows[rows["class"].eq(rows.target)].set_index(keys)
    other = rows[rows["class"].ne(rows.target)].sort_values("class").groupby(keys)
    stats = other[MODALITIES].agg(["mean", "max"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    stats["other_classes"] = other["class"].agg("|".join)
    stats["n_other"] = other.size()
    pairs = target[["cells", *MODALITIES]].join(stats, how="inner").reset_index()
    pairs["library_accession"] = pairs.dataset_id.map(meta)
    assert pairs.library_accession.notna().all()
    for modality in MODALITIES:
        for comparator in ["mean", "max"]:
            pairs[f"{modality}_minus_{comparator}"] = pairs[modality] - pairs[f"{modality}_{comparator}"]
    return pairs


def cluster_ci(values, clusters, rng):
    # Resample distinct GSEs with replacement and retain every library of each selected GSE.
    if len(np.unique(clusters)) < 2:
        return np.nan, np.nan
    idx = np.argsort(values)
    values = values[idx]
    _, group = np.unique(clusters[idx], return_inverse=True)
    size = group.max() + 1
    medians = []
    for _ in range(10):
        counts = rng.multinomial(size, np.full(size, 1/size), size=200)
        ranks = counts[:, group].cumsum(axis=1)
        n = ranks[:, -1]
        low = (ranks > ((n - 1) // 2)[:, None]).argmax(axis=1)
        high = (ranks > (n // 2)[:, None]).argmax(axis=1)
        medians.extend((values[low] + values[high]) / 2)
    return np.quantile(medians, [.025, .975])


def summarize(pairs, targets, species_names):
    records = []
    rng = np.random.default_rng(20261210)
    for scope, sub in pairs.groupby("scope", sort=False):
        hm = sub.species.isin(HUMAN_MOUSE)
        strata = {"All": sub, "Human and mouse": sub[hm], "Other mammals": sub[~hm]}
        strata.update({sp: sub[sub.species.eq(sp)] for sp in species_names})
        for name, subset in strata.items():
            for gene, target in targets.items():
                g = subset.loc[subset.gene.eq(gene)]
                for modality in MODALITIES:
                    for comp in ["mean", "max"]:
                        v = g[f"{modality}_minus_{comp}"].to_numpy()
                        quantiles = np.quantile(v, [.25,.5,.75]) if len(v) else [np.nan]*3
                        # Confidence intervals accompany the pooled library estimates. Other strata are descriptive.
                        conf = cluster_ci(v, g.study.to_numpy(), rng) if name == "All" else (np.nan, np.nan)
                        studies = g.study
                        records.append([scope,name,gene,target,modality,comp,len(v),
                                        int((v>0).sum()),int((v==0).sum()),studies.nunique(),
                                        studies[v>0].nunique(),np.mean(v>0) if len(v) else np.nan,
                                        *quantiles,*conf])
    return pd.DataFrame(records, columns=["scope","stratum","gene","target","modality","comparator",
        "libraries","positive_libraries","tied_libraries","studies","studies_with_positive_library",
        "positive_fraction","q25","median","q75","gse_bootstrap_low","gse_bootstrap_high"])


def main():
    measurements = pd.read_csv(SOURCE/"library_class_marker_measurements.tsv.gz", sep="\t")
    assert not measurements.duplicated(["dataset_id","gene","class"]).any()
    assert measurements.overlap.equals(measurements[["chosen","candidate","archived_DE","support"]].any(axis=1))
    m = measurements[measurements.measurable].copy()
    assert m[MODALITIES].notna().all().all()
    audit = pd.read_csv(SOURCE/"marker_class_maxima.tsv",sep="\t")
    targets = audit[["gene","expected_class"]].drop_duplicates().set_index("gene").expected_class
    meta_path = Path(os.environ.get("SCMORA_LIBRARY_COVERAGE_TABLE", str(RELEASE_ROOT / "source_tables" / "paper" / "matrix_qc_library_coverage.tsv"))).resolve()
    if not meta_path.is_file():
        raise FileNotFoundError(f"Set SCMORA_LIBRARY_COVERAGE_TABLE to a library coverage table. Missing {meta_path}")
    meta = pd.read_csv(meta_path, sep="\t").set_index("dataset_id")
    species = sorted(m.species.unique())
    pairs = pd.concat([paired_values(r, meta.library_accession, targets).assign(scope=key)
                       for key,r in [("all",m),("excluded_overlap",m[~m.overlap])]], ignore_index=True)
    pairs.to_csv(TABLES/"Table_S_marker_paired_libraries.tsv.gz",sep="\t",index=False)
    b_and_t = m[m.gene.eq("CD79A") & ~m.overlap & m["class"].isin(["B cell","T cell"])]
    bt = b_and_t.pivot(index=["dataset_id","study","species"],columns="class",values=["atac","cells"]).dropna()
    bt.columns = [f"{metric}_{cls[0].lower()}" for metric,cls in bt.columns]
    bt = bt.reset_index().assign(b_minus_t=lambda d: d.atac_b-d.atac_t)
    bt["library_accession"] = bt.dataset_id.map(meta.library_accession)
    assert len(bt)==14 and bt.b_minus_t.gt(0).sum()==12
    bt[["cells_b","cells_t"]] = bt[["cells_b","cells_t"]].astype(int)
    bt.sort_values("library_accession")[["library_accession","dataset_id","study","species","cells_b",
        "cells_t","atac_b","atac_t","b_minus_t"]].to_csv(
        (lambda out: (out.mkdir(parents=True, exist_ok=True), out / "S4_CD79A_paired_libraries.tsv")[1])(Path(os.environ.get("SCMORA_S4_SUPPORT_OUTPUT", str(RELEASE_ROOT / "source_tables" / "paper")))),sep="\t",index=False)
    summary = summarize(pairs, targets, species)
    summary.to_csv(TABLES/"Table_S_marker_paired_effects.tsv",sep="\t",index=False)
    coverage=[]
    for sp in species:
        rows=m[m.species.eq(sp)]
        for cls, chunk in [("All",rows), *((cls,rows[rows["class"].eq(cls)]) for cls in sorted(targets.unique()))]:
            coverage.append((sp,cls,chunk.dataset_id.nunique(),chunk.study.nunique(),
                             chunk.drop_duplicates(["dataset_id","class"]).cells.sum()))
    pd.DataFrame(coverage,columns=["species","evaluable_class","libraries","studies","cells"]).to_csv(
        TABLES/"Table_S_marker_species_coverage.tsv",sep="\t",index=False)
    print(summary.query("stratum=='All' and gene=='CD79A'").to_string(index=False))


if __name__ == "__main__":
    main()
