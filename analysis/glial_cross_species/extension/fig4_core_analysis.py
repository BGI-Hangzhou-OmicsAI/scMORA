"""Source tables for Figure 4, using the archived discovery and extension cohorts."""
import os
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
OUT = Path(os.environ.get("SCMORA_GLIAL_OUTPUT", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
A = Path(os.environ.get("SCMORA_GLIAL_ANALYSIS_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
D = Path(os.environ.get("SCMORA_GLIAL_DISCOVERY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_discovery"))).resolve()
CLASSES = ["Astrocyte", "Oligodendrocyte", "OPC"]
EXAMPLES = {"SLC4A4":"Astrocyte", "PLP1":"Oligodendrocyte", "PDGFRA":"OPC",
            "AIFM3":"Astrocyte", "KSR2":"OPC"}
STUDIES = ["GSE193688","GSE212630","GSE272082","GSE267831","GSE276656"]

def read(directory,name):
    path = directory / "tables" / (name + ".tsv")
    if not path.is_file():
        path = directory / (name + ".tsv")
    return pd.read_csv(path, sep="\t")

def save(df,name):
    df.to_csv(OUT/(name+".tsv"),sep="\t",index=False,na_rep="NA")

def enrichment(fixed,background,core):
    gmt = Path(os.environ.get("SCMORA_GO_GMT", str(RELEASE_ROOT / "references" / "GO_Biological_Process_2025.gmt"))).resolve()
    manifest=json.loads((gmt.parent/"go_manifest.json").read_text())
    assert hashlib.sha256(gmt.read_bytes()).hexdigest()==manifest["sha256"]
    terms={}
    for line in gmt.read_text(encoding="utf-8").splitlines():
        name,_,*genes=line.split("\t")
        terms[name]=set(genes)
    groups=[("assessable_program","all",set(fixed.index),core),
            ("assessable_genes","all",background,core)]
    for cell in CLASSES:
        subset=set(fixed.index[fixed.expected_type==cell])
        groups.append(("assessable_program",cell,subset,subset&core))
        groups.append(("assessable_genes",cell,background,subset&core))
    results=[]
    for bg,label,universe,selected in groups:
        assert selected <= universe
        for term,members in terms.items():
            annotated=universe&members
            if not 3 <= len(annotated) <= min(500,len(universe)//2):
                continue
            hits=selected&annotated
            p=hypergeom.sf(len(hits)-1,len(universe),len(annotated),len(selected))
            results.append(dict(background=bg,group=label,term=term,N=len(universe),n=len(selected),
                                K=len(annotated),k=len(hits),fold=len(hits)*len(universe)/(len(selected)*len(annotated)),
                                p=p,hit_genes=";".join(sorted(hits))))
    tests=pd.DataFrame(results)
    for _,ix in tests.groupby("background").groups.items():
        tests.loc[ix,"q"]=multipletests(tests.loc[ix,"p"],method="fdr_bh")[1]
    tests=tests.sort_values(["background","group","q","p","term"])
    save(tests,"GO_BP_all_tests")
    save(tests.assign(significant=tests.q<.05).groupby(["background","group","N","n"],as_index=False)
         .agg(tested=("term","size"),significant=("significant","sum"),min_q=("q","min")),"GO_BP_summary")

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fixed=read(A,"five_species_fixed_program_genes").set_index("human_symbol")
    hist=read(D,"gene_preference_all_studies").set_index("human_symbol")
    strict=fixed.strict_same_preference_all_five_species
    keep={m:fixed.filter(regex=f"_{m}_preferred_type$").eq(fixed.expected_type,axis=0).all(axis=1)
          for m in ["rna","atac"]}
    both=keep["rna"]&keep["atac"]
    assert (both==fixed.same_preference_all_five_species).all()
    fixed["category"]=np.select([strict,both,keep["rna"],keep["atac"]],
                                ["strict","direction_only","RNA_only","ATAC_only"],default="neither")
    save(fixed.reset_index(),"five_species_166_gene_outcomes")
    counts=pd.crosstab(fixed.category,fixed.expected_type).reindex(["strict","direction_only","RNA_only","ATAC_only","neither"])
    counts["total"]=counts.sum(axis=1)
    assert counts.total.tolist()==[93,23,14,16,20]
    save(counts.reset_index(),"five_species_outcome_counts")
    background=set(read(A,"five_species_assessable_background").human_symbol)
    assert len(background)==3662 and set(fixed.index)<=background
    enrichment(fixed,background,set(fixed.index[strict]))
    margins=[]
    for g in [*EXAMPLES,"TRPM3"]:
        for mod in ["rna","atac"]:
            for s in STUDIES:
                margins.append((g,s,mod,hist.at[g,s+"_"+mod+"_preferred_type"],hist.at[g,s+"_"+mod+"_relative_margin"]))
            for s in ["Rat","Cat","Cow"]:
                margins.append((g,s,mod,fixed.at[g,s+"_"+mod+"_preferred_type"],fixed.at[g,s+"_"+mod+"_margin"]))
    save(pd.DataFrame(margins,columns=["human_symbol","study_or_species","modality","preferred_class","margin"]),"example_margins")
    means=read(A,"five_species_93_gene_heatmap").rename(columns={"species":"cohort"})
    means=means[means.human_symbol.isin(EXAMPLES)]
    libs=read(A,"cohort")
    for row in libs.query("species=='Macaca_mulatta'").itertuples():
        stage="Macaque_pcd87" if "pcd87_" in row.analysis_id else "Macaque_pcd155"
        profile=pd.read_parquet(A/"profiles"/(row.dataset_id+".parquet"))
        for mod in ["rna","atac"]:
            extra=profile[profile.human_symbol.isin(EXAMPLES)].rename(columns={mod+"_mean_log1p":"mean_log1p"})
            means=pd.concat([means,extra.assign(cohort=stage,modality=mod)],ignore_index=True)
    scores=[]
    for (co,mod),group in means.groupby(["cohort","modality"]):
        for g,target in EXAMPLES.items():
            v=group[group.human_symbol==g].set_index("cell_type").mean_log1p
            score=(v[target]-v.drop(target).mean())/v.max() if target in v and v.notna().all() and v.max()>0 else np.nan
            scores.append(dict(cohort=co,modality=mod,human_symbol=g,target_type=target,preference_score=score,
                               selection="reference" if g in ["SLC4A4","PLP1","PDGFRA"] else "strict-core example"))
    scores=pd.DataFrame(scores)
    keys=["cohort","modality","human_symbol"]
    prev=read(A,"conserved_example_preference_scores").set_index(keys).preference_score
    assert len(scores)==70 and np.allclose(scores.set_index(keys).loc[prev.index,"preference_score"],prev,equal_nan=True)
    save(scores,"figure4F_preference_scores")
    prefs=read(A,"library_gene_preferences").merge(libs[["dataset_id","analysis_id"]],on="dataset_id")
    save(prefs[prefs.human_symbol=="TRPM3"],"TRPM3_extension_library_preferences")
    macaque=prefs[(prefs.species=="Macaca_mulatta")&prefs.expected_program.isin(["Astrocyte","OPC"])].copy()
    macaque["pcd"]=macaque.analysis_id.str.extract(r"pcd(\d+)_")[0]
    macaque["joint"]=(macaque.rna_preferred_type==macaque.expected_program)&(macaque.atac_preferred_type==macaque.expected_program)&(macaque.rna_margin>0)&(macaque.atac_margin>0)
    paired=macaque.pivot(index=["expected_program","human_symbol"],columns="pcd",values="joint").dropna().astype(bool)
    save(paired.reset_index(),"macaque_common_programs")
    save(paired.groupby(level=0).agg(n=("87","size"),matches_PCD87=("87","sum"),matches_PCD155=("155","sum")).reset_index(),"macaque_common_counts")

if __name__=="__main__":
    main()
