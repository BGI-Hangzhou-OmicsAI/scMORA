"""Recheck native rn7 TSS windows and paired Trpm3 locus counts in two rat libraries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from figure4_core_analysis import A, CASE, CLASSES, OUT, read, save

RATS = {"SCMORA-L001494":"DATASET_5090ce2a36ec7be62eef","SCMORA-L001495":"DATASET_6928786c169df692e250"}
FLANK = 100_000
TSS_RADIUS = 2_000
N_PERM = 20_000
MIN_FRACTION = .05
MIN_CELLS = 10
SEED = 20261207

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    return h.hexdigest()

def normalized(counts,depth):
    return np.log1p(counts*1e4/np.maximum(depth[:,None],1))

def residual_unit(x,design):
    resid=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
    norm=np.linalg.norm(resid,axis=0)
    return np.divide(resid,norm,out=np.full_like(resid,np.nan),where=norm>1e-10)

def paired_test(x,y,depth,peaks,rng):
    n=len(y)
    keep=(x>0).sum(axis=0)>=max(MIN_CELLS,int(np.ceil(MIN_FRACTION*n)))
    out=peaks.copy()
    out["n_cells"]=n
    out["peak_nonzero"]=(x>0).sum(axis=0)
    out["rna_nonzero"]=(y>0).sum()
    out["r"]=out["p"]=np.nan
    if (y>0).sum()<max(MIN_CELLS,int(np.ceil(MIN_FRACTION*n))) or not keep.any():
        return out
    design=np.column_stack([np.ones(n),np.log1p(depth)])
    xx=residual_unit(normalized(x[:,keep],depth[:,1]),design)
    yy=residual_unit(normalized(y[:,None],depth[:,0]),design).ravel()
    observed=yy@xx
    extreme=np.zeros(xx.shape[1],dtype=int)
    for start in range(0,N_PERM,200):
        perm=np.stack([rng.permutation(yy) for _ in range(min(200,N_PERM-start))])
        extreme+=(np.abs(perm@xx)>=np.abs(observed)-1e-14).sum(axis=0)
    out.loc[keep,"r"]=observed
    out.loc[keep,"p"]=np.where(np.isfinite(observed),(1+extreme)/(N_PERM+1),np.nan)
    return out

def rat_data(acc,did,release,cell_dir,tx,seed,inputs):
    stem=release/"libraries"/acc/acc
    def src(suffix):return stem.with_name(acc+"."+suffix)
    meta_file=cell_dir/(did+".parquet")
    archive=json.loads((A/"logs"/(did+".json")).read_text())
    for path in [meta_file,*stem.parent.glob(acc+".*")]:
        inputs.append(dict(accession=acc,file=path.name,sha256=digest(path)))
    idx=pd.read_parquet(src("cells.parquet")).sort_values("row_index")
    meta=pd.read_parquet(meta_file).set_index(["cell_id","source_row"],verify_integrity=True)
    cell_keys=pd.MultiIndex.from_frame(idx[["cell_id","source_row"]])
    assert cell_keys.is_unique and len(meta)==len(idx) and cell_keys.isin(meta.index).all()
    meta=meta.loc[cell_keys].reset_index()
    assert (meta.dataset_id==did).all() and np.array_equal(idx.row_index,np.arange(len(idx)))
    labels=meta.display_cell_type.copy()
    if "cell_type_subtype" in meta:
        glial=labels.eq("Glial cell")
        labels.loc[glial]=meta.loc[glial,"cell_type_subtype"]
    labels=labels.replace({"Oligodendrocyte precursor cell":"OPC"})
    mask=meta.label_eligible & labels.isin(CLASSES)
    labels=labels[mask].to_numpy()
    assert dict(zip(*np.unique(labels,return_counts=True)))==archive["types"]
    af=pd.read_parquet(src("atac.features.parquet")).sort_values("column_index")
    rf=pd.read_parquet(src("rna.features.parquet")).sort_values("column_index")
    assert set(af.genome)=={"rn7"} and set(rf.genome)=={"rn7"}
    assert np.array_equal(af.column_index,np.arange(len(af))) and np.array_equal(rf.column_index,np.arange(len(rf)))
    axis=pd.read_csv(A/"windows"/(did+"_ortholog_axis.tsv"),sep="\t").query("human_symbol=='TRPM3'").iloc[0]
    hit=rf[rf.original_feature_id==axis.native_ensembl]
    assert len(hit)==1 and hit.column_index.item()==axis.rna_axis
    features=af.interval.str.extract(r"^(?P<chrom>[^:]+):(?P<start>\d+)-(?P<end>\d+)$")
    assert features.notna().all().all()
    features[["start","end"]]=features[["start","end"]].astype(int)
    subset=features[(features.chrom==tx.chrom.iloc[0])&(features.end>tx.txStart.min()-FLANK)&(features.start<tx.txEnd.max()+FLANK)].copy()
    subset["peak"]=af.loc[subset.index,"interval"]
    assert subset.peak.is_unique
    xx=[];depth=[]
    for mod in ["rna","atac"]:
        mat=load_npz(src(mod+".counts.npz")).tocsr()
        assert mat.shape==(len(idx),len(rf) if mod=="rna" else len(af))
        totals=np.asarray(mat.sum(axis=1)).ravel()
        qc=meta.qc_rna_total_counts if mod=="rna" else meta.qc_atac_total_peak_counts
        assert np.array_equal(totals,qc)
        depth.append(totals[mask])
        mat=mat[mask.to_numpy()]
        xx.append(mat[:,[axis.rna_axis] if mod=="rna" else subset.index.to_numpy()].toarray().astype(float))
    y,x=xx
    depth=np.column_stack(depth)
    subset=subset.reset_index(drop=True)
    promoter=np.zeros(len(subset),bool);groups=[]
    frozen=pd.read_csv(A/"windows"/(did+"_tss.tsv.gz"),sep="\t").query("human_symbol=='TRPM3'")
    assert set(tx.tss)==set(frozen.tss)
    for site,transcripts in tx.groupby("tss"):
        keep=((subset.end>site-TSS_RADIUS)&(subset.start<site+TSS_RADIUS+1)).to_numpy()
        promoter|=keep
        groups.append((f"TSS_{site}",keep,";".join(transcripts.transcript)))
    groups.append(("TSS_union",promoter,""))
    subset["region"]=np.where(promoter,"Trpm3_TSS","nonpromoter")
    profiles=[];group_stats=[]
    def record(region,ids,counts,tot,npeaks):
        for cls in CLASSES:
            here=labels==cls
            profiles.append(dict(accession=acc,region=region,transcripts=ids,cell_type=cls,n_cells=int(here.sum()),n_features=npeaks,
                                 detected_fraction=np.mean(counts[here]>0) if npeaks else np.nan,
                                 mean_log1p=normalized(counts[here,None],tot[here]).mean() if npeaks else np.nan))
    record("RNA","",y[:,0],depth[:,0],1)
    for region,keep,ids in groups:
        record(region,ids,x[:,keep].sum(axis=1),depth[:,1],int(keep.sum()))
        if region!="TSS_union":
            group_stats.append(dict(accession=acc,site=region,transcripts=ids,peaks=";".join(subset.loc[keep,"peak"]),n_peaks=keep.sum()))
    summary=pd.DataFrame(profiles)
    archived=pd.read_parquet(A/"profiles"/(did+".parquet")).query("human_symbol=='TRPM3'").set_index("cell_type")
    for group,mod in [("RNA","rna"),("TSS_union","atac")]:
        rebuilt=summary[summary.region==group].set_index("cell_type").loc[CLASSES]
        np.testing.assert_allclose(rebuilt.mean_log1p,archived.loc[CLASSES,mod+"_mean_log1p"],rtol=1e-6)
        np.testing.assert_allclose(rebuilt.detected_fraction,archived.loc[CLASSES,mod+"_detected_fraction"],atol=1e-8)
    tests=[]
    # Distal discovery excludes every peak overlapping a Trpm3 TSS window.
    for j,cls in enumerate(["Astrocyte","OPC"]):
        here=labels==cls
        res=paired_test(x[here][:,~promoter],y[here,0],depth[here],subset.loc[~promoter].reset_index(drop=True),
                        np.random.default_rng(seed+j))
        tests.append(res.assign(accession=acc,cell_type=cls))
    return summary,pd.DataFrame(group_stats),pd.concat(tests,ignore_index=True)

def match_peaks(a,b):
    mapped=[]
    for row in a.itertuples():
        overlap=np.maximum(0,np.minimum(row.end,b.end)-np.maximum(row.start,b.start))
        hits=b[(overlap>=(row.end-row.start)*.5)&(overlap>=(b.end-b.start)*.5)]
        for label in hits.peak:
            mapped.append((row.peak,label))
    mapped=pd.DataFrame(mapped,columns=["peak","rat2_peak"])
    return mapped[~mapped.peak.duplicated(False)&~mapped.rat2_peak.duplicated(False)]

def plot_windows(profiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(2,2,figsize=(8.1,4.9),width_ratios=[1,3],layout="constrained")
    colors=["#326CB0","#15806F","#BB6C23"]
    names=["Ast","Oli","OPC"]
    fig.suptitle("Trpm3 expression and native rn7 TSS accessibility",fontweight="bold")
    for i,(acc,did) in enumerate(RATS.items()):
        part=profiles[profiles.accession==acc]
        windows=part.loc[part.region.str.startswith("TSS_") & part.region.ne("TSS_union"),["region","transcripts"]].drop_duplicates()
        for j,regions in enumerate([["RNA"],[*windows.region,"TSS_union"]]):
            ax=axes[i,j]
            for k,(cell,label,color) in enumerate(zip(CLASSES,names,colors)):
                values=part[part.cell_type==cell].set_index("region").loc[regions,"mean_log1p"]
                ax.bar(np.arange(len(regions))+(k-1)*.21,values,.2,color=color,label=label)
            ticks=["RNA"] if j==0 else [*windows.transcripts,"TSS union"]
            ax.set_xticks(range(len(ticks)),ticks,fontsize=8)
            ax.set_ylim(0,1.95 if j==0 else .105)
            ax.spines[["right","top"]].set_visible(False)
            if j==0:ax.set_ylabel(f"Rat {i+1} · {acc}\nMean log1p per 10k",fontsize=9)
            if i==0:ax.set_title("RNA expression" if j==0 else "ATAC accessibility within ±2 kb",fontsize=10)
            if i==0 and j==1:ax.legend(frameon=False,ncol=3,fontsize=8,loc="upper left")
    fig.savefig(OUT.parent/"figures"/"TRPM3_rn7_TSS_check.png",dpi=200)
    plt.close(fig)

def main(release,cell_dir):
    OUT.mkdir(parents=True,exist_ok=True)
    ref=CASE/"references/rn7_ncbiRefSeq.txt.gz"
    inputs=[dict(accession="rn7",file=ref.name,sha256=digest(ref))]
    names=["bin","transcript","chrom","strand","txStart","txEnd","cdsStart","cdsEnd","exons","starts","ends","score","gene","startStat","endStat","frames"]
    tx=pd.read_csv(ref,sep="\t",names=names).query("gene=='Trpm3'").copy()
    assert tx.chrom.nunique()==1
    tx["tss"]=np.where(tx.strand=="+",tx.txStart,tx.txEnd-1)
    save(tx[["gene","transcript","chrom","strand","txStart","txEnd","tss","exons"]],"TRPM3_rn7_transcripts")
    profiles=[];sites=[];tests=[]
    with threadpool_limits(limits=1):
        for i,(acc,did) in enumerate(RATS.items()):
            prof,site,test=rat_data(acc,did,release,cell_dir,tx,SEED+2*i,inputs)
            profiles.append(prof);sites.append(site);tests.append(test)
    save(pd.DataFrame(inputs),"TRPM3_input_checksums")
    save(pd.concat(profiles),"TRPM3_class_profiles")
    save(pd.concat(sites),"TRPM3_TSS_peak_membership")
    disc,val=tests
    def adjust(frame,column,p="p"):
        ok=frame[p].notna()
        frame[column]=np.nan
        if ok.any():
            frame.loc[ok,column]=multipletests(frame.loc[ok,p],method="fdr_bh")[1]
    adjust(disc,"q_discovery")
    mapping=match_peaks(disc.drop_duplicates("peak"),val.drop_duplicates("peak"))
    df=disc.merge(mapping,on="peak",how="left").merge(val[["peak","cell_type","n_cells","peak_nonzero","rna_nonzero","p","r"]].rename(columns={"peak":"rat2_peak"}),on=["rat2_peak","cell_type"],how="left",suffixes=("_rat1","_rat2"))
    df["p_validation"]=df.p_rat2.where(df.q_discovery<.05)
    adjust(df,"q_validation","p_validation")
    df["replicated"]=(df.q_discovery<.05)&(df.q_validation<.05)&(df.r_rat1*df.r_rat2>0)
    save(df,"TRPM3_peak_replication")
    save(pd.concat(tests,ignore_index=True),"TRPM3_native_peak_tests")
    plot_windows(pd.concat(profiles))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,required=True)
    parser.add_argument("--cell-dir",type=Path,required=True,help="Resource v1 cells.parquet for each rat, named DATASET_<id>.parquet")
    args=parser.parse_args()
    main(args.release,args.cell_dir)
