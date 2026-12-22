"""Render manuscript Figure 5 from frozen release metadata and saved predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
OUTPUT = Path(os.environ.get("SCMORA_FIGURE5_ROOT", str(Path(__file__).resolve().parent / "fig5_assets"))).resolve()
HF_HASH = "cf3560a8c69f40400e9fb5b5c4648177a325ab8fb33975995ec6974929820136"
HF_REV = "cfe536469e2c3329a9afe501c6b110ce6cbb5dcb"
CLASSES = ["Neuron","Glial cell","Myeloid cell"]
COL = ["#326CB0","#15806F","#BB6C23"]
SPLITS = ["train","validation","test"]
SPLIT_COL = ["#584766","#B4A4BE","#DDD6E3"]
INK, GRAY, GRID = "#172E3B","#526571","#D4DADD"
MT, NUC = "#9D667A","#284B58"
EXAMPLES = ["QKI","SYT1","FAM155A","RBFOX1","KCNIP4"]
W,H = np.array([210,297])*72/25.4

def save(df,path):
    df.to_csv(path,sep="\t",index=False,na_rep="NA")

def pearson_cols(a,b):
    x=a.astype(float)-a.mean(axis=0,dtype=float)
    y=b.astype(float)-b.mean(axis=0,dtype=float)
    denom=np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
    return np.divide((x*y).sum(axis=0),denom,out=np.full(denom.shape,np.nan),where=denom>0)

def read_data(root,source,manifest,catalog_path=None):
    if catalog_path is None:
        catalog_path = os.environ.get("SCMORA_CATALOG_PATH")
    if catalog_path is None:
        raise ValueError("Provide --catalog or SCMORA_CATALOG_PATH for the frozen catalog")
    cat=pd.read_parquet(catalog_path)
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==HF_HASH
    release=pd.read_csv(manifest,sep="\t")
    assert cat.split_group_id.notna().all() and cat.groupby("split_group_id").split.nunique().eq(1).all()
    assert cat.dataset_id.is_unique and release.library_accession.is_unique
    assert len(release)==len(cat)==1520 and release.species.nunique()==24
    counts=cat.groupby("split").agg(groups=("split_group_id","nunique"),libraries=("dataset_id","size"),
                                       cells=("cells_retained","sum")).loc[SPLITS]
    assert counts.cells.sum()==release.cells.sum()==9608137
    out=root/"output"
    genes=pd.read_csv(out/"target_genes.tsv",sep="\t").sort_values("target_column").reset_index(drop=True)
    test=pd.read_csv(out/"test_cells.tsv",sep="\t")
    cells=pd.read_csv(root/"data/cells.tsv.gz",sep="\t")
    meta=json.loads((root/"data/metadata.json").read_text())
    assert cat.set_index("dataset_id").at[meta["dataset_id"],"split"]=="train"
    assert np.array_equal(cells.cell_id,np.load(root/"data/cell_ids.npy"))
    for name in SPLITS:
        ix=np.load(root/"data"/(name+"_rows.npy"))
        ids=np.load(out/"arrays"/(name+"_cell_ids.npy"))
        assert np.array_equal(cells.iloc[ix].cell_id,ids) and (cells.iloc[ix].demo_cell_split==name).all()
        if name=="test":assert np.array_equal(ids,test.cell_id)
    composition=pd.crosstab(cells.demo_cell_split,cells.cell_type_major).loc[SPLITS,CLASSES]
    obs=np.load(out/"observed_rna.npy"); pred=np.load(out/"predicted_rna.npy")
    assert obs.shape==pred.shape==(len(test),len(genes))==(101,1000)
    assert np.array_equal(genes.target_column,np.arange(len(genes)))
    for replay in ["predicted_rna_replayed","predicted_from_arrays"]:
        np.testing.assert_array_equal(pred,np.load(out/(replay+".npy")))
    cfg=json.loads((out/"config.json").read_text())
    metrics=json.loads((out/"metrics.json").read_text())
    assert not cfg["cell_labels_used_by_model"] and cfg["ridge_alpha"]==metrics["selected_alpha"] and cfg["preprocessing_fit_population"]=="train only"
    assert (metrics["input_peaks"],metrics["svd_components"],metrics["target_genes"])==(10000,32,1000)
    np.testing.assert_allclose(pearson_cols(obs,pred),genes.test_pearson,atol=2e-7)
    for cl in CLASSES[:2]:
        mask=test.cell_type_major==cl
        genes[cl]=pearson_cols(obs[mask],pred[mask])
    test["cross_gene_pearson"]=pearson_cols(obs.T,pred.T)
    groups=[genes.test_pearson,genes[CLASSES[0]],genes[CLASSES[1]],test.cross_gene_pearson]
    summary=pd.DataFrame([dict(group=name,n=s.count(),q25=s.quantile(.25),median=s.median(),
                               q75=s.quantile(.75),maximum=s.max(),minimum=s.min())
                          for name,s in zip(["all_genes","neuron_genes","glial_genes","per_cell"],groups)])
    genes["mitochondrial"]=genes.feature_name.str.startswith("MT-",na=False)
    top=genes.sort_values(["training_variance","source_feature_column"],ascending=[False,True]).head(20)
    order=test.assign(major=pd.Categorical(test.cell_type_major,CLASSES,ordered=True)).sort_values(["major","cell_id"]).index
    with np.load(out/"model.npz") as m:
        mean=m["training_gene_mean"];sd=m["training_gene_std"]
    gi=top.target_column.to_numpy()
    heats=[((arr[:,gi]-mean[gi])/np.maximum(sd[gi],1e-8))[order].T for arr in [obs,pred]]
    display=test.loc[order, ["cell_id", "source_row", "demo_cell_split", "cell_type_major",
                             "annotation_status", "cross_gene_pearson"]].copy()
    display.insert(0,"display_column",np.arange(len(display)))
    save(counts.reset_index(),source/"A_resource_splits.tsv")
    save(composition.reset_index(),source/"A_benchmark_splits.tsv")
    save(genes,source/"BC_target_gene_statistics.tsv")
    save(display,source/"CD_test_cells.tsv")
    save(summary,source/"C_correlation_summary.tsv")
    save(top.reset_index(drop=True),source/"D_display_genes.tsv")
    for name,values in zip(["observed","predicted"],heats):
        frame=pd.DataFrame(values,columns=display.cell_id)
        frame.insert(0,"feature_id",top.feature_id.to_numpy())
        save(frame,source/f"D_{name}_training_z.tsv")
    return release,counts,composition,genes,display,groups,summary,top,heats,metrics

def lab(fig,x,y,s,size=7,**kwargs):
    fig.text(x/W,1-y/H,s,va="center",fontsize=size,**kwargs)
def axes(fig,x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def head(fig,y,letter,title):
    lab(fig,20,y,letter,14,weight="bold");lab(fig,37,y,title,10.7,weight="bold")
def rule(fig,y):
    fig.add_artist(plt.Line2D([20/W,575/W],[1-y/H]*2,color=GRID,lw=.65,transform=fig.transFigure))

def panel_a(fig,release,counts,comp):
    head(fig,17,"A","Paired data distribution and evaluation splits")
    flow=axes(fig,20,31,555,59)
    flow.set(xlim=(0,555),ylim=(59,0));flow.axis("off")
    for x,y,s,sz in [(0,12,"scMORA",11),(144,12,"Hugging Face release",8.4),(144,42,"Runnable human cortex example",8.4)]:
        flow.text(x,y,s,va="center",fontsize=sz,weight="bold")
    flow.text(0,27,"1,520 libraries · 24 species",fontsize=7)
    flow.text(0,41,"9,608,137 paired cells",fontsize=7)
    flow.plot([105,120,120,137],[26,26,11,11],color=GRAY,lw=.85)
    flow.plot([120,120,137],[26,41,41],color=GRAY,lw=.85)
    flow.text(144,26,"Sparse CSR .npz + Parquet axes",fontsize=6.9)
    flow.text(144,55,"GSM8392674 · hg38 cPeaks · .npy",fontsize=6.9)
    size=release[["rna_bytes","atac_bytes"]].sum()/1e9
    flow.text(338,11,f"{size.sum():.2f} GB  ·  RNA {size.rna_bytes:.2f} + ATAC {size.atac_bytes:.2f}",fontsize=7.2,weight="bold")
    flow.text(338,25,"manifest.tsv · metadata.json (SHA-256) · Python loader example",fontsize=6.4)
    flow.text(338,42,"1,105 cells · 36,601 RNA features · 1,657,194 hg38 cPeaks",fontsize=6.8)
    flow.text(338,55,"Fixed within-library train, validation and test cell IDs",fontsize=6.6,color=GRAY)
    lab(fig,22,102,"Catalog splits by source group",8.1,weight="bold")
    lab(fig,302,102,"Cell composition within GSM8392674",8.1,weight="bold")
    for left,table,colors,names,row_labels in [
        (20,counts.T,SPLIT_COL,["Train","Validation","Test"],["Groups","Libraries","Cells"]),
        (301,comp,COL,["Neuron","Glial","Myeloid"],["Train","Validation","Test"])]:
        a=axes(fig,left+50,117,215,45)
        a.set(xlim=(0,1),ylim=(2.55,-.55));a.axis("off")
        for i,(name,row) in enumerate(table.iterrows()):
            a.text(-.025,i,row_labels[i],ha="right",va="center",fontsize=6.6,clip_on=False)
            edges=0
            for j,v in enumerate(row):
                width=v/row.sum()
                a.barh(i,width,left=edges,height=.77,color=colors[j],edgecolor="white",lw=.6)
                value=f"{v:,}" if left==20 and name!="cells" else (f"{100*width:.1f}" if left==20 else str(v))
                a.text(edges+width/2,i,value,va="center",ha="center",fontsize=6.3,
                       color="white" if (left==301 or j==0) else INK)
                edges+=width
        for j,name in enumerate(names):
            x=left+51+67*j
            fig.add_artist(Rectangle((x/W,1-177/H),5/W,5/H,facecolor=colors[j],transform=fig.transFigure))
            lab(fig,x+8,174.5,name,6.5)
    lab(fig,21,188,"Cell bar labels are percentages. Source groups are disjoint.",6.4,color=GRAY)
    lab(fig,302,188,"Cell bar labels are counts. Split totals: 893 / 111 / 101.",6.4,color=GRAY)
    rule(fig,198)

def panel_b(fig,g,metrics):
    head(fig,211,"B","Training variability and held-out predictability")
    lab(fig,22,232,"10,000 ATAC peaks   →   TF–IDF   →   32 SVD components   →   ridge (α = 1)   →   1,000 RNA targets",8,weight="bold")
    lab(fig,22,245,f'Training-only preprocessing · no cell-label input · archived run {metrics["elapsed_seconds"]:.2f} s · NumPy fit and ATAC-only replay agree',6.8,color=GRAY)
    a=axes(fig,55,260,288,95)
    markers=g.feature_name.isin(EXAMPLES); mt=g.mitochondrial
    a.scatter(g.training_variance,g.test_pearson,s=6,color="#BEC7CA",alpha=.72,lw=0,rasterized=True)
    a.scatter(g.loc[mt,"training_variance"],g.loc[mt,"test_pearson"],s=15,color=MT,marker="D",lw=.25,edgecolor="white")
    a.scatter(g.loc[markers,"training_variance"],g.loc[markers,"test_pearson"],s=20,color=NUC,lw=.4,edgecolor="white")
    fit=np.polyfit(g.training_variance,g.test_pearson,1);xx=np.array([g.training_variance.min(),g.training_variance.max()])
    a.set(xlim=(.46,4.68),ylim=(-.15,.94),xticks=[1,2,3,4],yticks=[0,.3,.6,.9],xlabel="Training variance of normalized RNA",ylabel="Test Pearson r")
    a.plot(xx,np.polyval(fit,xx),color="#505B64",lw=.85,ls="--",clip_on=True)
    a.grid(axis="y",color=GRID,lw=.35)
    stat=g[["training_variance","training_mean","test_pearson"]].corr().test_pearson
    lab(fig,370,267,"Across 1,000 RNA targets",7.7,weight="bold")
    lab(fig,370,282,f"Test r vs training variance     r = {stat.training_variance:.3f}",7)
    lab(fig,370,295,f"Test r vs training mean         r = {stat.training_mean:.3f}",7)
    lab(fig,370,314,"Selected nuclear genes",7.2,color=NUC,weight="bold")
    values=g.set_index("feature_name").test_pearson
    lab(fig,370,327,"   ·   ".join(f"{k} {values[k]:.3f}" for k in EXAMPLES[:2]),6.7)
    lab(fig,370,339,"   ·   ".join(f"{k} {values[k]:.3f}" for k in EXAMPLES[2:]),6.6)
    lab(fig,370,355,f"Diamonds: all {mt.sum()} mitochondrial targets",6.8,color=MT,weight="bold")
    mt_top=g.nlargest(20,"training_variance").query("mitochondrial").test_pearson
    lab(fig,370,367,f"Top 20 include {len(mt_top)} MT-* genes (r = {mt_top.min():.3f}–{mt_top.max():.3f}).",6.7,color=GRAY)
    rule(fig,386)

def panel_c(fig,g,groups,summary):
    head(fig,400,"C","Prediction accuracy across genes, cell classes and cells")
    hist=axes(fig,49,430,237,71)
    hist.hist(g.test_pearson,bins=np.linspace(-.15,.9,31),color="#839BA3",edgecolor="white",linewidth=.4)
    med=g.test_pearson.median()
    hist.axvline(med,color="#733F59",lw=1.1,ls="--")
    hist.text(.04,.94,f"Median {med:.3f}",va="top",transform=hist.transAxes,fontsize=7,weight="bold",color="#733F59")
    hist.set(xlabel="Per-gene Pearson r across test cells",ylabel="Genes",xlim=(-.15,.9),xticks=[0,.3,.6,.9])
    best=g.nlargest(2,"test_pearson")
    lab(fig,25,418,"All 1,000 targets",7.7,weight="bold")
    lab(fig,300,418,"Per-gene tests",7.7,weight="bold")
    lab(fig,516,418,"Per-cell",7.7,weight="bold")
    a=axes(fig,327,430,241,71)
    pos=[1,2,3,4.6]
    bp=a.boxplot([s.dropna() for s in groups],positions=pos,widths=.52,whis=(5,95),showfliers=False,patch_artist=True,
                 medianprops=dict(color=INK,lw=1.1),boxprops=dict(edgecolor=GRAY,lw=.65),
                 capprops=dict(color=GRAY,lw=.65),whiskerprops=dict(color=GRAY,lw=.65))
    for patch,color in zip(bp["boxes"],["#D0DBDC",COL[0],COL[1],"#C3B8C7"]):patch.set_facecolor(color)
    a.axvline(3.8,color=GRID,lw=.6)
    for x,(_,row) in zip(pos,summary.iterrows()):
        a.text(x,.96,f"{row['median']:.3f}",ha="center",fontsize=6.8)
    a.set(ylim=(-.35,1.08),yticks=[0,.5,1],xticks=pos,xticklabels=["All\n101 cells","Neuron\n51 cells","Glial\n44 cells","All\n1,000 genes"],ylabel="Pearson r")
    lab(fig,25,537,"    ".join(f"r > {k:g}: {(g.test_pearson>k).mean():.1%}" for k in [0,.3,.5]),6.8)
    lab(fig,25,551,"Highest: "+"   ·   ".join(f"{r.feature_name} {r.test_pearson:.3f}" for r in best.itertuples()),6.7,color=GRAY)
    lab(fig,308,537,"Finite r: 1,000 / 997 / 994 genes; 101 cell profiles",6.5)
    lab(fig,308,551,"Boxes: IQR · whiskers: 5th–95th percentiles",6.5,color=GRAY)
    rule(fig,561)

def panel_d(fig,display,top,heats):
    head(fig,575,"D","The 20 targets with highest training variance across the same 101 test cells")
    encoded=pd.Categorical(display.cell_type_major,CLASSES,ordered=True).codes
    cm=LinearSegmentedColormap.from_list("RNA_z",["#425C62","#FAF6ED","#873750"])
    for x,title,vals in zip([70,274],["Observed RNA","Predicted RNA"],heats):
        lab(fig,x+94,596,title,8.3,ha="center",weight="bold")
        strip=axes(fig,x,605,190,4)
        strip.imshow(encoded[None,:],aspect="auto",cmap=ListedColormap(COL),vmin=0,vmax=2,interpolation="nearest");strip.axis("off")
        a=axes(fig,x,611,190,138);im=a.imshow(vals,cmap=cm,aspect="auto",interpolation="nearest",vmin=-2,vmax=2)
        for bd in np.flatnonzero(np.diff(encoded))+.5:a.axvline(bd,color="white",lw=.55)
        a.set(xticks=[],yticks=np.arange(20) if x==70 else [],yticklabels=top.feature_name if x==70 else [])
        a.tick_params(axis="y",length=0,labelsize=6.35,pad=4)
        a.spines[:].set_visible(False)
    lab(fig,524,596,"Test Pearson r",7.8,ha="center",weight="bold")
    a=axes(fig,478,611,88,138)
    a.barh(np.arange(20),top.test_pearson,color=np.where(top.mitochondrial,"#BDC0C5",NUC),height=.70)
    for i,r in enumerate(top.test_pearson):a.text(r+.025,i,f"{r:.3f}",fontsize=5.5,va="center")
    a.set(ylim=(19.5,-.5),xlim=(0,1.10),xticks=[0,.5,1],yticks=[]);a.spines["left"].set_visible(False)
    lab(fig,23,765,"Gene z (training mean and SD)",6.5)
    ca=axes(fig,127,762,76,4);cb=fig.colorbar(im,cax=ca,orientation="horizontal",ticks=[-2,0,2]);cb.ax.tick_params(labelsize=6,pad=1,length=2)
    lab(fig,230,765,"Strips: Neuron / Glial / Myeloid in the same order as A",6.3,color=GRAY)
    lab(fig,477,775,"Gray bars: MT-* targets",6.1,color=GRAY)
    rule(fig,785)
    lab(fig,20,798,"Figure 5. Paired scMORA data for source-group evaluation and a single-library ATAC-to-RNA benchmark.",9.2,weight="bold",fontfamily="Times New Roman")
    lab(fig,20,813,"A. Catalog groups and within-library cell rows define separate splits. B–C. Correlations summarize held-out predictions from one library.",7.5,fontfamily="Times New Roman")
    lab(fig,20,826,"D. Genes were selected using training variance. Observed and predicted RNA share training-derived scaling and cell order.",7.5,fontfamily="Times New Roman")

def render(root=None,figure_dir=None,manifest_path=None,catalog_path=None):
    root=Path(root or (RELEASE_ROOT / "analysis" / "atac_to_rna_benchmark"))
    figures=Path(figure_dir or OUTPUT/"figures")
    if figures.name=="scMORA_Figure5":figures=figures/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    source=figures.parent/"supporting_info";source.mkdir(parents=True,exist_ok=True)
    if manifest_path is None:
        manifest_path = os.environ.get("SCMORA_BENCHMARK_MANIFEST")
    if manifest_path is None:
        raise ValueError("Provide --manifest or SCMORA_BENCHMARK_MANIFEST for the benchmark manifest")
    data=read_data(root,source,Path(manifest_path),catalog_path)
    rel,counts,comp,g,display,groups,summary,top,heats,metrics=data
    style={"font.family":"Arial","font.size":7,"axes.labelsize":7,"xtick.labelsize":6.4,"ytick.labelsize":6.4,
           "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,"axes.edgecolor":GRAY,
           "axes.labelcolor":INK,"text.color":INK,"xtick.major.size":2.5,"ytick.major.size":2.5,
           "pdf.fonttype":42,"svg.fonttype":"none","savefig.facecolor":"white"}
    with plt.rc_context(style):
        fig=plt.figure(figsize=(W/72,H/72))
        panel_a(fig,rel,counts,comp);panel_b(fig,g,metrics);panel_c(fig,g,groups,summary);panel_d(fig,display,top,heats)
        for ext in ["pdf","svg","png"]:fig.savefig(figures/("scMORA_Figure5."+ext),dpi=300)
        plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--manuscript-dir",type=Path)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--catalog",type=Path)
    args=parser.parse_args()
    render(args.root,args.manuscript_dir,args.manifest,args.catalog)
