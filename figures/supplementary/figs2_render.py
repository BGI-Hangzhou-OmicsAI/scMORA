"""Manuscript S2 and S3. Counts and plotting coordinates are exported with each plate."""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import pandas as pd
import numpy as np

RELEASE_ROOT=Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER=RELEASE_ROOT / "source_tables" / "paper"
OUT=Path(os.environ.get("SCMORA_SUPPLEMENTARY_ROOT", str(Path(__file__).resolve().parent / "assets"))).resolve()
BLUE,TEAL,GREY,INK,MUTED="#436B91","#087F74","#BFCACC","#172A34","#52656C"
MATS={"tissue_or_isolated_cells":"Tissue","cell_culture":"Culture","organoid_or_constructed_model":"Organoid",
      "graft_or_xenograft":"Graft","organism_or_developmental_material":"Develop."}
METRICS={"rna_n_genes":"RNA genes","rna_total_counts":"RNA counts","atac_n_peaks":"ATAC peaks","atac_total_peak_counts":"ATAC counts"}
ORDER=pd.read_csv(RELEASE_ROOT/"figures/main/fig1_assets/supporting_info/species_counts_and_credits.tsv",sep="\t").species.str.replace(" ","_").tolist()
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"text.color":INK,"axes.labelcolor":MUTED,
                     "xtick.color":MUTED,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,"pdf.fonttype":42,"svg.fonttype":"none"})


def read(stem):
    return pd.read_csv(PAPER/"tables"/(stem+".tsv"),sep="\t")


def plate(n,title):
    fig=plt.figure(figsize=(210/25.4,297/25.4))
    fig.text(.048,.971,"Supplementary Figure S"+str(n),size=14,weight="bold")
    fig.text(.048,.947,title,size=11,color=MUTED)
    return fig


def panel(fig,y,letter,title):
    fig.text(.048,y,letter,size=13,weight="bold")
    fig.text(.089,y,title,size=10.8,weight="bold")


def save(fig,n,stem,tables):
    root=OUT/f"scMORA_FigureS{n}"
    for folder in ("figures","supporting_info"):
        (root/folder).mkdir(parents=True,exist_ok=True)
    for name,data in tables.items():
        data.to_csv(root/"supporting_info"/(name+".tsv"),sep="\t",index=False)
    for ext in ("pdf","png","svg"):
        fig.savefig(root/"figures"/(stem+"."+ext),dpi=300)
    plt.close(fig)


def s2():
    from matplotlib.patches import FancyBboxPatch
    qc=read("R11_QC_metrics_formal_libraries")
    catalog_path=os.environ.get("SCMORA_CATALOG_PATH")
    if not catalog_path: raise ValueError("Set SCMORA_CATALOG_PATH before rendering this supplementary plate")
    catalog=pd.read_parquet(catalog_path,columns=["dataset_id","material_class","species","cells_retained"])
    assert set(qc.dataset_id)==set(catalog.dataset_id) and len(catalog)==1520
    qc=qc.drop(columns="material_class").merge(catalog[["dataset_id","material_class"]],on="dataset_id",validate="many_to_one")
    assert not qc.duplicated(["dataset_id","metric","stage"]).any() and len(qc)==1520*8 and qc["median"].notna().all()
    flow=read("R11_QC_flow_by_cohort")
    pre,post=flow[["accepted_cells_before","cells_after_count_QC"]].sum()
    retained_total=int(catalog.cells_retained.sum())
    assert pre==11_882_261 and post==9_656_516 and retained_total==9_608_137

    fig=plate(2,"Paired count quality, selection sensitivity and source verification")
    panel(fig,.912,"A","Unified two-track QC flowchart and library-level quality by material")

    # Compact two-track flowchart reconciling source-object processing and canonical 1,520-library populations
    ax_flow=fig.add_axes([.048,.784,.904,.118])
    ax_flow.set(xlim=(0,100),ylim=(0,10))
    ax_flow.axis("off")

    def flow_box(x,y,w,h,top,mid,bot,edge="#C5D4D7",fill="#F6F9FA",num_col=INK):
        ax_flow.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.18,rounding_size=0.45",
                                         facecolor=fill,edgecolor=edge,linewidth=.75))
        ax_flow.text(x+w/2,y+h*0.72,top,ha="center",va="center",size=5.6,color=MUTED,weight="bold")
        ax_flow.text(x+w/2,y+h*0.42,mid,ha="center",va="center",size=7.0,color=num_col,weight="bold")
        ax_flow.text(x+w/2,y+h*0.14,bot,ha="center",va="center",size=5.2,color=MUTED)

    def flow_arrow(x1,x2,y,lbl=None):
        ax_flow.annotate("",xy=(x2,y),xytext=(x1,y),
                         arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",color="#7E97A0",lw=.8))
        if lbl:
            ax_flow.text((x1+x2)/2,y+0.55,lbl,ha="center",va="bottom",size=4.9,color=MUTED)

    # Row 1 (y=5.6..9.3): Source-object processing track
    ax_flow.text(0.2,9.55,"Track 1 · Pre-deduplication source-object processing (1,456 objects → 1,520 canonical libraries)",
                 size=5.8,weight="bold",color=BLUE,va="bottom")
    flow_box(0.4,5.75,20.0,3.25,"1,456 primary objects","1,453 evaluated","−3 lacking counts",edge="#B8CAD6",fill="#F4F7FA",num_col=BLUE)
    flow_arrow(20.7,25.2,7.35,"11,882,261")
    flow_box(25.5,5.75,20.5,3.25,"Count QC (81.27%)","9,656,516 cells","−2,225,745 QC-failed",edge="#B8CAD6",fill="#F4F7FA",num_col=BLUE)
    flow_arrow(46.3,50.8,7.35,"−232 small")
    flow_box(51.1,5.75,24.5,3.25,"1,524 → 1,521 → 1,520 libs","9,608,137 retained","−40,802 (<50) −390 empty −7,359 dup",edge="#9AC4C1",fill="#F1F8F7",num_col=TEAL)
    ax_flow.text(77.2,7.35,"vs.\nTrack 2",ha="center",va="center",size=5.0,color=MUTED,weight="bold")
    flow_box(78.9,5.75,20.7,3.25,"Non-canonical excluded","−84,868 input","−7,981 QC-passed",edge="#D3DCE0",fill="#F8FAFB",num_col=MUTED)

    # Row 2 (y=0.4..4.1): Canonical 1,520-library population & release files
    ax_flow.text(0.2,4.35,"Track 2 · Canonical 1,520-library release populations & distributed files",
                 size=5.8,weight="bold",color=TEAL,va="bottom")
    flow_box(0.4,0.55,20.0,3.25,"Canonical input (1,520)","11,797,393 cells","= 11,882,261 − 84,868 input records",edge="#B8CAD6",fill="#F4F7FA",num_col=BLUE)
    flow_arrow(20.7,25.2,2.15,"81.79%")
    flow_box(25.5,0.55,20.5,3.25,"Source-QC .h5mu","9,648,535 cells","−2,148,858 QC-failed",edge="#B8CAD6",fill="#F4F7FA",num_col=BLUE)
    flow_arrow(46.3,50.8,2.15,"−40,398")
    flow_box(51.1,0.55,24.5,3.25,"Portal · Figs. 1–5 · .npz/.h5mu","9,608,137 cells","scmora_retained = True",edge=TEAL,fill="#EAF5F3",num_col=TEAL)
    flow_arrow(75.9,78.6,2.15,"6.82%")
    flow_box(78.9,0.55,20.7,3.25,"Optional Scrublet mask","8,953,152 cells","−654,985 · keep_if_excluding_doublets",edge="#9AC4C1",fill="#F6FAF9",num_col=INK)

    pct=flow.set_index("cohort").retention_percent
    fig.text(.05,.766,f"Count-QC retention (Track 1): {100*post/pre:.2f}% overall  ·  Legacy human {pct.qc_legacy_human:.2f}%  ·  New human {pct.qc_new_human:.2f}%  ·  Other {pct.qc_other:.2f}%",size=6.4,color=MUTED)
    fig.text(.05,.751,"Library medians by material: open gray = before QC, filled = after QC (5th–95th percentile whiskers)",size=6.3,color=MUTED)
    boxes=[]
    for k,(metric,title) in enumerate(METRICS.items()):
        ax=fig.add_axes([.077+k*.231,.656,.186,.066])
        for j,(mat,name) in enumerate(MATS.items()):
            for stage,off,color in [("before",-.18,GREY),("after",.18,BLUE if k<2 else TEAL)]:
                v=qc.loc[(qc.metric==metric)&(qc.material_class==mat)&(qc.stage==stage),"median"]
                quant=np.percentile(v,[5,25,50,75,95])
                boxes.append([metric,mat,stage,len(v),*quant])
                ax.bxp([dict(whislo=quant[0],q1=quant[1],med=quant[2],q3=quant[3],whishi=quant[4],fliers=[])],
                       positions=[j+off],widths=.31,showfliers=False,patch_artist=True,manage_ticks=False,
                       boxprops={"facecolor":"white" if stage=="before" else color,"edgecolor":color,"linewidth":.9},
                       whiskerprops={"color":color,"linewidth":.8},capprops={"color":color,"linewidth":.8},
                       medianprops={"color":INK,"linewidth":.65})
        ax.set_yscale("log");ax.set_xticks(range(5),MATS.values(),rotation=36,ha="right",fontsize=5.8)
        ax.tick_params(which="both",length=0,pad=1,labelsize=6);ax.set_title(title+" / cell",size=7.2)
    panel(fig,.608,"B","Detected features before and after QC across 24 species")
    fig.text(.05,.589,"Median of library medians  ·  open: before QC     filled: after QC     separate linear scales",size=7,color=MUTED)
    agg=qc[qc.metric.isin(["rna_n_genes","atac_n_peaks"])].pivot_table(index=["species","metric"],columns="stage",values="median",aggfunc="median")
    lib=catalog.species.value_counts()
    y=np.arange(len(ORDER))
    for j,(metric,x,col,title) in enumerate([("rna_n_genes",.265,BLUE,"RNA genes"),("atac_n_peaks",.62,TEAL,"ATAC peaks")]):
        ax=fig.add_axes([x,.262,.139,.301]);v=agg.xs(metric,level="metric").loc[ORDER]
        ax.hlines(y,v.before,v.after,color=GREY,lw=1.15)
        ax.scatter(v.before,y,s=10,facecolor="white",edgecolor=col,linewidth=.7,zorder=2)
        ax.scatter(v.after,y,s=8,color=col,zorder=3)
        ax.set(ylim=(23.5,-.5),xlim=(0,v.max().max()*1.05),yticks=[])
        ax.set_xticks([0,round(v.max().max()/2000)*1000,round(v.max().max()/1000)*1000])
        ax.tick_params(length=0,labelsize=5.6);ax.grid(axis="x",color="#E2E9E9",linewidth=.45)
        fig.text(x,.571,title,size=7.7,weight="bold",color=col)
        fig.text(x+.165,.571,"Before → after",size=6.5)
        for i,sp in enumerate(ORDER):
            row=.262+.301*(1-(i+.5)/24)
            if j==0:
                fig.text(.05,row,sp.replace("_"," "),va="center",size=6.6,style="italic")
                fig.text(.247,row,str(lib[sp]),ha="right",va="center",size=6.4)
            fmt=lambda v:f"{v:,.2f}".rstrip("0").rstrip(".")
            fig.text(x+.165,row,fmt(v.before.iloc[i])+" → "+fmt(v.after.iloc[i]),va="center",size=6.35)
    fig.text(.247,.571,"Libs",ha="right",size=6.6,weight="bold")
    panel(fig,.224,"C","Selection sensitivity and original-matrix checks")
    sens=read("R11_selection_sensitivity_by_stratum")
    totals=sens[sens.axis.eq("species")].groupby("threshold")[["removed_cells","source_cells"]].sum()
    totals["removed_percent"]=100*totals.removed_cells/totals.source_cells
    ax=fig.add_axes([.067,.135,.37,.054])
    ax.plot(totals.index,totals.removed_percent,"o-",color=TEAL,lw=1.1,ms=3)
    for t,v in totals.removed_percent.items():ax.annotate(f"{v:.2f}%",(t,v),xytext=(0,4),textcoords="offset points",ha="center",size=6.3)
    ax.set(xticks=totals.index,yticks=[],ylim=(0,.55),xlim=(17,53));ax.tick_params(length=0,pad=1)
    fig.text(.05,.203,"Uncertain-cluster threshold (cells)",size=7.4,weight="bold")
    top=sens[sens.axis.isin(["species","anatomy_group"]) & sens.threshold.eq(50) & sens.removed_cells.gt(0)].sort_values("removed_percent",ascending=False).head(5)
    fig.text(.05,.104,"Largest fractions excluded at 50 cells",size=7,weight="bold")
    for i,r in enumerate(top.itertuples()):
        yy=.088-i*.013
        fig.text(.05,yy,r.group.replace("_"," "),size=6.6)
        fig.text(.445,yy,f"{r.removed_cells:,}/{r.source_cells:,}  ({r.removed_percent:.2f}%)",size=6.4,ha="right")
    checks=read("R6_pairing_56_library_checks")
    assert checks.passed.all() and checks.current_count_rows_exactly_match_original.all()
    assert checks.rna_rows_verified.equals(checks.atac_rows_verified) and checks.rna_rows_verified.sum()==307856
    methods=checks.groupby("method").agg(libraries=("dataset_id","size"),source_rows=("rna_rows_verified","sum"),retained=("cells_retained","sum"))
    fig.text(.51,.203,"Initial audit: RNA and ATAC row hashes in 56 libraries",size=7.4,weight="bold")
    for x,heading in [(.51,"Pairing method"),(.825,"Libs"),(.952,"Source cells")]:fig.text(x,.179,heading,ha="left" if x==.51 else "right",size=6.5,color=MUTED)
    for i,(key,name) in enumerate([("same_Seurat_object_exact_cell_ids","Original Seurat object"),("ARC_whitelist_mapping_then_intersection","ARC whitelist mapping"),("exact_full_cell_id_intersection_then_reorder","Intersection and reorder")]):
        y0=.158-i*.022
        fig.text(.51,y0,name,size=7);fig.text(.825,y0,str(methods.at[key,"libraries"]),ha="right",size=7)
        fig.text(.952,y0,f'{methods.at[key,"source_rows"]:,}',ha="right",size=7)
    fig.text(.51,.079,"307,856 source cells  ·  100% SHA256 agreement",size=7.2,color=TEAL,weight="bold")
    fig.text(.51,.059,"306,873 cells retained in the canonical catalog.",size=7)
    fig.text(.05,.014,"Sensitivity denominator: 9,656,284 cells in the fixed 1,524-object selection cohort. QC boxes and species medians: 1,520 canonical libraries.",size=6.5,color=MUTED)
    save(fig,2,"Figure_S2_paired_count_QC",{"S2A_material_quantiles":pd.DataFrame(boxes,columns=["metric","material","stage","libraries","p05","q25","median","q75","p95"]),
         "S2B_species_medians":agg.join(lib.rename("libraries"),on="species").reset_index(),"S2C_thresholds":totals.reset_index(),"S2C_largest_fractions":top,"S2C_pairing_checks":methods.reset_index()})


def s3():
    fig=plate(3,"Major-class coverage across species and representative RNA markers")
    panel(fig,.904,"A","Major-class evidence across all 24 species")
    states=["rna_supported_major","source_identity","unresolved"]
    colors=["#087F74","#B58F64","#AFBBBE"]
    labels=["RNA-supported major class","Culture/source identity","Unresolved"]
    ann=pd.read_csv(RELEASE_ROOT/"figures/main/fig2_assets/supporting_info/Figure2C_major_class_evidence.tsv",sep="\t").set_index("species").loc[ORDER]
    assert len(ann)==24 and ann.total.sum()==9_608_137 and (ann[states].sum(axis=1)==ann.total).all()
    for x,name,col in zip([.05,.38,.66],labels,colors):fig.text(x,.88,"■",color=col,size=9);fig.text(x+.02,.881,name,size=7.2)
    ax=fig.add_axes([.31,.447,.34,.395])
    cum=np.zeros(len(ann));y=np.arange(len(ann))
    for name,col in zip(states,colors):
        v=100*ann[name]/ann.total;ax.barh(y,v,left=cum,height=.63,color=col);cum+=v
    ax.set(ylim=(23.5,-.5),xlim=(0,100),yticks=[],xticks=[0,25,50,75,100]);ax.tick_params(length=0,pad=1,labelsize=6.0)
    for x,label in [(.795,"Retained cells"),(.952,"RNA-supported (%)")]:fig.text(x,.85,label,ha="right",size=7.2,weight="bold")
    for i,r in enumerate(ann.itertuples()):
        yy=.447+.395*(1-(i+.5)/24)
        fig.text(.05,yy,r.Index.replace("_"," "),size=7,style="italic",va="center")
        for x,val in [(.795,f"{r.total:,}"),(.952,f"{100*r.rna_supported_major/r.total:.1f}")]:
            fig.text(x,yy,val,ha="right",va="center",size=6.9)
    fig.text(.05,.413,"Each bar spans all retained cells of the species. RNA support combines marker and broad-lineage expression evidence.",size=7,color=MUTED)
    panel(fig,.367,"B","RNA marker expression in four representative major classes")
    archive=Path(os.environ.get("SCMORA_ANNOTATION_TABLES", str(RELEASE_ROOT / "source_tables" / "paper")))
    examples=pd.read_csv(archive/"R11_representative_marker_examples.tsv",sep="\t").sort_values("example_order")
    eligible=examples.retained & examples.annotation_status.isin(["marker_supported","broad_supported"]) & examples.old_cell_type.eq(examples.cell_type_major)
    examples=examples.loc[eligible].drop_duplicates("cell_type_major")
    assert examples.example_order.tolist()==[1,2,4,6] and examples.n_cells.sum()==7783
    expr=pd.read_csv(archive/"R11_marker_expression_evidence.tsv",sep="\t")
    genes="CD3D CD3E TRAC EPCAM KRT8 KRT18 SNAP25 RBFOX3 SYT1 PECAM1 VWF CDH5".split()
    ax=fig.add_axes([.34,.155,.61,.161]);ax.set(xlim=(-.5,len(genes)-.5),ylim=(len(examples)-.5,-.5))
    cmap=LinearSegmentedColormap.from_list("expression",["#F5F8F9","#436B91"])
    norm=Normalize(0,1.2,clip=True)
    used=[]
    for i,row in enumerate(examples.itertuples()):
        yy=.155+.161*(1-(i+.5)/len(examples))
        species_name={"Homo_sapiens":"Human","Mus_musculus":"Mouse"}[row.species]
        fig.text(.05,yy+.002,f"{row.cell_type_major} · {species_name}",va="bottom",size=7.6)
        fig.text(.05,yy-.001,f"{row.study_id} · cl. {row.cluster} · n={row.n_cells:,}",va="top",size=6.8,color=MUTED)
        fields=["example_id","dataset_id","species","study_id","cluster","cell_type_major","annotation_status",
                "n_cells","gene","feature_present","fraction","mean_log1p"]
        z=expr.loc[expr.example_id.eq(row.example_id),fields].set_index("gene").loc[genes]
        valid=z.feature_present.eq(True)
        ax.scatter(np.flatnonzero(valid),np.full(valid.sum(),i),s=74*z.loc[valid,"fraction"],c=z.loc[valid,"mean_log1p"],cmap=cmap,norm=norm,edgecolors=BLUE,linewidths=.28)
        if (~valid).any():ax.scatter(np.flatnonzero(~valid),np.full((~valid).sum(),i),s=6,marker="x",color=GREY,linewidths=.55)
        used.append(z.reset_index())
    for j in np.arange(2.5,len(genes)-1,3):ax.axvline(j,color="#DBE4E5",lw=.55,zorder=0)
    ax.set_xticks(range(len(genes)),genes,rotation=52,ha="right",rotation_mode="anchor",fontsize=7.4);ax.set_yticks([]);ax.tick_params(length=0)
    fig.text(.05,.069,"Fraction expressing",size=7)
    for v in (.25,.5,1.):
        ax.scatter([],[],s=74*v,facecolor="#8AACC2",edgecolor=BLUE,label=f"{v:.0%}")
    ax.legend(loc="center left",bbox_to_anchor=(.207,.073),bbox_transform=fig.transFigure,ncols=3,fontsize=6.6,frameon=False,handletextpad=.15,columnspacing=1.0)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.645,.074,.28,.009]),orientation="horizontal",ticks=[0,.6,1.2]);cb.outline.set_visible(False)
    fig.text(.645,.048,"Mean normalized log1p expression",size=6.7)
    fig.text(.05,.018,"Dot area shows the nonzero fraction. Color is capped at 1.2. A cross indicates an unavailable feature.",size=6.9,color=MUTED)
    save(fig,3,"Figure_S3_annotation_and_markers",{"S3A_species_coverage":ann.reset_index(),"S3B_displayed_marker_records":pd.concat(used,ignore_index=True)})


if __name__=="__main__":
    s2()
    s3()
