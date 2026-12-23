"""Render Supplementary Figure S1 from the manuscript release and Fig. 1B species order."""
import os
from pathlib import Path
import json
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER = RELEASE_ROOT / "source_tables" / "paper"
BLUE, TEAL, INK, MUTED = "#436B91", "#087F74", "#172A34", "#52656C"
MATERIAL = {
    "tissue_or_isolated_cells":"Tissue / isolated cells", "cell_culture":"Cell culture",
    "organoid_or_constructed_model":"Organoid / constructed model",
    "graft_or_xenograft":"Graft / xenograft",
    "organism_or_developmental_material":"Organism / developmental material",
}
FIELDS = {
    "coordinates_verified":"Coordinate convention verified",
    "sample_mapping_verified":"Library-level GSM verified",
    "technology_reported":"Technology reported",
    "state_resolved":"Biological state resolved",
    "native_anatomy_eligible":"Single native sampling site",
    "health_reported":"Context supported by source",
    "health_context_available":"Context including project labels",
    "donor_grouping_supported":"Donor grouping supported",
}
CONTEXT_GROUPS = [
    "Healthy or control", "Disease or disease model", "Mixed disease/model context",
    "Case-control cohort", "Developmental", "Unresolved",
]


def render():
    folder = Path(os.environ.get("SCMORA_S1_ROOT", str(Path(__file__).resolve().parent / "figs1_assets"))).resolve()
    output = folder/"figures"
    support = folder/"supporting_info"
    output.mkdir(exist_ok=True,parents=True)
    support.mkdir(exist_ok=True,parents=True)
    catalog_path = os.environ.get("SCMORA_CATALOG_PATH")
    summary_path = os.environ.get("SCMORA_SUMMARY_JSON")
    if not catalog_path or not summary_path:
        raise ValueError("Set SCMORA_CATALOG_PATH and SCMORA_SUMMARY_JSON before rendering S1")
    summary = json.loads(Path(summary_path).read_text(encoding="utf8"))
    d = pd.read_parquet(catalog_path)
    totals = np.array([len(d),d.cells_retained.sum()])
    assert tuple(totals)==(summary["libraries"],summary["retained_cells"])
    mat = pd.read_csv(PAPER/"tables/R11_material_summary.tsv",sep="\t").set_index("material_class").loc[list(MATERIAL)]
    check = d.groupby("material_class").cells_retained.agg(["count","sum"]).loc[mat.index]
    assert np.array_equal(mat[["libraries","cells"]],check)
    masks = {}
    for field in FIELDS:
        if field == "health_reported":
            mask = d.health_context_evidence.eq("Source-supported")
        elif field == "health_context_available":
            mask = d.health_context_group.ne("Unresolved")
        else:
            mask = d[field if field == "native_anatomy_eligible" else "reuse_" + field]
        masks[field] = mask
    complete = masks["sample_mapping_verified"] & masks["native_anatomy_eligible"] & masks["health_context_available"]
    assert complete.equals(d.three_criteria_eligible)
    assert set(d.health_context_group.unique()) == set(CONTEXT_GROUPS)
    context = []
    for group in CONTEXT_GROUPS:
        selected = d.health_context_group.eq(group)
        context.append((group, int(selected.sum()), int(d.loc[selected, "cells_retained"].sum()),
                        int((selected & complete).sum()), int(d.loc[selected & complete, "cells_retained"].sum())))
    grouped = pd.DataFrame(context, columns=["health_context_group", "all_libraries", "all_retained_cells",
                                             "three_criteria_libraries", "three_criteria_retained_cells"])
    assert grouped.all_libraries.sum() == len(d)
    assert grouped.all_retained_cells.sum() == d.cells_retained.sum()
    assert grouped.three_criteria_libraries.sum() == complete.sum()
    assert grouped.three_criteria_retained_cells.sum() == d.loc[complete, "cells_retained"].sum()
    grouped.to_csv(support/"S1D_health_context.tsv", sep="\t", index=False)
    native = d[d.native_anatomy_eligible]
    order = pd.read_csv(RELEASE_ROOT/"figures/main/fig1_assets/supporting_info/species_counts_and_credits.tsv",sep="\t").species.str.replace(" ","_").tolist()
    source = []
    for species in order:
        rows=d[d.species.eq(species)]
        for field,name in FIELDS.items():
            selected=rows.loc[masks[field].loc[rows.index]]
            source.append((species,field,name,len(selected),len(rows),int(selected.cells_retained.sum()),int(rows.cells_retained.sum())))
    pd.DataFrame(source,columns=["species","field","label","eligible_libraries","species_libraries","eligible_cells","species_cells"]).to_csv(
        support/"S1C_metadata_coverage_by_species.tsv",sep="\t",index=False)
    counts = native.pivot_table(index="anatomy_group",columns="species",values="cells_retained",aggfunc="sum",fill_value=0).reindex(columns=order,fill_value=0)
    counts = counts.loc[sorted(counts.index,key=lambda g:(g.startswith("Plant"),g.startswith("Insect"),-counts.loc[g].sum(),g))]
    missing = counts.columns[counts.sum()==0]
    assert counts.shape==(native.anatomy_group.nunique(),len(order)) and counts.to_numpy().sum()==native.cells_retained.sum()
    assert native.anatomy_group.notna().all()
    counts.to_csv(support/"S1B_anatomy_by_species_cells.tsv",sep="\t")
    assert set(missing)=={"Cricetulus_griseus","Macaca_fascicularis","Sorghum_bicolor"}
    assert d[d.species.isin(["Cricetulus_griseus","Macaca_fascicularis"])].material_class.eq("cell_culture").all()
    assert d[d.species.eq("Sorghum_bicolor")].material_class.eq("organism_or_developmental_material").all()
    outside = d[~d.native_anatomy_eligible]
    tissue = d.material_class.eq("tissue_or_isolated_cells")
    unassigned = d[tissue & ~d.native_anatomy_eligible].anatomy_status.value_counts()
    assert set(unassigned.index)<={"not_reported","mixed_sites"}
    strict = d[d.reuse_single_native_anatomy]
    assert strict.native_anatomy_eligible.all()
    assert (len(strict),int(strict.cells_retained.sum()))==(summary["single_native_anatomy"]["libraries"],summary["single_native_anatomy"]["cells"])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"text.color":INK,"axes.labelcolor":MUTED,
                         "xtick.color":MUTED,"ytick.color":INK,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig = plt.figure(figsize=(8.27,11.69),facecolor="white")
    def label(x,y,text,size=7,**kw):
        return fig.text(x,y,text,fontsize=size,va="center",**kw)
    def heading(y,letter,title=None):
        label(.045,y,letter,13.5,weight="bold")
        if title:
            label(.080,y,title,9.0,weight="bold",color=MUTED)
    def paired(y,h,labels,values):
        ax = fig.add_axes([.365,y,.338,h])
        n=len(labels)
        yy=np.arange(n)
        for off,col,j in [(-.17,BLUE,0),(.17,TEAL,1)]:
            ax.barh(yy+off,values[:,j]/totals[j]*100,height=.25,color=col,zorder=2)
        ax.set(xlim=(0,100),ylim=(n-.5,-.5),xticks=[0,25,50,75,100],yticks=[])
        ax.set_xticklabels(["0","25","50","75","100%"],fontsize=6.3)
        ax.tick_params(axis="x",length=0,pad=2)
        ax.grid(axis="x",color="#DCE5E5",linewidth=.6)
        for s in ax.spines.values():s.set_visible(False)
        for i,name in enumerate(labels):
            row=y+h*(1-(i+.5)/n)
            label(.058,row,name,7.3)
            label(.798,row,f"{values[i,0]:,}",7.3,ha="right")
            label(.951,row,f"{values[i,1]:,}",7.3,ha="right")
        label(.798,y+h+.008,"Libraries",6.8,color=BLUE,weight="bold",ha="right")
        label(.951,y+h+.008,"Paired cells",6.8,color=TEAL,weight="bold",ha="right")

    heading(.965,"A","Biological materials")
    label(.365,.965,"■  Libraries (1,520)",7.1,color=BLUE)
    label(.535,.965,"■  Paired cells (9,608,137)",7.1,color=TEAL)
    paired(.848,.092,list(MATERIAL.values()),mat[["libraries","cells"]].to_numpy())

    heading(.804,"B","Single-site coverage (42 groups · 24 species)")
    ax=fig.add_axes([.205,.355,.742,.425])
    z=counts.to_numpy()
    cmap=LinearSegmentedColormap.from_list("coverage",["#ECF5F4","#A4D4D1","#429D9C","#176276","#143951"])
    img=ax.pcolormesh(np.ma.masked_where(z==0,np.log10(1+z)),cmap=cmap,vmin=0,vmax=6,edgecolors="#D6E1E1",linewidth=.22)
    ax.set(ylim=(len(z),0),xlim=(0,len(order)))
    ax.set_yticks(np.arange(len(z))+.5,counts.index,fontsize=6.2)
    ax.set_xticks(np.arange(len(order))+.5,[s.replace("_"," ")+("*" if s in missing else "") for s in order],
                  rotation=61,ha="right",rotation_mode="anchor",fontsize=6.2,fontstyle="italic")
    ax.tick_params(length=0,pad=2)
    for s in ax.spines.values():s.set_visible(False)
    cbax=fig.add_axes([.738,.800,.208,.007])
    cb=fig.colorbar(img,cax=cbax,orientation="horizontal",ticks=[0,2,4,6])
    cb.ax.tick_params(labelsize=5.8,length=1,pad=1); cb.outline.set_visible(False)
    label(.730,.803,"log₁₀(1 + cells)",6.4,ha="right",color=MUTED)

    # Panel C: Metadata coverage as clean horizontal bar chart
    label(.045,.242,"C",13.5,weight="bold")
    label(.080,.242,"Metadata coverage",9.0,weight="bold",color=MUTED)
    label(.522,.242,"D",13.5,weight="bold")
    label(.557,.242,"Health or study context",9.0,weight="bold",color=MUTED)

    ax_c = fig.add_axes([.265,.052,.135,.162])
    f_items = list(FIELDS.items())
    yc = np.arange(len(f_items))
    c_libs = [int(masks[f].sum()) for f, _ in f_items]
    c_cells = [int(d.loc[masks[f], "cells_retained"].sum()) for f, _ in f_items]
    ax_c.barh(yc, [100 * v / len(d) for v in c_libs], height=.56, color=BLUE, alpha=.88, zorder=2)
    ax_c.set(xlim=(0,100), ylim=(len(f_items)-.5,-.5), xticks=[0,50,100], yticks=[])
    ax_c.set_xticklabels(["0","50","100%"], fontsize=5.8)
    ax_c.tick_params(axis="x", length=0, pad=2)
    ax_c.grid(axis="x", color="#DCE5E5", lw=.5)
    for s in ax_c.spines.values(): s.set_visible(False)
    label(.458,.220,"Libraries",6.6,color=BLUE,weight="bold",ha="right")
    for i,((_,name), nl) in enumerate(zip(f_items, c_libs)):
        row = .052 + .162 * (1 - (i + .5) / len(f_items))
        label(.052, row, name, 6.9)
        label(.458, row, f"{nl:,}", 6.9, ha="right")

    # Panel D: Health or study context as clean paired horizontal bars
    ax_d = fig.add_axes([.715,.072,.130,.142])
    yd = np.arange(len(grouped))
    ax_d.barh(yd-.17, grouped.all_libraries, height=.28, color=BLUE, alpha=.9, zorder=2)
    ax_d.barh(yd+.17, grouped.three_criteria_libraries, height=.28, color=TEAL, alpha=.9, zorder=2)
    ax_d.set(xlim=(0, grouped.all_libraries.max()*1.05), ylim=(len(grouped)-.5,-.5), xticks=[0,300,600], yticks=[])
    ax_d.set_xticklabels(["0","300","600"], fontsize=5.8)
    ax_d.tick_params(axis="x", length=0, pad=2)
    ax_d.grid(axis="x", color="#DCE5E5", lw=.5)
    for s in ax_d.spines.values(): s.set_visible(False)
    label(.898,.220,"All",6.6,color=BLUE,weight="bold",ha="right")
    label(.954,.220,"All 3",6.6,color=TEAL,weight="bold",ha="right")
    for i,r in enumerate(grouped.itertuples(index=False)):
        row = .072 + .142 * (1 - (i + .5) / len(grouped))
        label(.530, row, r.health_context_group, 6.9)
        label(.898, row, f"{r.all_libraries:,}", 6.9, ha="right")
        label(.954, row, f"{r.three_criteria_libraries:,}", 6.9, ha="right")
    label(.530,.046,"Total libraries",7.0,weight="bold")
    label(.898,.046,f"{len(d):,}",7.0,ha="right",weight="bold")
    label(.954,.046,f"{complete.sum():,}",7.0,ha="right",weight="bold")
    source_context = (complete & masks["health_reported"]).sum()
    project_context = (complete & d.health_context_evidence.eq("Project-assigned")).sum()
    assert source_context + project_context == complete.sum()
    for ext in ("pdf","svg","png"):
        fig.savefig(output/("SupplementaryFigure1_tissue_scope."+ext),dpi=300)
    plt.close(fig)
    export_dir = os.environ.get("SCMORA_FIGURE_OUTPUT_DIR")
    if export_dir:
        Path(export_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output/"SupplementaryFigure1_tissue_scope.pdf", Path(export_dir)/"SupplementaryFigure1_tissue_scope.pdf")


if __name__=="__main__":
    render()
