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
    def heading(y,letter,title):
        label(.045,y,letter,13,weight="bold")
        label(.088,y,title,11,weight="bold")
    def paired(y,h,labels,values):
        ax = fig.add_axes([.365,y,.338,h])
        n=len(labels)
        yy=np.arange(n)
        for off,col,j in [(-.17,BLUE,0),(.17,TEAL,1)]:
            ax.barh(yy+off,values[:,j]/totals[j]*100,height=.25,color=col,zorder=2)
        ax.set(xlim=(0,100),ylim=(n-.5,-.5),xticks=[0,25,50,75,100],yticks=[])
        ax.set_xticklabels(["0","25","50","75","100%"],fontsize=6.1)
        ax.tick_params(axis="x",length=0,pad=2)
        ax.grid(axis="x",color="#DCE5E5",linewidth=.6)
        for s in ax.spines.values():s.set_visible(False)
        for i,name in enumerate(labels):
            row=y+h*(1-(i+.5)/n)
            label(.058,row,name,7.25)
            label(.798,row,f"{values[i,0]:,}",7.3,ha="right")
            label(.951,row,f"{values[i,1]:,}",7.3,ha="right")
        label(.798,y+h+.006,"Libraries",6.7,color=BLUE,weight="bold",ha="right")
        label(.951,y+h+.006,"Paired cells",6.7,color=TEAL,weight="bold",ha="right")

    label(.045,.976,"Supplementary Figure S1",14,weight="bold")
    label(.045,.955,"Biological materials, sampling sites and metadata coverage",11,color=MUTED)
    heading(.920,"A","Biological materials across the release")
    label(.058,.893,"Share of all",7,color=MUTED)
    label(.151,.893,"■  1,520 libraries",7.2,color=BLUE)
    label(.310,.893,"■  9,608,137 paired cells",7.2,color=TEAL)
    paired(.797,.078,list(MATERIAL.values()),mat[["libraries","cells"]].to_numpy())
    material_note=f"Of {tissue.sum():,} tissue libraries, {len(native):,} have one native site and {unassigned.get('mixed_sites',0)} pool multiple sites."
    if unassigned.get("not_reported",0):
        material_note+=f" Another {unassigned['not_reported']} have an unspecified site."
    label(.058,.768,material_note,7.2)
    label(.058,.752,f"Fig. 1C excludes {unassigned.sum()} tissue libraries and {(~tissue).sum()} libraries of other materials ({len(outside)} libraries, {outside.cells_retained.sum():,} cells).",7.2)
    heading(.719,"B","Single-site coverage across the 24 species")
    label(.058,.695,f"{len(counts)} anatomical groups  ·  {len(native):,} libraries  ·  {native.cells_retained.sum():,} paired cells",7.3,color=MUTED)
    ax=fig.add_axes([.205,.302,.742,.374])
    z=counts.to_numpy()
    cmap=LinearSegmentedColormap.from_list("coverage",["#ECF5F4","#A4D4D1","#429D9C","#176276","#143951"])
    img=ax.pcolormesh(np.ma.masked_where(z==0,np.log10(1+z)),cmap=cmap,vmin=0,vmax=6,edgecolors="#D6E1E1",linewidth=.22)
    ax.set(ylim=(len(z),0),xlim=(0,len(order)))
    ax.set_yticks(np.arange(len(z))+.5,counts.index,fontsize=6.1)
    ax.set_xticks(np.arange(len(order))+.5,[s.replace("_"," ")+("*" if s in missing else "") for s in order],
                  rotation=61,ha="right",rotation_mode="anchor",fontsize=6.1,fontstyle="italic")
    ax.tick_params(length=0,pad=2)
    for s in ax.spines.values():s.set_visible(False)
    cbax=fig.add_axes([.735,.694,.208,.006])
    cb=fig.colorbar(img,cax=cbax,orientation="horizontal",ticks=[0,2,4,6])
    cb.ax.tick_params(labelsize=5.7,length=1,pad=1); cb.outline.set_visible(False)
    label(.727,.697,"log₁₀(1 + cells)",6.3,ha="right",color=MUTED)
    label(.058,.211,"White squares contain no eligible cells. * All 8 M. fascicularis and 3 C. griseus libraries are cell cultures.",7.0)
    label(.058,.198,"All 11 S. bicolor libraries represent whole-organism or developmental material.",7.0)
    label(.045,.173,"C",13,weight="bold")
    label(.080,.173,"Metadata coverage",10.5,weight="bold")
    label(.517,.173,"D",13,weight="bold")
    label(.552,.173,"Health or disease context",10.5,weight="bold")
    def rule(left, right, y):
        fig.add_artist(plt.Line2D([left,right],[y,y],transform=fig.transFigure,
                                  color="#C5D3D5",linewidth=.5))
    label(.054,.152,"Attribute",7,color=MUTED,weight="bold")
    label(.379,.152,"Libraries",7,color=BLUE,weight="bold",ha="right")
    label(.476,.152,"Paired cells",7,color=TEAL,weight="bold",ha="right")
    rule(.054,.476,.145)
    for i,(field,name) in enumerate(FIELDS.items()):
        row=.135-.0122*i
        mask=masks[field]
        label(.054,row,name,7.1)
        label(.379,row,f"{mask.sum():,}",7.1,ha="right")
        label(.476,row,f"{d.loc[mask,'cells_retained'].sum():,}",7.1,ha="right")
    label(.525,.152,"Context group",7,color=MUTED,weight="bold")
    label(.833,.152,"All libraries",7,color=BLUE,weight="bold",ha="right")
    label(.951,.152,"All 3 criteria",7,color=TEAL,weight="bold",ha="right")
    rule(.525,.951,.145)
    for i,r in enumerate(grouped.itertuples(index=False)):
        row=.135-.0122*i
        label(.525,row,r.health_context_group,7.1)
        for value, color, offset in ((r.all_libraries, BLUE, .0018),
                                     (r.three_criteria_libraries, TEAL, -.0018)):
            width = .066 * value / grouped.all_libraries.max()
            fig.add_artist(plt.Rectangle((.707, row + offset - .0012), width, .0024,
                                         transform=fig.transFigure, color=color, linewidth=0))
        label(.833,row,f"{r.all_libraries:,}",7.1,ha="right")
        label(.951,row,f"{r.three_criteria_libraries:,}",7.1,ha="right")
    rule(.525,.951,.0655)
    label(.525,.055,"Total libraries",7.2,weight="bold")
    label(.833,.055,f"{len(d):,}",7.2,ha="right",weight="bold")
    label(.951,.055,f"{complete.sum():,}",7.2,ha="right",weight="bold")
    source_context = (complete & masks["health_reported"]).sum()
    project_context = (complete & d.health_context_evidence.eq("Project-assigned")).sum()
    assert source_context + project_context == complete.sum()
    label(.054,.030,"D requires a verified library-level GSM, one native sampling site and an assigned context.",7.0,color=MUTED)
    label(.054,.016,f"Of the {complete.sum():,} qualifying libraries ({d.loc[complete,'cells_retained'].sum():,} cells), {source_context:,} have source-supported context and {project_context:,} have project-assigned context.",7.0,color=MUTED)
    for ext in ("pdf","svg","png"):
        fig.savefig(output/("SupplementaryFigure1_tissue_scope."+ext),dpi=300)
    plt.close(fig)
    export_dir = os.environ.get("SCMORA_FIGURE_OUTPUT_DIR")
    if export_dir:
        Path(export_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output/"SupplementaryFigure1_tissue_scope.pdf", Path(export_dir)/"SupplementaryFigure1_tissue_scope.pdf")


if __name__=="__main__":
    render()
