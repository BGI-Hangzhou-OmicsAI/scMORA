"""Draw all six S5 panels directly from archived glial analysis results."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER = RELEASE_ROOT / "source_tables" / "paper"
CASE = RELEASE_ROOT
ANALYSIS = Path(os.environ.get("SCMORA_GLIAL_ANALYSIS_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
SENS = Path(os.environ.get("SCMORA_GLIAL_SENSITIVITY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_sensitivity"))).resolve()
SOURCE = Path(os.environ.get("SCMORA_GLIAL_SUPPORT", str(RELEASE_ROOT / "figures" / "main" / "fig4_assets" / "supporting_info"))).resolve()
DEST = Path(os.environ.get("SCMORA_S5_ROOT", str(Path(__file__).resolve().parent / "figs5_assets"))).resolve()
TYPES = ["Astrocyte","Oligodendrocyte","OPC"]
ABBR = ["Ast","Oli","OPC"]
COL = ["#326CB0","#15806F","#BB6C23"]
INK, GRAY, GRID = "#172E3B","#506470","#D9DDDF"
MODS = ["rna","atac"]
GENES = ["CPE","GABBR1","RNF180","TRMT13"]
STUDIES = ["GSE193688","GSE212630","GSE272082","GSE267831","GSE276656"]
STUDY_NAMES = ["H midbrain","H dlPFC","H PFC","M SN","M mPFC"]
W,H = np.array([210,297])*72/25.4

def read(folder,name):
    return pd.read_csv(folder/(name+".tsv"),sep="\t")

def label(fig,x,y,s,size=7,**kw):
    fig.text(x/W,1-y/H,s,fontsize=size,va="center",**kw)

def axes(fig,x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])

def title(fig,y,letter,s,x=20):
    label(fig,x,y,letter,13,weight="bold")
    label(fig,x+16,y,s,9.3,weight="bold")

def blend(color,strength):
    return 1-(1-np.asarray(to_rgb(color)))*strength

def modality(ax,x,y,mod,color,ms=3.6):
    ax.plot(x,y,ls="none",marker="o" if mod=="rna" else "D",ms=ms,
            mec=color,mfc=color if mod=="rna" else "white",mew=.8)

def robustness(fig):
    title(fig,62,"A","Excluding annotation and example markers")
    title(fig,62,"B","Sensitivity to source-age strata",310)
    ax=axes(fig,54,84,200,100)
    corr=read(SENS,"B_all_pair_correlations_shared_genes")
    corr=corr[corr.human_type==corr.mouse_type]
    ax.plot([.17,.52],[.17,.52],"--",color=GRAY,lw=.7)
    for (t,m),rows in corr.groupby(["human_type","modality"]):
        modality(ax,rows.spearman,rows.spearman_excluding_markers,m,COL[TYPES.index(t)])
    ax.set(xlim=(.17,.52),ylim=(.17,.52),xlabel="All 6,492 eligible genes",ylabel="After exclusion (6,468 genes)")
    ax=axes(fig,345,84,219,100)
    age=read(SENS,"S_age_stratum_shared_genes").set_index(["human_stratum","mouse_stratum","cell_type","modality"])
    for j,pair in enumerate([("younger","younger"),("younger","older"),("older","younger"),("older","older")]):
        for k,t in enumerate(TYPES):
            x=j+(k-1)*.23
            values=[age.at[(*pair,t,m),"spearman"] for m in MODS]
            ax.plot([x-.035,x+.035],values,color="#B7BCC1",lw=.8)
            for off,v,m in zip([-.035,.035],values,MODS):modality(ax,x+off,v,m,COL[k])
    ax.set(ylim=(.15,.55),xlim=(-.45,3.45),xticks=range(4),xticklabels=["Y / Y","Y / O","O / Y","O / O"],
           ylabel="Matched-class Spearman ρ",xlabel="Human / mouse age stratum")
    ax.grid(axis="y",color=GRID,lw=.4)
    for i,t in enumerate(ABBR):label(fig,25+i*36,216,t,7.1,color=COL[i],weight="bold")
    label(fig,147,216,"RNA: filled circle    ATAC: open diamond",6.7,color=GRAY)
    label(fig,322,216,"Y: human <40 years, mouse ≤6 months. O: older samples.",6.4,color=GRAY)

def stability(fig):
    title(fig,237,"C","Minimum bootstrap support across four TSS definitions")
    table=read(SENS,"S_candidate_library_consistency")
    frac=table.groupby(["human_symbol","study_id"]).bootstrap_preference_fraction.min()
    ax=axes(fig,74,255,324,68)
    colors=["#4F424F","#98805C","#8F3156","#767B82","#504777"]
    symbols=["o","s","D","^","v"]
    for y,gene in enumerate(GENES):
        ax.hlines(y,.65,1,color=GRID,lw=.65)
        for i,s in enumerate(STUDIES):
            ax.plot(frac.at[(gene,s)],y+(i-2)*.15,marker=symbols[i],color=colors[i],ms=3.2,ls="none",clip_on=False)
    ax.set(xlim=(.65,1.02),ylim=(3.55,-.55),yticks=range(4),yticklabels=GENES,
           xticks=[.65,.70,.80,.90,1],xlabel="Minimum fraction retaining the study preference")
    ax.grid(axis="x",color=GRID,lw=.45)
    key=axes(fig,415,251,155,78)
    key.set(xlim=(0,1),ylim=(5,-.45));key.axis("off")
    for i,s in enumerate(STUDY_NAMES):
        key.plot(.05,i,symbols[i],color=colors[i],ms=4)
        key.text(.13,i,s,va="center",fontsize=7.1)
    label(fig,417,335,"1,000 library resamples per window",6.3,color=GRAY)

def preferences():
    history=read(RELEASE_ROOT/"source_tables/glial_discovery","gene_preference_all_studies").set_index("human_symbol")
    prof=read(ANALYSIS,"candidate_library_profiles")
    calls=read(ANALYSIS,"candidate_preference_summary").set_index(["dataset_id","human_symbol"])
    cohort=read(ANALYSIS,"cohort").sort_values("analysis_id")
    units=[]
    for sp,alias in [("Rattus_norvegicus","Rat"),("Felis_catus","Cat"),("Bos_taurus","Cow"),("Macaca_mulatta","Mac")]:
        block=cohort[cohort.species==sp]
        for j,r in enumerate(block.itertuples()):
            caption=alias if len(block)==1 else f"{alias} {j+1}"
            if alias=="Mac":caption="Mac 87" if "pcd87_" in r.analysis_id else "Mac 155"
            units.append((r.dataset_id,caption))
    rows=[]
    for mod in MODS:
        for g in GENES:
            for i,(s,caption) in enumerate(zip(STUDIES,STUDY_NAMES)):
                rows.append((mod,g,i,s,caption,history.at[g,f"{s}_{mod}_preferred_type"],history.at[g,f"{s}_{mod}_relative_margin"]))
            for i,(sid,caption) in enumerate(units,5):
                pref=calls.at[(sid,g),mod+"_preferred_type"]
                vals=prof[(prof.dataset_id==sid)&(prof.human_symbol==g)].set_index("cell_type")[mod+"_mean_log1p"]
                margin=np.nan
                if pref in TYPES:
                    assert len(vals)>=2 and vals.notna().all() and vals.idxmax()==pref
                    ordered=np.sort(vals.to_numpy())
                    if ordered[-1]>0:margin=(ordered[-1]-ordered[-2])/ordered[-1]
                rows.append((mod,g,i,sid,caption,pref,margin))
    return pd.DataFrame(rows,columns=["modality","gene","column","unit","label","preferred_type","margin"])

def preference_panel(fig,table,mod,letter,top):
    title(fig,top,letter,f"{mod.upper()} class preferences across studies and libraries")
    data=table[table.modality==mod]
    ax=axes(fig,71,top+19,498,58)
    ax.set(xlim=(-.5,12.95),ylim=(3.55,-1.46));ax.axis("off")
    for i,rows in data.groupby("column"):
        x=i+(.43 if i>=5 else 0)
        ax.text(x,-.95,rows.label.iloc[0],ha="center",va="center",fontsize=6.3)
        for row in rows.itertuples():
            y=GENES.index(row.gene)
            finite=np.isfinite(row.margin)
            if finite:
                idx=TYPES.index(row.preferred_type)
                c=blend(COL[idx],.16+.84*row.margin)
                txt=ABBR[idx]
            else:c,txt="#E6E8E9","—"
            ax.add_patch(Rectangle((x-.485,y-.46),.97,.92,color=c,lw=0))
            ax.text(x,y,txt,ha="center",va="center",fontsize=6.4,
                    color="white" if np.dot(to_rgb(c),[.21,.72,.07])<.49 else INK)
    for y,g in enumerate(GENES):
        ax.text(-.65,y,g,ha="right",va="center",fontsize=7.1,style="italic",clip_on=False)

def locus(fig):
    title(fig,559,"F",r"Native peaks across the rat $\it{Trpm3}$ locus")
    tx=read(SOURCE,"TRPM3_rn7_transcripts").sort_values("tss")
    prof=read(SOURCE,"TRPM3_class_profiles")
    peaks=read(SOURCE,"TRPM3_TSS_peak_membership").set_index(["transcripts","accession"])
    scan=read(SOURCE,"TRPM3_native_peak_tests")
    lib=sorted(prof.accession.unique())
    regions=["RNA",*[f"TSS_{site}" for site in tx.tss],"TSS_union"]
    reference_path = Path(os.environ.get("SCMORA_GLIAL_REFERENCE_ROOT", str(RELEASE_ROOT / "references"))) / "rn7_ncbiRefSeq.txt.gz"
    ref = None
    if reference_path.is_file():
        ref = pd.read_csv(reference_path, sep="\t", header=None, usecols=[1,2,3,4,5,8,9,10,12])
        ref = ref[(ref[12] == "Trpm3") & (ref[2] == "chr1")].set_index(1)
    left=tx.txStart.min()-100000;right=tx.txEnd.max()+100000
    axis=axes(fig,94,584,472,65)
    axis.set(xlim=(left/1e6,right/1e6),ylim=(3.7,-1.1))
    axis.set_yticks([0,1,2,3],["TSS 1 isoform","TSS 2 isoform","Rat 1 peaks","Rat 2 peaks"])
    axis.set_xticks([219.6,219.8,220,220.2,220.4,220.6])
    axis.spines["left"].set_visible(False);axis.tick_params(axis="y",length=0)
    for i,r in enumerate(tx.itertuples()):
        axis.hlines(i,r.txStart/1e6,r.txEnd/1e6,color=GRAY,lw=.65)
        if ref is not None and r.transcript in ref.index:
            rr=ref.loc[r.transcript]
            assert rr[3]=="+" and rr[4]==r.tss and rr[5]==r.txEnd
            starts=np.fromstring(rr[9].strip(","),sep=",");ends=np.fromstring(rr[10].strip(","),sep=",")
            assert len(starts)==len(ends)==rr[8]
            for a,b in zip(starts,ends):
                axis.add_patch(Rectangle((a/1e6,i-.18),(b-a)/1e6,.36,color=INK,lw=.4))
        axis.plot(r.tss/1e6,i,marker=">",color="#88314F",ms=4)
    starts=tx.tss.to_numpy()/1e6
    axis.annotate("",(starts[1],-.63),(starts[0],-.63),arrowprops=dict(arrowstyle="<->",lw=.7,color=GRAY,shrinkA=0,shrinkB=0))
    axis.text(starts.mean(),-.84,f"{np.diff(starts)[0]*1000:.2f} kb",ha="center",va="bottom",fontsize=6.6)
    for i,sid in enumerate(lib):
        frame=scan[scan.accession==sid].drop_duplicates("peak")
        assert len(frame)==[58,80][i]
        axis.vlines((frame.start+frame.end)/2e6,i+1.83,i+2.17,color=("#55565C","#897282")[i],lw=.65)
    label(fig,25,670,"rn7 chr1 (Mb) · transcript span and ±100 kb flanks",6.7,color=GRAY)
    label(fig,312,670,"Nonpromoter peaks: Rat 1, 58 · Rat 2, 80",6.7,color=GRAY)
    label(fig,25,684,"Rat 1 discovery: 7 eligible peak–class tests · minimum BH q = 0.379 · no peak advanced to Rat 2 confirmation.",6.5,color=GRAY)

    label(fig,23,706,"Class signal  ·  mean log1p per 10,000",7.5,weight="bold")
    mat=axes(fig,67,721,183,87);mat.set(xlim=(-.5,3.5),ylim=(5.9,-1.2));mat.axis("off")
    for j,key in enumerate(["RNA","TSS 1","TSS 2","Union"]):
        mat.text(j,-.72,key,ha="center",va="center",fontsize=6.8,weight="bold")
    for i,sid in enumerate(lib):
        vals=prof[prof.accession==sid].pivot(index="cell_type",columns="region",values="mean_log1p").loc[TYPES,regions]
        for k,t in enumerate(TYPES):
            y=i*3.25+k
            mat.text(-.58,y,ABBR[k],color=COL[k],ha="right",va="center",fontsize=6.7,clip_on=False)
            if k==0:mat.text(-1.03,y,"Rat "+str(i+1),ha="right",va="center",fontsize=6.5,weight="bold",clip_on=False)
            for j,region in enumerate(regions):
                value=vals.at[t,region]
                ratio=value/vals[region].max()
                mat.add_patch(Rectangle((j-.47,y-.45),.94,.90,color=blend(COL[k],.09+.31*ratio),lw=0))
                mat.text(j,y,f"{value:.3f}",ha="center",va="center",fontsize=6.7,weight="bold" if ratio==1 else "normal")
    label(fig,25,819,"Intensity is scaled to the maximum in each library and column.",6.1,color=GRAY)

    label(fig,294,706,"Native peaks relative to each TSS",7.5,weight="bold")
    for i,r in enumerate(tx.itertuples()):
        ax=axes(fig,309+136*i,741,116,42);ax.set(xlim=(-2000,2000),ylim=(1.4,-.5))
        ax.set_title(f"TSS {i+1} · {r.transcript}\n{r.tss:,} bp",fontsize=6.8,pad=3)
        for k,sid in enumerate(lib):
            interval=peaks.at[(r.transcript,sid),"peaks"].split(":")[1]
            a,b=map(int,interval.split("-"));x=a-r.tss
            ax.hlines(k,-2000,2000,color=GRID,lw=.6)
            ax.barh(k,b-a,left=x,height=.31,color=["#55565C","#897282"][k])
            if i==1 and k==1:
                ax.axvline(b-r.tss,ymin=0,ymax=.23,ls="--",color="#922D48",lw=.8)
                ax.text(b-r.tss,.74,f"{b-r.tss:,} bp".replace("-","−"),ha="center",va="bottom",fontsize=5.9,color="#922D48")
        ax.axvline(0,ls=":",color=INK,lw=.7)
        ax.set(xticks=[-2000,0,2000],xticklabels=["−2","0","+2"],yticks=[0,1],yticklabels=["Rat 1","Rat 2"] if i==0 else ["",""])
        ax.tick_params(length=0);ax.spines[:].set_visible(False)
    label(fig,435,804,"Position relative to TSS (kb)",6.4,ha="center",color=GRAY)
    label(fig,435,819,"Downstream window: no overlap between the two native peaks.",6.1,ha="center",color=GRAY)

def render():
    style={"font.family":"Arial","font.size":7,"axes.labelsize":7,"xtick.labelsize":6.4,
           "ytick.labelsize":6.6,"axes.spines.top":False,"axes.spines.right":False,
           "axes.linewidth":.55,"axes.edgecolor":GRAY,"text.color":INK,"axes.labelcolor":INK,
           "pdf.fonttype":42,"svg.fonttype":"none","savefig.facecolor":"white"}
    with plt.rc_context(style):
        fig=plt.figure(figsize=(W/72,H/72))
        label(fig,20,21,"Supplementary Figure S5",14,weight="bold")
        label(fig,20,40,"Robustness of glial preferences and native-peak evidence across species",10)
        robustness(fig);stability(fig)
        prefs=preferences()
        target=DEST/"supporting_info";target.mkdir(parents=True,exist_ok=True)
        prefs.to_csv(target/"S5DE_preference_margins.tsv",sep="\t",index=False,na_rep="NA")
        preference_panel(fig,prefs,"rna","D",358)
        preference_panel(fig,prefs,"atac","E",443)
        label(fig,30,535,"Winner color  ·  relative margin",6.7)
        key=axes(fig,145,525,157,18);key.set(xlim=(0,3),ylim=(0,1));key.axis("off")
        for i,v in enumerate([.05,.5,.95]):
            for j,c in enumerate(COL):key.add_patch(Rectangle((i+j*.12,.22),.118,.56,color=blend(c,.16+.84*v),lw=0))
            key.text(i+.43,.5,str(v),va="center",fontsize=6.3)
        label(fig,309,535,"Gray: unavailable   ·   Gap: five study means | eight libraries",6.5,color=GRAY)
        locus(fig)
        folder=DEST/"figures";folder.mkdir(parents=True,exist_ok=True)
        for ext in ["pdf","svg","png"]:
            fig.savefig(folder/("Figure_S5_glial_sensitivity_and_extension."+ext),dpi=300)
        plt.close(fig)

if __name__=="__main__":
    render()
