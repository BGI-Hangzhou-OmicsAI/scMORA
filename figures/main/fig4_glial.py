"""Render the current cross-species glial figure from its archived numerical tables."""
import os
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Polygon
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
TABLES = Path(os.environ.get("SCMORA_GLIAL_ANALYSIS_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
DISCOVERY = Path(os.environ.get("SCMORA_GLIAL_DISCOVERY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_discovery"))).resolve()
DEST = Path(os.environ.get("SCMORA_FIGURE_OUTPUT_DIR", str(Path(__file__).resolve().parent / "fig4_assets" / "figures"))).resolve()
INPUT_SUPPORT = Path(os.environ.get("SCMORA_GLIAL_SUPPORT", str(Path(__file__).resolve().parent / "fig4_assets" / "supporting_info"))).resolve()
SUPPORT = Path(os.environ.get("SCMORA_FIGURE_SUPPORT_DIR", str(Path(__file__).resolve().parent / "fig4_assets" / "generated_supporting_info"))).resolve()
CLASSES = ["Astrocyte", "Oligodendrocyte", "OPC"]
SHORT = ["Ast", "Oli", "OPC"]
COLORS = ["#326CB0", "#15806F", "#BB6C23"]
INK, MUTED, LINE = "#172E3B", "#506470", "#CED9DD"
SP = ["Homo_sapiens", "Mus_musculus", "Rattus_norvegicus", "Felis_catus", "Bos_taurus"]
SPECIES = ["Human", "Mouse", "Rat", "Cat", "Cow"]
MARKERS = ["SLC4A4", "PLP1", "PDGFRA"]
EXAMPLES = MARKERS + ["AIFM3", "KSR2"]
MODS = ["rna", "atac"]
DIV = LinearSegmentedColormap.from_list("profiles", ["#405558", "#FCF8EF", "#842B50"])
FRAC = LinearSegmentedColormap.from_list("replication", ["#F6F3F6", "#D6C6D4", "#B098B1", "#755673"])
plt.rcParams.update({"font.family":"Arial","font.size":7,"pdf.fonttype":42,"svg.fonttype":"none","savefig.facecolor":"white"})
WIDTH, HEIGHT = np.array([210,297])*72/25.4
fig = plt.figure(figsize=(WIDTH/72,HEIGHT/72))
# Panel coordinates use the original A–F layout with room below for panel G.
ax = fig.add_axes([0,0,1,1],xlim=(0,WIDTH),ylim=(950,0))
ax.set_axis_off()

def read(name,folder=TABLES):
    return pd.read_csv(folder/(name+".tsv"),sep="\t")

def text(x,y,s,size=7,*,color=INK,bold=False,align="left",italic=False,family="Arial",angle=0):
    return ax.text(x,y,str(s),fontsize=size,ha=align,va="center",color=color,
                   fontweight="bold" if bold else "normal",fontstyle="italic" if italic else "normal",
                   fontfamily=family,rotation=angle,rotation_mode="anchor",zorder=6)

def rect(x,y,w,h,fill,edge="none",lw=.5):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,linewidth=lw,zorder=2))

def line(x,y,xx,yy,color=LINE,lw=.65):
    ax.plot([x,xx],[y,yy],color=color,lw=lw,solid_capstyle="butt",zorder=4)

def arrow(x,y,xx):
    line(x,y,xx-3,y,MUTED,.9)
    ax.add_patch(Polygon([(xx-4,y-2.3),(xx,y),(xx-4,y+2.3)],color=MUTED,lw=0))

def symbol(x,y,shape,fill,edge=None,ms=4):
    ax.plot(x,y,marker=shape,ms=ms,mfc=fill,mec=edge or fill,mew=.9,ls="none",zorder=5)

def panel(x,y,letter,title):
    text(x,y,letter,14,bold=True)
    text(x+17,y,title,10.2,bold=True)

def legend_bar(x,y,w,cmap,ticks):
    for j in range(64):
        rect(x+j*w/64,y,w/64+.05,4,cmap(j/63))
    for f,v in ticks:
        text(x+w*f,y+10,v,6.4,align="center",color=MUTED)

def wrapped(x,y,value,width,size=8.6):
    prop=FontProperties(family="Times New Roman",size=size)
    words=[]
    for word in value.split():
        trial=" ".join(words+[word])
        if words and TextPath((0,0),trial,prop=prop).get_extents().width>width:
            text(x,y," ".join(words),size,family="Times New Roman")
            words=[]; y+=11
        words.append(word)
    text(x,y," ".join(words),size,family="Times New Roman")
    return y+14

co=read("cohort").sort_values("analysis_id")
order=[d for s in SP[2:]+["Macaca_mulatta"] for d in co.loc[co.species==s,"dataset_id"]]
labels=["Rat 1","Rat 2","Cat 1","Cat 2","Cat 3","Cow","PCD87","PCD155"]
assert len(order)==8 and "pcd87_" in co.set_index("dataset_id").at[order[6],"analysis_id"]
disc=read("analyzed_cells_by_library_type",DISCOVERY)
cells=disc.pivot(index="dataset_id",columns="cell_type",values="n_cells")[CLASSES].dropna()
cells=cells[(cells>=50).all(axis=1)]
assert len(cells)==37 and cells.sum().sum()==87666 and co.analysis_cells.sum()==15252
ref=read("gene_preference_all_studies",DISCOVERY)
ref=ref[ref.both_modalities_same_preference_all_studies]
nprog=ref.GSE193688_rna_preferred_type.value_counts()
assert nprog.reindex(CLASSES).tolist()==[68,58,142]
common=read("five_species_assessable_background")
tested=read("five_species_fixed_program_genes")
strict=tested[tested.strict_same_preference_all_five_species]
class_sizes=strict.expected_type.value_counts().reindex(CLASSES)
heat = read("five_species_93_gene_heatmap")
def min_species_margins():
    means = heat.pivot(index=["human_symbol","species","modality"], columns="cell_type", values="mean_log1p")
    ordered = np.sort(means[CLASSES].to_numpy(), axis=1)
    margins = pd.Series((ordered[:,-1]-ordered[:,-2])/ordered[:,-1], index=means.index)
    wide = margins.unstack(["species","modality"])
    assert wide.shape == (93,10) and wide.notna().all().all()
    ranks = strict[["human_symbol","expected_type"]].set_index("human_symbol").copy()
    ranks["min_margin"] = wide.min(axis=1)
    for sp,mod in wide.columns:
        ranks[sp+"_"+mod] = wide[(sp,mod)]
    ranks["expected_type"] = pd.Categorical(ranks.expected_type, CLASSES, ordered=True)
    return ranks.reset_index().sort_values(["expected_type","min_margin","human_symbol"],ascending=[True,False,True])
ranked = min_species_margins()
genes = ranked.human_symbol.tolist()
assert (len(common),len(tested),tested.same_preference_all_five_species.sum(),len(genes))==(3662,166,116,93)
assert class_sizes.tolist()==[23,21,49]

def cohort():
    panel(19,19,"A","Glial cohorts and frozen reference program")
    text(575,19,"6 species   ·   45 libraries   ·   102,918 paired glial cells",7.3,align="right",color=MUTED)
    counts=cells.join(disc[["dataset_id","species"]].drop_duplicates().set_index("dataset_id"))
    census=pd.concat([counts,co[["species",*CLASSES]]]).groupby("species")
    totals=census[CLASSES].sum()
    names={"Homo_sapiens":"Human","Macaca_mulatta":"Macaque","Mus_musculus":"Mouse",
           "Rattus_norvegicus":"Rat","Felis_catus":"Cat","Bos_taurus":"Cow"}
    roles=["Discovery","Fetal dlPFC","Discovery","Cortex","Cortex","Cortex"]
    ys={sp:46+13*i for i,sp in enumerate(names)}
    # Figure 1B's archived Newick has unquoted species names and no branch lengths.
    newick=(RELEASE_ROOT/"figures/main/fig1_assets/supporting_info/species_tree.nwk").read_text().strip().rstrip(";")
    tree=json.loads(re.sub(r"[A-Za-z_]+",lambda m:json.dumps(m[0]),newick).replace("(","[").replace(")","]"))
    def prune(node):
        if isinstance(node,str):return node if node in names else None
        children=[branch for child in node if (branch:=prune(child)) is not None]
        if len(children)==1:return children[0]
        return children or None
    def draw(node,depth):
        if isinstance(node,str):return 70,ys[node]
        x=23+12*depth
        children=[draw(child,depth+1) for child in node]
        yy=[y for _,y in children]
        line(x,min(yy),x,max(yy),MUTED)
        for xx,y in children:line(x,y,xx,y,MUTED)
        return x,np.mean(yy)
    draw(prune(tree),0)
    for x,label in [(75,"Species"),(133,"Role"),(195,"Libs"),(226,"Glial cell counts (linear scale)"),(378,"Cells")]:
        text(x,33,label,6.6,color=MUTED,bold=True)
    max_total=totals.sum(axis=1).max()
    for (sp,name),role in zip(names.items(),roles):
        y=ys[sp]; left=226
        text(75,y,name,7.2,bold=True);text(133,y,role,6.8);text(204,y,census.size()[sp],7.1,align="right")
        for k,t in enumerate(CLASSES):
            w=138*totals.at[sp,t]/max_total
            if w:rect(left,y-3,w,6,COLORS[k])
            left+=w
        text(401,y,f"{int(totals.loc[sp].sum()):,}",7,align="right")
    line(413,35,413,114)
    text(426,45,"Discovery  ·  Human + mouse",7.7,bold=True)
    text(426,59,"87,666 cells · 5 studies",7)
    text(426,73,"268 joint-preference genes frozen",7.3,bold=True)
    text(426,92,"Extension  ·  15,252 cells",7.7,bold=True)
    text(426,106,"8 libraries · 2 studies",7)
    for x,t,c in zip([21,118,242],["Ast  Astrocyte","Oli  Oligodendrocyte","OPC  Oligodendrocyte precursor cell"],COLORS):
        rect(x,122,5,5,c);text(x+8,124.5,t,6.9)
    text(574,124.5,"Macaque: Ast and OPC only",6.7,align="right",color=MUTED)
    line(20,137,575,137)


def correlations():
    panel(19,153,"B","Class matching to the fixed reference")
    corr=read("program_correlations").set_index(["dataset_id","modality","new_type","reference_type"]).sort_index()
    xscale=lambda r:196+(r+.65)/1.3*75
    for m,(x,mod) in enumerate(zip([70,129],MODS)):
        text(x+22,175,mod.upper(),7.8,bold=True,align="center")
        for n,t in enumerate(SHORT):text(x+7.5+n*15,187,t,6.1,bold=True,color=COLORS[n],align="center")
        for i,did in enumerate(order[:6]):
            y=197+i*22
            if m==0:text(20,y+8,labels[i],6.9)
            mat=corr.loc[(did,mod)]
            for k,t in enumerate(CLASSES):
                if i==0 and m==0:text(x-4,y+k*5.8+2.7,SHORT[k],5.7,align="right",color=COLORS[k])
                for n,u in enumerate(CLASSES):
                    r=mat.loc[(t,u)]
                    best=bool(r.row_best and r.column_best)
                    rect(x+n*15,y+k*5.8,14.6,5.6,DIV((r.spearman+.65)/1.30),INK if best else "none",.55)
            inner=mat.loc[mat.same_class,"spearman"].min()
            outer=mat.loc[~mat.same_class,"spearman"].max()
            yy=y+5+m*7
            ax.plot([xscale(outer),xscale(inner)],[yy,yy],color=MUTED,lw=.8,ls="--" if m else "-")
            line(xscale(outer),yy-2,xscale(outer),yy+2,INK)
            line(xscale(inner),yy,xscale(mat.loc[mat.same_class,"spearman"].max()),yy,INK,1.8)
            symbol(xscale(inner),yy,"D" if m else "o","white" if m else INK,INK,3.0)
        for i,did in enumerate(order[6:]):
            y=340+i*13
            v=corr.loc[(did,mod,"Astrocyte","Astrocyte"),"spearman"]
            if m==0:text(20,y,labels[6+i],7)
            symbol(x+9,y,"D" if m else "o","white" if m else INK,INK,3.5)
            text(x+16,y,f"{v:.3f}",7)
    text(234,174,"Matched vs other",7,bold=True,align="center")
    for v in [-.6,0,.6]:text(xscale(v),187,f"{v:g}",5.8,align="center",color=MUTED)
    line(20,328,273,328)
    text(234,339,"Matched ρ, all six libraries",6.1,align="center",color=MUTED)
    values=corr.reset_index()
    for m,mod in enumerate(MODS):
        matched=values.loc[values.dataset_id.isin(order[:6]) & values.same_class & values.modality.eq(mod),"spearman"]
        text(234,349+m*8,f"{mod.upper()}  {matched.min():.3f}–{matched.max():.3f}",6.1,align="center",color=MUTED)
    text(20,370,"Spearman ρ",6.7);legend_bar(67,365,72,DIV,[(0,"−0.65"),(.5,"0"),(1,"0.65")])
    text(150,369,"Outline: mutual best class match",6.4)
    text(20,388,"Tick: strongest other class   ·   Thick segment: range of matched classes",6.4,color=MUTED)


def replication():
    panel(290,153,"C","Retention and enrichment of fixed programs")
    df=read("fixed_program_transfer").set_index(["dataset_id","cell_type"])
    assert len(df)==22 and np.all(df.q_value<.05)
    x,w=340,29
    for j,label in enumerate(["R1","R2","C1","C2","C3","Cow","87","155"]):text(x+(j+.5)*w,188,label,6.8,bold=True,align="center")
    for start,n,name in [(0,2,"Rat"),(2,3,"Cat"),(5,1,"Cow"),(6,2,"Macaque")]:
        text(x+(start+n/2)*w,174,name,6.8,align="center");line(x+start*w+1,180,x+(start+n)*w-1,180)
    def ring(x,y,odds):
        # An unfilled circle with area proportional to the actual odds ratio.
        symbol(x,y,"o","none",INK,np.sqrt(odds)*.65)
    for i,t in enumerate(CLASSES):
        y=196+i*27;text(x-5,y+13,f"{SHORT[i]} [{nprog[t]}]",6.8,bold=True,align="right",color=COLORS[i])
        for j,did in enumerate(order):
            left=x+w*j
            if (did,t) not in df.index:
                rect(left,y,w-1,25,"#ECECEF");text(left+w/2,y+14,"N/A",6.4,align="center");continue
            r=df.loc[(did,t)];v=r.joint_fraction
            rect(left,y,w-1,25,FRAC((v-.70)/.25))
            ring(left+w-5,y+5,r.odds_ratio)
            text(left+w/2,y+15,f"{int(r.joint_matches)}/{int(r.assessable_program)}",6.4,align="center",color="white" if v>=.865 else INK)
    text(294,285,"Retained",6.5);legend_bar(329,281,61,FRAC,[(0,"70%"),(1,"95%")])
    text(412,285,"Odds ratio",6.5)
    for x0,odds in [(458,6),(485,30),(520,100)]:
        ring(x0,285,odds);text(x0+6,285,str(odds),6.3)
    line(294,303,573,303)
    text(294,315,"Fetal macaque endpoints  ·  common assessable genes",7.5,bold=True)
    common_counts=read("macaque_common_counts",INPUT_SUPPORT).set_index("expected_program")
    for i,t in enumerate(["Astrocyte","OPC"]):
        r=common_counts.loc[t];base=306+i*135
        text(base,331,SHORT[CLASSES.index(t)],6.8,bold=True,color=COLORS[CLASSES.index(t)])
        for j,col in enumerate(["matches_PCD87","matches_PCD155"]):
            xx=base+25+j*64;yy=372-(r[col]/r.n-.70)*145
            if j==0:first=(xx,yy)
            else:line(*first,xx,yy,COLORS[CLASSES.index(t)],1.2)
            symbol(xx,yy,"o",COLORS[CLASSES.index(t)],ms=3.2)
            text(xx,yy-9,f"{int(r[col])}/{int(r.n)}",6.9,align="center")
            text(xx,385,["PCD87","PCD155"][j],6.2,align="center",color=MUTED)


def ribbon(x0,y0,x1,y1,height,color):
    u=np.linspace(0,1,48)
    x=x0+(x1-x0)*u
    top=y0+(y1-y0)*u*u*(3-2*u)
    ax.fill_between(x,top,top+height,facecolor=color,lw=0,zorder=1)


def funnel():
    panel(19,411,"D","Fates of the frozen reference genes")
    split=read("five_species_outcome_counts",INPUT_SUPPORT).set_index("category").total
    scale=.37
    text(20,436,"268 reference",7.0,bold=True)
    text(79,436,"166 assessable",7.0,bold=True)
    src=452;mid=452;dest=445
    rect(21,src,3,len(ref)*scale,"#657580")
    ribbon(24,src,83,mid,len(tested)*scale,"#BFCCD0")
    lost=len(ref)-len(tested)
    ribbon(24,src+len(tested)*scale,83,535,lost*scale,"#E1E3E3")
    rect(83,535,3,lost*scale,"#C4C8CA");text(89,565,f"{lost} unavailable",6.5,color=MUTED)
    rect(83,mid,3,len(tested)*scale,"#697D83")
    outcomes=[("strict","Strict core","#66536E"),("direction_only","Below margin","#BBA8BB"),
              ("RNA_only","RNA only","#8596A7"),("ATAC_only","ATAC only","#A89783"),("neither","Both change","#998E9B")]
    offset=0
    for key,label,c in outcomes:
        n=int(split[key]);h=n*scale
        ribbon(86,mid+offset,144,dest,h,c)
        rect(144,dest,3,h,c)
        if key=="strict":
            text(151,436,f"{n} strict core",7.0,bold=True)
            origin=dest;target=dest
            for t,size,col in zip(SHORT,class_sizes,COLORS):
                hh=size*scale
                ribbon(147,origin,174,target,hh,col);rect(174,target,3,hh,col)
                text(180,target+hh/2,f"{size} {t}",6.8,bold=True,color=col)
                origin+=hh;target+=hh+2
            dest+=6
        else:text(151,dest+h/2,f"{n}  {label}",6.5)
        offset+=h;dest+=h+7
    text(21,584,f"{len(strict)}/{len(tested)} assessable ({len(strict)/len(tested):.1%}) · {len(strict)}/{len(ref)} frozen ({len(strict)/len(ref):.1%})",6.8,color=MUTED)
    text(21,597,"Strict margin: RNA ≥ 0.15 · ATAC ≥ 0.10",6.7,color=MUTED)

def heatmaps():
    panel(242,412,"E","Expression and promoter accessibility of 93 core genes")
    table=heat
    start_y=451; dy=1.35; dx=6.85; borders=np.r_[0,np.cumsum(class_sizes)]
    for x,mod in zip([298,429],MODS):
        text(x+7.5*dx,430,mod.upper(),8.1,bold=True,align="center")
        for j,letter in enumerate("HMRCB"):
            text(x+(j*3+1.5)*dx,443,letter,6.8,align="center")
        cols=pd.MultiIndex.from_product([SP,CLASSES],names=["species","cell_type"])
        z=table[table.modality==mod].pivot(index="human_symbol",columns=["species","cell_type"],values="z").loc[genes,cols]
        assert z.shape==(93,15) and np.isfinite(z.values).all()
        polys=[]; faces=[]
        for i,row in enumerate(z.to_numpy()):
            for j,v in enumerate(row):
                xx=x+j*dx; yy=start_y+i*dy
                polys.append([(xx,yy),(xx+dx,yy),(xx+dx,yy+dy),(xx,yy+dy)])
                faces.append(DIV((v+1.5)/3))
        ax.add_collection(PolyCollection(polys,facecolors=faces,edgecolors="face",linewidths=.04,zorder=2))
        for j in range(3,15,3):line(x+j*dx,start_y,x+j*dx,start_y+93*dy,"white",.8)
        for k in borders[1:-1]:line(x,start_y+k*dy,x+15*dx,start_y+k*dy,"white",.65)
        for j in range(15):rect(x+j*dx,start_y-3.4,dx-.25,2.4,COLORS[j%3])
    for i,t in enumerate(SHORT):
        y=start_y+borders[i]*dy
        rect(292,y,3.3,class_sizes.iloc[i]*dy,COLORS[i])
        text(287,y+class_sizes.iloc[i]*dy/2,f"{t} ({class_sizes.iloc[i]})",7,color=COLORS[i],align="right",bold=True)
    previous=start_y-8
    for g in sorted(EXAMPLES,key=genes.index):
        y=start_y+(genes.index(g)+.5)*dy
        label_y=max(y,previous+7.1)
        line(532,y,539,label_y,MUTED,.55);text(541,label_y,g,6.6,italic=True)
        previous=label_y
    text(246,590,"Ast / Oli / OPC per species · rows by minimum margin",6.8,color=MUTED)
    legend_bar(449,584,74,DIV,[(0,"−1.5"),(.5,"0"),(1,"1.5")])
    text(531,586,"Gene z",6.7,color=MUTED)

def scores():
    panel(19,619,"F","Cell-type preference of reference markers and core examples")
    symbol(463,619,"o",INK,ms=4);text(469,619,"RNA",7.2)
    symbol(516,619,"D","white",INK,4);text(523,619,"ATAC",7.2)
    tab=read("figure4F_preference_scores",INPUT_SUPPORT).set_index(["human_symbol","cohort","modality"])
    keys=SP+["Macaque_pcd87","Macaque_pcd155"]
    assert tab.preference_score.dropna().between(0,1.05).all()
    for k,(g,idx) in enumerate(zip(EXAMPLES,[0,1,2,0,2])):
        x=42+108*k; w=96
        c=COLORS[idx]
        text(x+w/2,645,f"{g}  ·  {SHORT[idx]}",7.9,bold=True,italic=True,align="center",color=c)
        def y(v): return 716-63*v/1.05
        for v in [0,.5,1]:
            yy=y(v);line(x-4,yy,x+w,yy,MUTED if v==0 else LINE,.8 if v==0 else .45)
            if k==0:text(x-8,yy,f"{v:g}",6.6,align="right")
        for j,key in enumerate(keys):
            xx=x+4+j*14.6
            text(xx,724,["H","M","R","C","B","87","155"][j],7,align="center")
            vv=[tab.at[(g,key,mod),"preference_score"] for mod in MODS]
            if np.isnan(vv).all():
                text(xx,y(.48),"N/A",5.8,color=MUTED,align="center");continue
            if np.isfinite(vv).all():line(xx,y(vv[0]),xx,y(vv[1]),c,.9)
            if np.isfinite(vv[0]):symbol(xx,y(vv[0]),"o",c,ms=4.1)
            if np.isfinite(vv[1]):symbol(xx,y(vv[1]),"D","white",c,4)
    text(17,682,"Preference score",7,align="center",angle=90)
    for left,right,label in [(42,354,"Prespecified reference markers"),(366,570,"Selected from the strict core")]:
        rect(left,626,right-left,11,"#F0F1F2")
        text((left+right)/2,631,label,6.7,align="center",color=MUTED)
        line(left,637,right,637)
    text(297,740,"H  Human     M  Mouse     R  Rat     C  Cat     B  Cow     87 / 155  Fetal macaque (postconception day)",7,align="center",color=MUTED)

def screen_comparison():
    panel(19,766,"G","Strict RNA and promoter ATAC replication in rat, cat and cow")
    results = read("screen_replication", TABLES)
    results = results.set_index(["stratum", "level", "screen"], verify_integrity=True)
    columns = [("overall", "all", "Overall"),
               ("cell_class", "Astrocyte", "Ast"),
               ("cell_class", "Oligodendrocyte", "Oli"),
               ("cell_class", "OPC", "OPC"),
               ("min_rna_margin", "0.15-0.30", "0.15–0.30"),
               ("min_rna_margin", "0.30-0.50", ">0.30–0.50"),
               ("min_rna_margin", ">0.50", ">0.50")]
    start, step = 120, 65
    for label, first, count in [("Preferred class", 1, 3), ("Minimum discovery RNA margin", 4, 3)]:
        left = start + step * first
        right = left + step * count - 4
        text((left+right)/2,785,label,7,bold=True,align="center")
        line(left,791,right,791)
    text(20,802,"Discovery criteria met",7,bold=True)
    for j, (_, _, label) in enumerate(columns):
        text(start+(j+.5)*step-2,802,label,7.2,bold=True,align="center")
    for y, screen, label, color in [(818, "RNA+ATAC", "RNA and ATAC", "#165A64"),
                                    (840, "RNA alone", "RNA only", "#674A65")]:
        text(20,y+2,label,7.3,color=color,bold=True)
        for j, (stratum, level, _) in enumerate(columns):
            value = results.loc[(stratum, level, screen)]
            n, k = int(value.genes), int(value.joint_strict)
            left, bar_width = start + j*step + 2, step - 8
            text(left+bar_width/2,y,f"{k/n:.1%} ({k}/{n})",6.8,align="center",color=color)
            rect(left,y+6,bar_width,3,"#E7ECEE")
            rect(left,y+6,bar_width*k/n,3,color)
    text(20,860,"Each bar spans 0–100%. Counts give genes meeting both extension thresholds / genes in that discovery group.",6.8,color=MUTED)

def caption():
    line(20,872,575,872)
    text(20,885,"Figure 4. Cross-species assessment of glial RNA and chromatin-accessibility programs.",10,bold=True,family="Times New Roman")
    wrapped(20,900,"A–C. Five discovery studies and eight extension libraries. Outlines mark mutual best matches. One-sided Fisher tests use Benjamini–Hochberg adjustment across 22 comparisons. D–E. The 93 strict-core genes are drawn from 3,662 assessable genes. Heatmaps use within-species, gene-wise z scores.",553,8.1)
    wrapped(20,925,"F. Scores equal the target mean minus the mean of other classes, divided by the maximum class mean. RNA exceeds ATAC in 29 of 31 pairs, with KSR2 in human and cow as the exceptions. G. Both groups pass the discovery RNA screen. Only the first also passes the ATAC screen.",553,8.1)

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    SUPPORT.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(SUPPORT/"figure4E_row_order.tsv",sep="\t",index=False)
    cohort(); correlations(); replication(); line(20,400,575,400)
    funnel(); heatmaps(); line(20,606,575,606)
    scores(); line(20,751,575,751); screen_comparison(); caption()
    for ext in ["pdf","svg","png"]:
        fig.savefig(DEST/("scMORA_Figure4."+ext),dpi=300)
    plt.close(fig)

if __name__=="__main__":
    main()

