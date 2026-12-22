"""Figure 2D–E. Compute author agreement and retained-cell coverage from the release tables."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, TEAL, BLUE, GRAY, BAND = "#162F3C", "#087F80", "#34649D", "#73858D", "#F1F6F7"
MUTED, MID, PALE = "#46606A", "#98B2C9", "#D8E2E6"
STUDIES = {
    "GSE268807": "Human cerebral cortex",
    "GSE270788": "Human heart",
    "GSE319044": "Human lung and spleen",
    "GSE317321": "Human cord blood",
    "GSE268494": "Mouse kidney",
    "GSE290616": "Human colorectal T cells",
    "GSE287551": "Mouse sensory ganglion",
}
SMALL = {"Hematopoietic progenitor cell": "Blood progenitor", "Natural killer cell": "NK",
         "B cell": "B cell", "T cell": "T cell"}


def short(name):
    return SMALL.get(name, name.removesuffix(" cell"))


def source(root):
    tables = Path(root) / "tables/author_validation"
    confusion = pd.read_csv(tables / "author_validation_confusion.tsv", sep="\t")
    metrics = pd.read_csv(tables / "author_validation_metrics.tsv", sep="\t")
    panel = confusion.query("scope=='panel'").pivot(index="author_major", columns="scmora_major",
                                                    values="cells").fillna(0)
    labels = list(panel.index)
    extras = sorted(set(panel.columns)-set(labels)-{"Unresolved"})
    panel = panel.reindex(columns=labels + extras + ["Unresolved"])
    assert panel.shape == (11,14)
    assert panel.values.sum() == 289349 and panel.values.trace() == 271276
    study = metrics.query("scope=='study'").set_index("group").loc[list(STUDIES)]
    assert study.libraries.sum() == 74 and study.scored_libraries.sum() == 70
    assert study.scored_cells.sum() == panel.values.sum()
    assert study.correct_cells.sum() == panel.values.trace()
    assert (study.scored_cells + study.matched_unmappable + study.retained_without_author_row
            == study.retained_cells).all()
    sub = confusion.query("scope=='study'")
    pool = sub.groupby(["author_major", "scmora_major"]).cells.sum().unstack(fill_value=0)
    np.testing.assert_array_equal(pool[panel.columns], panel)
    for gse, m in study.iterrows():
        arr = sub.loc[sub.group==gse].pivot(index="author_major", columns="scmora_major",
                                            values="cells").fillna(0)
        diag = np.diag(arr.reindex(columns=arr.index, fill_value=0))
        totals = arr.sum(axis=1) + arr.sum().reindex(arr.index,fill_value=0)
        assert len(diag)==m.author_classes and diag.sum()==m.correct_cells
        np.testing.assert_allclose([diag.sum()/arr.values.sum(), (2*diag/totals).mean()],
                                   [m.accuracy,m.macro_f1], atol=1e-10)
    return panel, study


def draw(fig, root):
    panel, study = source(root)
    face="DejaVu Sans"
    def label(x,y,s,sz=7,weight="normal",align="left",color=INK,**kw):
        return fig.text(x,y,s,fontsize=sz,fontfamily=face,ha=align,va="center",
                        color=color,weight=weight,**kw)
    def mark(x,y,m,fc,ec,w=4.3):
        fig.add_artist(Line2D([x],[y],transform=fig.transFigure,marker=m,mec=ec,
                              mfc=fc,mew=.95,ms=w,ls="none"))
    def rect(x,y,w,h,color,z=0):
        fig.add_artist(Rectangle((x,y),w,h,facecolor=color,edgecolor="none",
                                 transform=fig.transFigure,zorder=z))
    for x,letter in [(.037,"D"),(.536,"E")]:
        fig.text(x,.322,letter,fontsize=13,fontweight="bold",fontfamily=face,
                 va="top",ha="left",color=INK)
    y0,y1=.100,.287
    # Author confusion matrix, columns aligned with author classes before extra predictions.
    x0,x1=.195,.509
    label(.037,.297,"Author class",7.25,"bold")
    label(.185,.297,"n",7.25,"bold","right")
    label((x0+x1)/2,.297,"scMORA class (% of row)",7.25,"bold","center")
    ax = fig.add_axes([x0,y0,x1-x0,y1-y0])
    vals = 100*panel.div(panel.sum(axis=1),axis=0).values
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "author_agreement",[(0.,"#F3F7F7"),(.20,"#B9DADC"),(.55,"#4C9FA0"),
                            (.8,"#087F80"),(1.,"#07535B")])
    ax.imshow(vals, aspect="auto", vmin=0,vmax=100, cmap=cmap, interpolation="nearest")
    for sp in ax.spines.values():
        sp.set(visible=True,linewidth=.5,color="#91A3AA")
    ax.set_xticks([]); ax.set_yticks([])
    for j,n in enumerate(panel.index):
        y=y1-(j+.5)*(y1-y0)/len(panel)
        label(.037,y,short(n),6.85)
        label(.185,y,f"{panel.iloc[j].sum():,.0f}",6.75,align="right",color=MUTED)
        for i,val in enumerate(vals[j]):
            if val>=1 or j==i:
                ax.text(i,j,f"{val:.0f}",color="white" if val>=65 else INK,
                        fontsize=7.1,fontfamily=face,fontweight="bold" if j==i else "normal",
                        ha="center",va="center")
    for i,n in enumerate(panel.columns):
        ax.text(i,10.80,short(n),ha="right",va="center",rotation=55,rotation_mode="anchor",
                fontsize=6.9,fontfamily=face,color=INK,clip_on=False)
    cbar=fig.add_axes([.038,.065,.103,.008])
    cbar.imshow(np.arange(101)[None,:],aspect="auto",cmap=cmap,vmin=0,vmax=100)
    cbar.set_axis_off()
    for v in [0,50,100]:
        label(.038+v*.00103,.057,str(v),6.6,align="center",color=MUTED)
    label(.038,.042,"Row %",6.9,color=MUTED)

    # Use a single row geometry across study names, scores and coverage.
    h=(y1-y0)/len(STUDIES)
    xa,xb,xc,xd=.712,.835,.867,.970
    label(.541,.297,"Study",7.25,"bold")
    label((xa+xb)/2,.297,"Score (%)",7.25,"bold","center")
    label((xc+xd)/2,.297,"Coverage (%)",7.25,"bold","center")
    sy=lambda i:y1-h*(i+.5)
    for i,(gse,s) in enumerate(study.iterrows()):
        if i%2==0:
            rect(.536,sy(i)-h/2,.439,h,BAND,z=-1)
        label(.541,sy(i)+.0056,STUDIES[gse]+("*" if s.author_classes==1 else ""),7.05)
        label(.541,sy(i)-.0054,f"{gse}  (n={s.scored_cells:,})",6.65,color=MUTED)
    left=fig.add_axes([xa,y0,xb-xa,y1-y0],facecolor="none")
    right=fig.add_axes([xc,y0,xd-xc,y1-y0],facecolor="none")
    for ax,lo,ticks in [(left,50,[50,75,100]),(right,0,[0,50,100])]:
        ax.set(xlim=(lo,100),ylim=(6.5,-.5))
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(axis="x",labelsize=6.8,pad=2.5,color=GRAY,labelcolor=INK,length=2,
                       width=.5,top=False,bottom=True,labeltop=False,labelbottom=True)
        for lab in ax.get_xticklabels(): lab.set_fontfamily(face)
        for side,sp in ax.spines.items():
            sp.set(visible=side=="bottom",linewidth=.5,color=GRAY)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#CBD8DD",lw=.45)
    for i,(_,s) in enumerate(study.iterrows()):
        a,b=s.accuracy*100,s.macro_f1*100
        off=.143 if abs(a-b)<4.5 else 0
        left.plot([a,b],[i-off,i+off],color="#96ADB7",lw=1.1,clip_on=False)
        left.plot(a,i-off,marker="o",ls="none",ms=4.5,mfc=TEAL,mec=TEAL,mew=.5,clip_on=False)
        left.plot(b,i+off,marker="D",ls="none",ms=4,mfc="white",mec=BLUE,mew=1,clip_on=False)
        x=0
        for field,c in [("scored_cells",TEAL),("matched_unmappable",MID),("retained_without_author_row",PALE)]:
            w=100*s[field]/s.retained_cells
            right.barh(i,w,.48,left=x,color=c,lw=0)
            if not x:
                right.text(w/2,i,f"{w:.0f}",ha="center",va="center",fontfamily=face,fontsize=6.85,
                           color="white",weight="bold")
            x+=w
    mark(.548,.066,"o",TEAL,TEAL,4.2)
    label(.56,.066,"Accuracy",7)
    mark(.659,.066,"D","white",BLUE,3.95)
    label(.671,.066,"Macro-F1",7)
    for x,c,s in [(.543,TEAL,"Scored"),(.646,MID,"Unmappable label"),(.818,PALE,"No author match")]:
        rect(x,.046,.013,.008,c,z=2)
        label(x+.019,.05,s,6.95)
    label(.542,.031,"* Only one author class among scored cells.",6.95,color=MUTED)


if __name__=="__main__":
    import matplotlib.transforms as mt
    fig=plt.figure(figsize=(210/25.4,297/25.4))
    draw(fig,Path(__file__).resolve().parent / "fig2_assets")
    w,h=fig.get_size_inches()
    fig.savefig(Path(__file__).with_name("de_preview.png"),dpi=190,
                bbox_inches=mt.Bbox.from_bounds(0,0,w,.34*h))
