import os
"""Recreate the single-page Figure 2 using the published per-library summaries."""
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from ab import draw as top
from de import draw as bottom
ROOT=Path(os.environ.get('SCMORA_FIGURE2_ROOT', str(Path(__file__).resolve().parent / 'fig2_assets'))).resolve()
INK='#162F3C';GRAY='#73858D';HOLE='#899BA4';TEAL='#087F80';BLUE='#34649D'
def markers(fig):
    df=pd.read_csv(ROOT/'tables/Table_S_marker_paired_effects.tsv',sep='\t')
    df=df[(df.stratum=='All')&(df.comparator=='mean')]
    genes=df.gene.unique()
    data=df.set_index(['gene','scope','modality'],verify_integrity=True)
    assert len(genes)==16 and len(data)==64
    def txt(x,y,s,sz=7.3,c=INK,weight='normal',ha='left'):
        fig.text(x,y,str(s),va='center',ha=ha,fontsize=sz,color=c,weight=weight)
    def line(x1,y1,x2,y2,c,w=.55,z=1):
        fig.add_artist(Line2D([x1,x2],[y1,y2],transform=fig.transFigure,lw=w,color=c,zorder=z,solid_capstyle='butt'))
    def dot(x,y,c,fill=True):
        fig.add_artist(Line2D([x],[y],transform=fig.transFigure,marker='o',markersize=3.8,markeredgecolor=c,
                             markerfacecolor=c if fill else 'white',markeredgewidth=.85,lw=0,zorder=5))
    fig.text(.037,.681,'C',fontsize=13,weight='bold',color=INK,va='top')
    y=.670
    txt(.087,y,'Target class − mean of other classes',8.6,INK,'bold')
    dot(.431,y,HOLE,False);txt(.444,y,'All eligible libraries')
    dot(.586,y,INK);txt(.599,y,'Overlap excluded')
    line(.762,y,.796,y,INK,1.2);dot(.779,y,INK);txt(.808,y,'Median and IQR')
    y0=.625;step=.01685;top_y=y0+step/2;end=top_y-step*16
    for j in range(8):
        y=top_y-(j+1)*2*step
        if not j%2:
            fig.add_artist(Rectangle((.037,y),.938,2*step,transform=fig.transFigure,color='#F1F6F7',lw=0,zorder=0))
        gene=genes[2*j]
        name=data.loc[(gene,'all','rna'),'target']
        assert name==data.loc[(genes[2*j+1],'all','rna'),'target']
        txt(.041,y+step,name.replace(' cell','') if name not in ('B cell','T cell') else name,7.3,INK,'bold')
    for x,label in [(.041,'Class'),(.162,'Marker')]:txt(x,.645,label,7.45,INK,'bold')
    for i,g in enumerate(genes):txt(.162,y0-i*step,g,7.45)
    line(.037,top_y,.975,top_y,'#99AEB5')
    line(.037,end,.975,end,'#99AEB5')
    for mode,title,c,lo,hi,left,right,tx,ticks in [
        ('rna','RNA',BLUE,-.1,2.8,.256,.464,.540,[0,1,2]),
        ('atac','Promoter ATAC',TEAL,-.025,.60,.561,.766,.839,[0,.2,.4,.6])]:
        def x(v):return left+(v-lo)/(hi-lo)*(right-left)
        txt((left+right)/2,.645,title,8,c,'bold','center')
        txt(tx,.645,'Positive / n',6.9,INK,'bold','right')
        for t in ticks:
            line(x(t),end,x(t),top_y,'#9EAFB5' if t==0 else '#D9E4E7',.72 if t==0 else .44)
            txt(x(t),end-.010,f'{t:g}',7,INK,ha='center')
        for i,g in enumerate(genes):
            y=y0-i*step
            allrow=data.loc[(g,'all',mode)]
            exrow=data.loc[(g,'excluded_overlap',mode)]
            for r,dy,color,solid in [(allrow,.0036,HOLE,False),(exrow,-.0036,c,True)]:
                if r.libraries:
                    assert lo<=r.q25<=r['median']<=r.q75<=hi and r['median']>0
                    line(x(r.q25),y+dy,x(r.q75),y+dy,color,1.05 if solid else .8,3)
                    dot(x(r['median']),y+dy,color,solid)
            def show(r):return f'{r.positive_libraries}/{r.libraries}' if r.libraries else '—'
            txt(tx,y,show(exrow),7.3,c,'bold','right')
            if mode=='rna':
                txt(.968,y,f'{allrow.studies}   /   {exrow.studies if exrow.studies else "—"}',7.25,INK,ha='right')
    txt(.970,.645,'GSE (all / excl.)',7.0,INK,'bold','right')
    txt(.037,.340,'Positive / n refers to overlap-excluded libraries. A dash indicates no eligible target after exclusion.',7.1,INK)
def main():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'text.color':INK,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
    fig=plt.figure(figsize=(210/25.4,297/25.4))
    top(fig,ROOT);markers(fig);bottom(fig,ROOT)
    out=ROOT/'figures'
    for suffix in ['png','pdf','svg']:
        fig.savefig(out/('scMORA_Figure2.'+suffix),dpi=320,facecolor='white')
    plt.close(fig)
    export_dir = os.environ.get('SCMORA_FIGURE_OUTPUT_DIR')
    if export_dir:
        Path(export_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy2(out/'scMORA_Figure2.pdf', Path(export_dir)/'scMORA_Figure2.pdf')
if __name__=='__main__':main()
