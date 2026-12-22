"""Six-panel manuscript figure from measured multispecies extension data."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

RELEASE_ROOT=Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
O=Path(os.environ.get("SCMORA_GLIAL_ANALYSIS_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_extension"))).resolve()
T=O
P=Path(os.environ.get("SCMORA_GLIAL_DISCOVERY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_discovery"))).resolve()
TYPES=['Astrocyte','Oligodendrocyte','OPC'];ABBR=['Ast','Oli','OPC'];COL=['#1261D8','#0B9D91','#9B56D4'];INK='#192C43';GRAY='#66788B';LIGHT='#E4EAF0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':7.5,'axes.labelsize':6.5,'xtick.labelsize':6,'ytick.labelsize':6.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.5,'axes.edgecolor':'#9AABBA','text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
def read(n):return pd.read_csv(T/(n+'.tsv'),sep='\t')
def panel(fig,l,title,x,y):fig.text(x,y,l,weight='bold',fontsize=12,va='top');fig.text(x+.035,y-.001,title,weight='bold',fontsize=8,va='top')
def export(fig,name):
    F=Path(os.environ.get("SCMORA_GLIAL_FIGURE_OUTPUT", str(Path(__file__).resolve().parent / "fig4_assets" / "figures"))).resolve()
    F.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(F/(name+'.'+ext),dpi=360)
    plt.close(fig)
def ordered_libraries():
    co=read('cohort');order=[];labels=[]
    for sp,lab in [('Rattus_norvegicus','Rat'),('Felis_catus','Cat'),('Bos_taurus','Cow'),('Macaca_mulatta','Macaque')]:
        z=co[co.species.eq(sp)].sort_values('analysis_id')
        for j,(_,r) in enumerate(z.iterrows()):
            order.append(r.dataset_id);labels.append(('Mac PCD87' if 'pcd87_' in r.analysis_id else 'Mac PCD155') if lab=='Macaque' else (lab if len(z)==1 else f'{lab} {j+1}'))
    return order,labels

def main():
    order,labels=ordered_libraries()
    fig=plt.figure(figsize=(7.2,9.3));panel(fig,'A','Fixed-program evaluation across six species',.025,.985)
    xx=np.linspace(.22,.91,6);spnames=['Human','Mouse','Rat','Cat','Cow','Macaque']
    fig.text(.285,.95,'Discovery: 5 studies',ha='center',fontsize=7,weight='bold',color='#2262AF')
    fig.text(.70,.95,'Additional-species evaluation: 2 studies',ha='center',fontsize=7,weight='bold',color='#8B591E')
    for x,s,n,c in zip(xx,spnames,[27,10,2,3,1,2],[52314,35352,3124,6729,3949,1450]):
        fig.text(x,.923,s,ha='center',weight='bold');fig.text(x,.901,str(n),ha='center');fig.text(x,.879,f'{c:,}',ha='center')
    fig.text(.065,.901,'Libraries',fontsize=6.8);fig.text(.065,.879,'Glial cells',fontsize=6.8)
    fig.add_artist(Line2D([.065,.97],[.915,.915],transform=fig.transFigure,color=LIGHT,lw=.8))
    fig.text(.065,.852,'45 libraries · 102,918 analyzed glial cells  |  Macaque: fetal Ast / OPC; other species: Ast / Oli / OPC',fontsize=6.3)
    # B: each additional library evaluated against the fixed study-balanced reference.
    panel(fig,'B','Correspondence to the human–mouse reference',.025,.825)
    corr=read('program_correlations')
    for j,mod in enumerate(['rna','atac']):
        ax=fig.add_axes([.14+j*.195,.633,.16,.155])
        for k,did in enumerate(order):
            z=corr[corr.dataset_id.eq(did)&corr.modality.eq(mod)&corr.same_class]
            if len(z)==2:
                ax.scatter(z.spearman.iloc[0],k,s=22,marker='D',color=INK,zorder=4)
            else:
                for ti,t in enumerate(TYPES):ax.scatter(z.loc[z.reference_type.eq(t),'spearman'],k+(ti-1)*.2,s=15,color=COL[ti],edgecolor='white',lw=.3,zorder=4)
        ax.set_yticks(range(8),labels if j==0 else []);ax.set_ylim(7.6,-.6);ax.set_xlim(.20,.70);ax.set_xticks([.2,.45,.7]);ax.grid(axis='x',color=LIGHT,lw=.5)
        ax.tick_params(axis='y',length=0);ax.set_title(mod.upper(),weight='bold',pad=4);ax.set_xlabel('Spearman ρ',labelpad=2)
    handles=[Line2D([0],[0],marker='o',lw=0,color=c,label=t,markersize=3) for c,t in zip(COL,ABBR)]
    handles.append(Line2D([0],[0],marker='D',lw=0,color=INK,label='Mac Ast−OPC',markersize=3))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.28,.586),ncol=4,frameon=False,fontsize=6,handletextpad=.3,columnspacing=.8)
    # C: every program/library comparison, with actual numerators and denominators.
    panel(fig,'C','Replication of the fixed gene programs',.53,.825)
    tr=read('fixed_program_transfer');z=tr.pivot(index='dataset_id',columns='cell_type',values='joint_fraction').reindex(index=order,columns=TYPES)
    cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#EDF0F4');ax=fig.add_axes([.675,.633,.285,.155]);im=ax.imshow(z,cmap=cmap,vmin=.5,vmax=1,aspect='auto')
    for i,did in enumerate(order):
        for j,t in enumerate(TYPES):
            q=tr[tr.dataset_id.eq(did)&tr.cell_type.eq(t)]
            if q.empty:txt='—';c=GRAY
            else:r=q.iloc[0];txt=f'{r.joint_matches}/{r.assessable_program}';c='white' if r.joint_fraction>.83 else INK
            ax.text(j,i,txt,ha='center',va='center',fontsize=6.5,color=c)
    ax.set_xticks(range(3),ABBR);ax.set_yticks(range(8),labels);ax.tick_params(length=0);ax.set_xticks(np.arange(2)+.5,minor=True);ax.set_yticks(np.arange(7)+.5,minor=True);ax.grid(which='minor',color='white',lw=.7);ax.tick_params(which='minor',length=0)
    cb=fig.colorbar(im,cax=fig.add_axes([.69,.606,.25,.007]),orientation='horizontal',ticks=[.5,.75,1]);cb.ax.set_xticklabels(['50%','75%','100%']);cb.ax.tick_params(labelsize=6,pad=1,length=2)
    fig.text(.60,.578,'Joint RNA + ATAC preference; all 22 tests q < 0.05',fontsize=6.2)
    # D: distinguish unavailable genes from evaluated genes that do not retain direction.
    panel(fig,'D','Shared programs across five mammals',.025,.55)
    ax=fig.add_axes([.235,.36,.24,.147]);yy=np.arange(4);counts=[268,166,116,93]
    ax.barh(yy,counts,color=['#BDCADB','#8DA8CB','#558CC5','#1261D8'],height=.55)
    ax.set_yticks(yy,['Human–mouse\nreference genes','Assessable in\nrat, cat and cow','Same preference\nin both modalities','Also retain original\npreference margins']);ax.invert_yaxis();ax.set_xlim(0,310);ax.set_xticks([0,100,200,300]);ax.set_xlabel('Genes',labelpad=2);ax.tick_params(axis='y',length=0,pad=5);ax.spines['left'].set_visible(False)
    for y,n in zip(yy,counts):ax.text(n+5,y,str(n),va='center',weight='bold',fontsize=7)
    fig.text(.065,.295,'Common assessable background: 3,662 genes.\nOriginal margins: RNA ≥0.15; ATAC ≥0.10.',fontsize=6.3,color=GRAY)
    # E: all 93 stringent genes, including the actual three prespecified examples.
    panel(fig,'E','93 genes retain stringent preference',.53,.55)
    five=read('five_species_fixed_program_genes');five=five[five.strict_same_preference_all_five_species];heat=read('five_species_93_gene_heatmap')
    genes=[]
    for t in TYPES:genes.extend(sorted(five.loc[five.expected_type.eq(t),'human_symbol']))
    bounds=np.r_[0,np.cumsum([sum(five.expected_type.eq(t)) for t in TYPES])]
    species=['Homo_sapiens','Mus_musculus','Rattus_norvegicus','Felis_catus','Bos_taurus'];cols=pd.MultiIndex.from_product([species,TYPES],names=['species','cell_type'])
    for j,mod in enumerate(['rna','atac']):
        ax=fig.add_axes([.625+j*.18,.335,.16,.17]);z=heat[heat.modality.eq(mod)].pivot(index='human_symbol',columns=['species','cell_type'],values='z').reindex(index=genes,columns=cols)
        im2=ax.imshow(z,cmap='RdBu_r',vmin=-1.5,vmax=1.5,aspect='auto',interpolation='nearest',rasterized=True)
        ax.set_title(mod.upper(),fontweight='bold',pad=4);ax.set_xticks([1,4,7,10,13],['H','M','R','C','B']);ax.set_yticks([]);ax.tick_params(length=0)
        for k in [2.5,5.5,8.5,11.5]:ax.axvline(k,color='white',lw=.5)
        for k in bounds[1:-1]:ax.axhline(k-.5,color='white',lw=.7)
        if j==0:
            for k,t in enumerate(TYPES):
                ax.text(-2,(bounds[k]+bounds[k+1]-1)/2,f'{ABBR[k]}\n{bounds[k+1]-bounds[k]}',ha='right',va='center',color=COL[k],weight='bold',fontsize=6.7)
                ax.add_patch(Rectangle((-1.1,bounds[k]-.5),.6,bounds[k+1]-bounds[k],color=COL[k],clip_on=False,lw=0))
    cb=fig.colorbar(im2,cax=fig.add_axes([.65,.302,.28,.007]),orientation='horizontal',ticks=[-1.5,0,1.5]);cb.ax.tick_params(labelsize=6,pad=1,length=2);cb.set_label('Within-species gene z score',fontsize=6.1,labelpad=1)
    # F: repeat the pre-existing named examples, rather than selecting only new successes.
    panel(fig,'F','Established examples retain their cell-type preferences',.025,.252)
    ex=read('conserved_example_preference_scores');gg=['SLC4A4','PLP1','PDGFRA'];cc=species+['Macaque_pcd87','Macaque_pcd155']
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#EDF0F4')
    for j,mod in enumerate(['rna','atac']):
        ax=fig.add_axes([.17+j*.455,.105,.325,.105]);z=ex[ex.modality.eq(mod)].pivot(index='human_symbol',columns='cohort',values='preference_score').reindex(index=gg,columns=cc)
        im3=ax.imshow(z,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
        for a in range(3):
            for b in range(7):
                v=z.iloc[a,b];ax.text(b,a,'—' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=6.1,color='white' if pd.notna(v) and abs(v)>.6 else INK)
        ax.set_title(mod.upper(),weight='bold',pad=4);ax.set_yticks(range(3),['SLC4A4 · Ast','PLP1 · Oli','PDGFRA · OPC'] if j==0 else [])
        ax.set_xticks(range(7),['Human','Mouse','Rat','Cat','Cow','Mac PCD87','Mac PCD155'],rotation=35,ha='right');ax.tick_params(length=0)
    cb=fig.colorbar(im3,cax=fig.add_axes([.39,.032,.30,.007]),orientation='horizontal',ticks=[-1,0,1]);cb.ax.tick_params(labelsize=6,length=2,pad=1);cb.set_label('Target-versus-other preference score',fontsize=6,labelpad=1)
    fig.text(.065,.047,'Gray: target class unavailable. Macaque comparisons use Ast versus OPC.',fontsize=6.1,color=GRAY)
    export(fig,'Figure_3_v2_multispecies')

def supplement(fig,order,labels):
    old=pd.read_csv(P/'tables/gene_preference_all_studies.tsv',sep='\t').set_index('human_symbol');new=read('candidate_preference_summary')
    studies=['GSE193688','GSE212630','GSE272082','GSE267831','GSE276656'];genes=['CPE','GABBR1','RNF180','TRMT13']
    labels=['H midbrain','H dlPFC','H PFC','M SN','M mPFC']+labels
    labels=[label.replace(' ','\n',1) for label in labels]
    cmap=ListedColormap(COL+['#E6EBF0']);norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
    for j,mod in enumerate(['rna','atac']):
        panel(fig,'DE'[j],mod.upper()+' preferences of the four original candidates',.025,.97-j*.43)
        arr=[]
        for g in genes:
            row=[TYPES.index(old.loc[g,s+'_'+mod+'_preferred_type']) for s in studies]
            for did in order:
                z=new[(new.dataset_id==did)&(new.human_symbol==g)];v=z.iloc[0][mod+'_preferred_type'] if len(z) else 'not_mapped';row.append(TYPES.index(v) if v in TYPES else 3)
            arr.append(row)
        a=np.array(arr);ax=fig.add_axes([.101,.64-j*.43,.854,.255]);ax.imshow(a,cmap=cmap,norm=norm,aspect='auto')
        for x in range(len(labels)):
            for y in range(4):ax.text(x,y,'—' if a[y,x]==3 else ABBR[a[y,x]],ha='center',va='center',color=GRAY if a[y,x]==3 else 'white',fontsize=6.5)
        ax.set_yticks(range(4),genes);ax.set_xticks(range(len(labels)),labels,fontsize=7);ax.tick_params(length=0)
        ax.set_xticks(np.arange(len(labels)-1)+.5,minor=True);ax.set_yticks(np.arange(3)+.5,minor=True);ax.grid(which='minor',color='white',lw=.7);ax.tick_params(which='minor',length=0);ax.axvline(4.5,color=INK,lw=1)
    fig.text(.07,.055,'Left: discovery-study means. Right: additional-species libraries. Macaque uses Ast / OPC only.\nGray: not represented by the unique orthology / RNA-axis mapping; no zero signal is imputed.',fontsize=6.5)
if __name__=='__main__':main()
