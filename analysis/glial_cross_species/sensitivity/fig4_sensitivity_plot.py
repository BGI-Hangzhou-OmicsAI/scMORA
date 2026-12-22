"""Render the historical brain plate and the discovery panels of Supplementary Figure S5."""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

RELEASE_ROOT=Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
O=Path(os.environ.get("SCMORA_GLIAL_SENSITIVITY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_sensitivity"))).resolve()
T=O
TYPES=['Astrocyte','Oligodendrocyte','OPC'];ABBR=['Ast','Oli','OPC'];COL=['#1261D8','#0B9D91','#9B56D4']
STUDIES=['GSE193688','GSE212630','GSE272082','GSE267831','GSE276656'];CODES=['H1','H2','H3','M1','M2']
INK='#192C43';MUTED='#53657A';LIGHT='#E4EAF0';HUMAN='#2262AF';MOUSE='#D17C24'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':7.5,'axes.labelsize':7,
 'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.edgecolor':'#9AABBA','axes.labelcolor':INK,'text.color':INK,
 'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','savefig.facecolor':'white'})
def read(n):return pd.read_csv(T/(n+'.tsv'),sep='\t')
def panel(fig,letter,title,x,y):
    fig.text(x,y,letter,weight='bold',fontsize=12,va='top')
    fig.text(x+.035,y-.001,title,weight='bold',fontsize=8.2,va='top')
def export(fig,stem):
    F=Path(os.environ.get("SCMORA_GLIAL_SENSITIVITY_OUTPUT", str(Path(__file__).resolve().parent / "fig4_assets" / "figures"))).resolve()
    F.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(F/(stem+'.'+ext),dpi=360)
    plt.close(fig)
def tidy(ax):ax.grid(axis='x',color=LIGHT,lw=.5,zorder=0);ax.set_axisbelow(True)

def main():
    summary_path = Path(os.environ.get("SCMORA_GLIAL_SENSITIVITY_SUMMARY", str(O / "fig4_sensitivity_summary.json"))).resolve()
    summary=json.loads(summary_path.read_text())
    cohort=read('A_cohort_summary');cors=read('B_all_pair_correlations_shared_genes');boots=read('C_cross_study_bootstrap')
    fig=plt.figure(figsize=(7.2,9.5))
    # A: exact units and provenance, without redundant decorative graphics.
    panel(fig,'A','Paired human–mouse glial analysis',.025,.982)
    xs=[.065,.125,.28,.50,.595]
    for x,text in zip(xs,['Study','GEO accession','Sampled region','Libraries','Glial cells']):fig.text(x,.947,text,fontsize=6.6,weight='bold')
    regions=['Midbrain','dlPFC','PFC','Substantia nigra','mPFC, WT GFP']
    for k,(_,r) in enumerate(cohort.iterrows()):
        yy=.924-k*.019
        fig.text(xs[0],yy,r.study_code,color=HUMAN if k<3 else MOUSE,weight='bold')
        fig.text(xs[1],yy,r.study_id,fontsize=6.5)
        fig.text(xs[2],yy,regions[k],fontsize=6.6)
        fig.text(xs[3]+.035,yy,str(r.complete_libraries),ha='center')
        fig.text(xs[4]+.04,yy,f'{r.glial_cells:,}',ha='center')
    fig.add_artist(Line2D([.065,.68],[.938,.938],transform=fig.transFigure,color=LIGHT,lw=.8))
    fig.text(.07,.826,'H = human; M = mouse  |  87,666 cells across 37 libraries and 5 studies',fontsize=6.6,weight='bold')
    fig.text(.835,.949,'42 selected libraries',ha='center',weight='bold',fontsize=6.8)
    fig.text(.835,.932,'↓',ha='center',fontsize=10,color=MUTED)
    fig.text(.835,.916,'37 with all 3 glial classes',ha='center',fontsize=6.2)
    fig.text(.835,.892,'15,718 shared orthologs',ha='center',weight='bold',fontsize=6.4)
    fig.text(.835,.875,'↓',ha='center',fontsize=10,color=MUTED)
    fig.text(.835,.859,'6,492 eligible in RNA + ATAC',ha='center',fontsize=6.2)
    # B: same eligible orthologs in both modalities.
    panel(fig,'B','Cross-species cell-type correspondence',.025,.798)
    for j,mod in enumerate(['rna','atac']):
        ax=fig.add_axes([.10+j*.205,.642,.16,.125])
        d=cors[cors.human_study.eq(STUDIES[0])&cors.mouse_study.eq(STUDIES[3])&cors.modality.eq(mod)]
        z=d.pivot(index='human_type',columns='mouse_type',values='spearman').reindex(index=TYPES,columns=TYPES).to_numpy()
        im=ax.imshow(z,cmap='RdBu_r',vmin=-.6,vmax=.6,aspect='equal')
        for a in range(3):
            for b in range(3):ax.text(b,a,f'{z[a,b]:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(z[a,b])>.4 else INK)
        ax.set_xticks(range(3),ABBR);ax.set_yticks(range(3),ABBR if j==0 else [])
        ax.set_title(mod.upper(),pad=4,fontweight='bold');ax.tick_params(length=0,pad=3)
        ax.set_xlabel('Mouse SN (M1)',fontsize=6.6,labelpad=3)
        if j==0:ax.set_ylabel('Human midbrain (H1)',fontsize=6.6)
    cb=fig.colorbar(im,cax=fig.add_axes([.12,.607,.30,.008]),orientation='horizontal',ticks=[-.6,0,.6])
    cb.set_label('Spearman ρ · 6,492 common genes',fontsize=6.5,labelpad=1);cb.ax.tick_params(labelsize=6,length=2,pad=1)
    # C: study pairs are categorical; dots and horizontal bootstrap intervals.
    panel(fig,'C','Consistency across study pairs',.525,.798)
    pairs=['H1 / M1','H2 / M1','H3 / M1','H1 / M2','H2 / M2','H3 / M2']
    for j,mod in enumerate(['rna','atac']):
        ax=fig.add_axes([.622+j*.182,.646,.155,.125])
        for ti,t in enumerate(TYPES):
            z=boots[boots.modality.eq(mod)&boots.cell_type.eq(t)].set_index('pair').loc[pairs]
            yy=np.arange(6)+(ti-1)*.21
            ax.hlines(yy,z.bootstrap_low,z.bootstrap_high,color=COL[ti],lw=.65)
            ax.scatter(z.spearman,yy,s=10,color=COL[ti],edgecolor='white',lw=.2,zorder=4)
        ax.set_ylim(5.6,-.6);ax.set_xlim(.08,.55);ax.set_xticks([.1,.3,.5]);tidy(ax)
        ax.set_yticks(range(6),pairs if j==0 else []);ax.tick_params(axis='y',length=0,pad=3)
        ax.set_title(mod.upper(),pad=4,fontweight='bold');ax.set_xlabel('Spearman ρ',labelpad=3,fontsize=6.5)
    fig.text(.605,.605,'36/36 matched classes rank first in both directions',fontsize=6.2)
    # D: selected programs displayed on a common scale, with full source values available.
    panel(fig,'D','Shared cell-type gene programs',.025,.566)
    fig.text(.07,.538,'951 RNA-stable genes → 268 supported by RNA + ATAC',fontsize=6.6)
    shared=read('D_shared_268_genes');h=read('D_program_heatmap_values')
    gene_order=[]
    for t in TYPES:gene_order.extend(shared[shared.preferred_type.eq(t)].sort_values(['min_atac_margin','human_symbol'],ascending=[False,True]).human_symbol)
    bounds=np.r_[0,np.cumsum([sum(shared.preferred_type.eq(t)) for t in TYPES])]
    for j,mod in enumerate(['rna','atac']):
        ax=fig.add_axes([.135+j*.185,.335,.165,.175])
        cols=pd.MultiIndex.from_product([CODES,TYPES],names=['study_code','cell_type'])
        mat=h[h.modality.eq(mod)].pivot(index='human_symbol',columns=['study_code','cell_type'],values='within_study_gene_z').reindex(index=gene_order,columns=cols)
        imd=ax.imshow(mat,cmap='RdBu_r',vmin=-1.5,vmax=1.5,aspect='auto',interpolation='nearest',rasterized=True)
        ax.set_xticks([1,4,7,10,13],CODES);ax.tick_params(length=0,pad=3);ax.set_yticks([])
        ax.set_title(mod.upper(),fontweight='bold',pad=4)
        for a in [2.5,5.5,8.5,11.5]:ax.axvline(a,color='white',lw=.6)
        for a in bounds[1:-1]:ax.axhline(a-.5,color='white',lw=.8)
        for k,t in enumerate(TYPES):
            if j==0:
                ax.text(-1.8,(bounds[k]+bounds[k+1]-1)/2,f'{ABBR[k]}\n{bounds[k+1]-bounds[k]}',ha='right',va='center',fontsize=7,color=COL[k],weight='bold')
                ax.add_patch(Rectangle((-1.1,bounds[k]-.5),.6,bounds[k+1]-bounds[k],color=COL[k],clip_on=False,lw=0))
    cb=fig.colorbar(imd,cax=fig.add_axes([.16,.304,.285,.007]),orientation='horizontal',ticks=[-1.5,0,1.5])
    cb.set_label('Within-study gene z score; columns: Ast / Oli / OPC',fontsize=6.2,labelpad=1);cb.ax.tick_params(labelsize=6,length=2,pad=1)
    # E: all GO terms significant in the joint programs (both occur in OPCs).
    panel(fig,'E','Functional context of the OPC program',.525,.566)
    go=read('E_GO_BP_all_tests')
    terms=['Chemical Synaptic Transmission (GO:0007268)','Modulation of Chemical Synaptic Transmission (GO:0050804)']
    titles=['Chemical synaptic transmission · GO:0007268','Modulation of synaptic transmission · GO:0050804']
    rows=[]
    for k,(term,title) in enumerate(zip(terms,titles)):
        y=.450-k*.100
        fig.text(.57,y+.065,title,fontsize=6.4,weight='bold')
        ax=fig.add_axes([.68,y,.285,.050])
        z=go[go.cell_type.eq('OPC')&go.term.eq(term)].set_index('program').loc[['RNA','RNA + ATAC']]
        for j,(level,r) in enumerate(z.iterrows()):
            ax.barh(1-j,r.fold_enrichment,height=.44,color='#BBC9DB' if j==0 else COL[2],zorder=2)
            ax.text(7.1,1-j,f'{int(r.overlap)}/{int(r.program_size)}; q={r.q_value:.2g}',va='center',fontsize=5.9)
            rows.append(r.to_dict()|dict(program=level,term=term))
        ax.axvline(1,color=MUTED,ls=':',lw=.6);ax.set_xlim(0,11);ax.set_ylim(-.5,1.5)
        ax.set_yticks([1,0],['RNA','RNA + ATAC']);ax.tick_params(axis='y',length=0,pad=4)
        ax.set_xticks([0,2,4,6])
        if k==1:ax.set_xlabel('Fold enrichment',fontsize=6.2,labelpad=1)
        ax.spines['left'].set_visible(False)
    pd.DataFrame(rows).to_csv(T/'E_main_panel_source.tsv',sep='\t',index=False)
    fig.text(.57,.300,'Background: 6,492 genes; BH across 10,638 tests',fontsize=6.1,color=MUTED)
    # F: single-library points, means and library-bootstrap intervals.
    panel(fig,'F','GABBR1: shared RNA preference with differing ATAC preference',.025,.263)
    fig.text(.07,.239,'Relative preferences among the three glial classes',fontsize=6.5,color=MUTED)
    contrasts=read('F_candidate_library_contrasts');sums=read('F_candidate_contrast_summaries');rng=np.random.default_rng(19)
    for j,(col,title,ylab) in enumerate([
        ('rna_astro_minus_oligo_opc','RNA expression','Ast − mean(Oli, OPC)'),
        ('atac_opc_minus_oligo','ATAC promoter-overlap signal','OPC − Oli')]):
        ax=fig.add_axes([.115+j*.47,.075,.36,.136])
        for k,s in enumerate(STUDIES):
            vals=contrasts[contrasts.human_symbol.eq('GABBR1')&contrasts.study_id.eq(s)][col].to_numpy()
            co=HUMAN if k<3 else MOUSE
            ax.scatter(k+rng.uniform(-.17,.17,len(vals)),vals,s=13,facecolors=co,edgecolors='white',linewidths=.25,alpha=.65,zorder=3)
            r=sums[sums.human_symbol.eq('GABBR1')&sums.study_id.eq(s)&sums.contrast.eq(col)].iloc[0]
            ax.vlines(k,r.bootstrap_low,r.bootstrap_high,color=INK,lw=1,zorder=5);ax.scatter(k,r['mean'],s=22,marker='D',color=INK,zorder=6,edgecolor='white',lw=.4)
        ax.axhline(0,color=MUTED,lw=.7,ls='--');ax.axvline(2.5,color=LIGHT,lw=.8)
        ax.set_xticks(range(5),[f'{c}\nn={n}' for c,n in zip(CODES,[17,7,3,8,2])]);ax.set_xlim(-.55,4.55)
        ax.set_title(title,fontweight='bold',fontsize=7.2,pad=5);ax.set_ylabel(ylab+'\n(log-normalized mean difference)',fontsize=6.5)
        ax.tick_params(axis='x',length=0,pad=4);ax.grid(axis='y',color=LIGHT,lw=.5);ax.set_axisbelow(True)
    fig.text(.07,.035,'F: dots, libraries; diamonds, study means; bars, 95% library-bootstrap intervals.',fontsize=6.2)
    fig.text(.07,.018,'Ast, astrocyte; Oli, oligodendrocyte; OPC, oligodendrocyte precursor cell.',fontsize=6.2)
    handles=[Line2D([0],[0],marker='o',lw=0,color=c,label=t,markersize=3.5) for c,t in zip(COL,TYPES)]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.76,.583),ncol=3,frameon=False,fontsize=6.1,handletextpad=.3,columnspacing=.9)
    export(fig,'Figure_3_brain_glial_programs')

def supplement(fig,cors):
    panel(fig,'A','Sensitivity to annotation-marker exclusion',.025,.98)
    ax=fig.add_axes([.10,.605,.34,.30])
    z=cors[cors.human_type.eq(cors.mouse_type)]
    for j,t in enumerate(TYPES):
        zz=z[z.human_type.eq(t)];ax.scatter(zz.spearman,zz.spearman_excluding_markers,s=20,color=COL[j],label=t,alpha=.8)
    ax.plot([.17,.52],[.17,.52],color=MUTED,ls='--',lw=.7);ax.set_xlim(.17,.52);ax.set_ylim(.17,.52)
    ax.set_xlabel('All 6,492 eligible genes');ax.set_ylabel('After excluding 24 panel / annotation genes')
    ax.legend(frameon=False,fontsize=6,loc='upper left')
    ax.set_title('All six human–mouse study pairs; both modalities',fontsize=6.5)
    panel(fig,'B','Sensitivity to source age strata',.525,.98)
    age=read('S_age_stratum_shared_genes');ax=fig.add_axes([.625,.605,.34,.30])
    pairs=[('younger','younger'),('younger','older'),('older','younger'),('older','older')]
    for mod,marker,off in [('rna','o',-.12),('atac','s',.12)]:
        for j,t in enumerate(TYPES):
            zz=age[age.modality.eq(mod)&age.cell_type.eq(t)].set_index(['human_stratum','mouse_stratum']).loc[pairs]
            ax.scatter(np.arange(4)+off+(j-1)*.035,zz.spearman,s=18,color=COL[j],marker=marker)
    ax.set_xticks(range(4),['Y / Y','Y / O','O / Y','O / O']);ax.set_xlabel('Human / mouse source-age groups');ax.set_ylabel('Matched-class Spearman ρ')
    ax.set_ylim(.15,.55);ax.grid(axis='y',color=LIGHT,lw=.5)
    ax.legend(handles=[Line2D([0],[0],marker=x,lw=0,color=MUTED,label=l,markersize=4) for x,l in [('o','RNA'),('s','ATAC')]],frameon=False,fontsize=6,loc='lower right')
    fig.text(.57,.49,'Y: human <40 years; mouse ≤6 months.\nO: remaining older samples; strata do not equate lifespans.',fontsize=6.4)
    panel(fig,'C','ATAC preference stability across TSS windows',.025,.44)
    genes=['CPE','GABBR1','RNF180','TRMT13']
    st=read('S_candidate_library_consistency');z=st.groupby(['human_symbol','study_id']).bootstrap_preference_fraction.min().unstack().reindex(index=genes,columns=STUDIES)
    ax=fig.add_axes([.101,.12,.60,.26]);im=ax.imshow(z,cmap='Blues',vmin=.5,vmax=1,aspect='auto')
    ax.set_xticks(range(5),['H midbrain','H dlPFC','H PFC','M SN','M mPFC']);ax.set_yticks(range(4),genes);ax.tick_params(length=0)
    for a in range(4):
        for b in range(5):ax.text(b,a,f'{z.iloc[a,b]:.3f}',ha='center',va='center',fontsize=6.6,color='white' if z.iloc[a,b]>.85 else INK)
    cb=fig.colorbar(im,cax=fig.add_axes([.75,.28,.19,.016]),orientation='horizontal',ticks=[.5,.75,1]);cb.ax.tick_params(labelsize=6,pad=2)
    cb.set_label('Minimum fraction over\nfour TSS definitions',fontsize=6.5,labelpad=2)
    fig.text(.07,.012,'Each candidate retains its study-level preference across four TSS windows and both core age strata.\nBootstrap stability uses 1,000 resamples per study and window.',fontsize=6.4)

if __name__=='__main__':
    main()
