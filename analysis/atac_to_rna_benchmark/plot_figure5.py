"""Three-panel resource-use figure: data package, one workflow, actual output."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Patch
from matplotlib.colors import ListedColormap

BLUE='#2166AC';TEAL='#36A89D';ORANGE='#D28B3F';INK='#203449';GRAY='#65798D'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':12,'axes.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})


def card(ax,y,h,head,body,color):
    ax.add_patch(FancyBboxPatch((.03,y),.94,h,boxstyle='round,pad=0.012',facecolor='#F5F8FB',edgecolor='#C9D8E5',lw=1,transform=ax.transAxes))
    ax.plot([.047,.047],[y+.025,y+h-.025],color=color,lw=3,transform=ax.transAxes)
    ax.text(.09,y+h-.032,head,weight='bold',color=color,fontsize=11,va='top',transform=ax.transAxes)
    ax.text(.09,y+.035,body,color=INK,fontsize=9,va='bottom',linespacing=1.25,transform=ax.transAxes)


def run(root, manuscript_dir=None):
    if manuscript_dir is not None:
        import runpy
        renderer=Path(__file__).resolve().parents[2] / 'figures/main/fig5_benchmark.py'
        runpy.run_path(str(renderer))['render'](root,manuscript_dir)
        return
    root=Path(root);out=root/'output';f=root/'figures';tables=root/'tables'
    f.mkdir(exist_ok=True);tables.mkdir(exist_ok=True)
    meta=json.loads((root/'data/metadata.json').read_text());metrics=json.loads((out/'metrics.json').read_text())
    genes=pd.read_csv(out/'target_genes.tsv',sep='\t',keep_default_na=False)
    cells=pd.read_csv(out/'test_cells.tsv',sep='\t',keep_default_na=False)
    y=np.load(out/'observed_rna.npy',allow_pickle=False);pred=np.load(out/'predicted_rna.npy',allow_pickle=False)
    with np.load(out/'model.npz',allow_pickle=False) as model:
        mean=model['training_gene_mean'];sd=np.maximum(model['training_gene_std'],1e-8)
    selected=genes.sort_values(['training_variance','source_feature_column'],ascending=[False,True],kind='stable').head(20)
    major_order=['Neuron','Glial cell','Myeloid cell'];cells['test_row']=np.arange(len(cells));cells['major_order']=pd.Categorical(cells.cell_type_major,categories=major_order,ordered=True)
    ordered=cells.sort_values(['major_order','cell_id'],kind='stable');ci=ordered.test_row.to_numpy();gi=selected.target_column.to_numpy(dtype=int)
    measured_z=((y-mean)/sd)[ci][:,gi].T;predicted_z=((pred-mean)/sd)[ci][:,gi].T
    labels=[r.feature_name or r.feature_index for r in selected.itertuples()]
    if manuscript_dir is None:
        selected.to_csv(tables/'Figure5_display_genes.tsv',sep='\t',index=False)
        ordered.drop(columns='major_order').to_csv(tables/'Figure5_display_cells.tsv',sep='\t',index=False)
        for name,a in [('observed',measured_z),('predicted',predicted_z)]:
            pd.DataFrame(a,index=selected.feature_index,columns=ordered.cell_id).to_csv(tables/f'Figure5_{name}_training_z.tsv',sep='\t',index_label='feature_index')
    fig=plt.figure(figsize=(12,10.4))
    gs=fig.add_gridspec(2,2,left=.09,right=.96,top=.895,bottom=.17,hspace=.42,wspace=.14,height_ratios=[.90,1.15])
    ax=fig.add_subplot(gs[0,0]);ax.set_axis_off();ax.set_title('A  Paired data ready for reuse',loc='left',weight='bold',pad=14,color=INK)
    card(ax,.69,.27,'Aligned count matrices','RNA: 1,105 cells × 36,601 genes\nATAC: 1,105 cells × 1,657,194 hg38 cPeaks',BLUE)
    card(ax,.36,.27,'Shared cell information','Cell IDs · major identities · subtypes\nFixed train / validation / test rows',TEAL)
    card(ax,.03,.27,'NumPy access','Sparse counts as .npy arrays\nDense model inputs and RNA targets',ORANGE)
    ax=fig.add_subplot(gs[0,1]);ax.set_axis_off();ax.set_title('B  One ATAC-to-RNA workflow',loc='left',weight='bold',pad=14,color=INK)
    boxes=[(.72,'Load paired cells','893 train · 111 validation · 101 test'),(.39,'Fit ATAC preprocessing on training cells','10,000 peaks → TF–IDF → 32 dimensions'),(.06,'Train ridge regression and predict RNA','1,000 RNA targets · saved model and outputs')]
    for y0,head,body in boxes:card(ax,y0,.23,head,body,BLUE)
    for a,b in [(.71,.64),(.38,.31)]:ax.annotate('',xy=(.5,b),xytext=(.5,a),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':GRAY,'lw':1.7})
    sub=gs[1,:].subgridspec(2,2,height_ratios=[.045,1],hspace=.10,wspace=.09)
    encoded=np.array([major_order.index(x) for x in ordered.cell_type_major])
    axes=[]
    for col,(name,vals) in enumerate([('Observed RNA',measured_z),('Predicted RNA',predicted_z)]):
        strip=fig.add_subplot(sub[0,col]);strip.imshow(encoded[None,:],aspect='auto',cmap=ListedColormap([BLUE,TEAL,ORANGE]),vmin=0,vmax=2,interpolation='nearest');strip.set_axis_off();strip.set_title(name,fontsize=11,weight='bold',pad=6,color=INK)
        ax=fig.add_subplot(sub[1,col]);im=ax.imshow(vals,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto',interpolation='nearest');axes.append(ax)
        ax.set_yticks(np.arange(len(labels)),labels if col==0 else [],fontsize=8)
        ax.set_xticks([0,len(ci)-1],['1',str(len(ci))]);ax.set_xlabel('Same test cells, ordered by major identity')
        for edge in np.flatnonzero(np.diff(encoded))+.5:ax.axvline(edge,color='white',lw=.7)
        ax.tick_params(axis='y',length=0)
    # Keep panel C separate from the two heatmap subtitles.
    fig.text(.09,.571,'C  RNA predictions for the held-out cells',fontsize=12,weight='bold',color=INK)
    fig.text(.09,.549,'20 genes selected by training variance; all 101 test cells',fontsize=9,color=GRAY)
    cax=fig.add_axes([.35,.045,.30,.015]);fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[-2,0,2]);cax.set_xlabel('RNA z score using training mean and standard deviation',fontsize=9)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip([BLUE,TEAL,ORANGE],major_order)],loc='lower left',bbox_to_anchor=(.085,.079),ncols=3,frameon=False,fontsize=9)
    ng=metrics['genes_with_finite_test_correlation']
    fig.text(.96,.092,f'Median gene Pearson r = {metrics["median_gene_pearson"]:.3f}\nAcross {ng:,} evaluable RNA targets',ha='right',va='center',fontsize=10,color=INK)
    number=5
    fig.suptitle(f'Figure {number} | A runnable machine-learning example with scMORA',fontsize=15,weight='bold',y=.98,color=INK)
    fig.text(.5,.946,'Human prefrontal cortex · GSE272082 / GSM8392674',ha='center',fontsize=10,color=GRAY)
    dest=Path(manuscript_dir) if manuscript_dir else f
    if manuscript_dir and dest.name=="scMORA_Figure5":
        dest=dest/"figures"
    dest.mkdir(exist_ok=True)
    stem='scMORA_Figure5' if manuscript_dir else 'Figure_5_AI_usage_example'
    for ext in ['png','pdf','svg']:fig.savefig(dest/f'{stem}.{ext}',dpi=260)
    plt.close(fig)
    print(f'Rendered Figure {number}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--manuscript-dir',type=Path,help='Export the current manuscript Figure 5 to this directory.')
    a=p.parse_args();run(a.root,a.manuscript_dir)
