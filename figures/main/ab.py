"""Figure 2, panels A and B. Inputs are the frozen library-level summaries."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

INK = '#162F3C'
TEAL = '#087F80'
BLUE = '#34649D'
GOLD = '#B37B32'
GRAY = '#73858D'
TEXT = '#425965'
GRID = '#DAE3E6'
GROUPS = ['All', 'Human', 'Mouse', 'Other mammals', 'Other animals', 'Plants']
COUNTS = [1520, 909, 412, 74, 90, 35]


def data(root):
    sources = Path(root) / 'supporting_info'
    a = pd.read_table(sources / 'Figure2A_library_QC.tsv').set_index('dataset_id', verify_integrity=True)
    b = pd.read_table(sources / 'Figure2B_library_coordinates.tsv').set_index('dataset_id', verify_integrity=True)
    r11 = pd.read_table(Path(root) / 'tables/R11_QC_metrics_formal_libraries.tsv')
    r = r11.pivot(index='dataset_id', columns=['stage','metric'], values='median')
    assert len(a) == len(b) == len(r) == 1520 and set(a.index) == set(b.index) == set(r.index)
    r = r.loc[a.index]
    b = b.loc[a.index]
    for stage in ('before', 'after'):
        for name in ('rna_n_genes', 'atac_n_peaks'):
            np.testing.assert_array_equal(a[name + '_' + stage], r[stage, name])
    columns = ['rna_median_detected_genes', 'atac_median_detected_peaks',
               'rna_median_total_counts', 'atac_median_total_peak_counts']
    np.testing.assert_array_equal(b[columns], r['after'][['rna_n_genes', 'atac_n_peaks',
                                                        'rna_total_counts', 'atac_total_peak_counts']])
    assert b.platform.value_counts().to_dict() == {'10x Multiome':1434, 'DOGMA-seq':30, 'Unreported':56}
    assert b.cells_after_count_qc.sum() == 9648535
    ranks = b[columns].rank(method='average').to_numpy()
    raw = np.corrcoef(ranks[:, :2].T)[0,1]
    X = np.column_stack([np.ones(len(b)), ranks[:,2:]])
    residuals = ranks[:,:2] - X @ np.linalg.lstsq(X, ranks[:,:2],rcond=None)[0]
    partial = np.corrcoef(residuals.T)[0,1]
    assert round(raw,6) == .408492 and round(partial,6) == .143291
    groups = [a] + [a[a.taxon_group == key] for key in GROUPS[1:]]
    assert list(map(len,groups)) == COUNTS
    return groups,b,raw,partial


def _ab_text(fig,x,y,s,size=7.4,ink=INK,align='left',weight='normal',**kw):
    return fig.text(x,y,s,ha=align,va='center',fontsize=size,color=ink,
                    weight=weight,fontfamily='DejaVu Sans',**kw)


def _violin(ax, x, pairs, high, color):
    """Half-violins on square-root axes, with quantiles evaluated on the original counts."""
    stems = x + np.array([-.102,.102])
    v = np.sqrt(pairs)
    seg = np.stack([np.broadcast_to(stems,v.shape),v],axis=-1)
    opacity = min(.33, .132 * (350 / len(v)) ** .42)
    ax.add_collection(LineCollection(seg,colors='#69838F',lw=.32,alpha=opacity,zorder=2))
    for j,(cx,fill,edge,sign) in enumerate(zip(stems,['#BFCBD0',color],[GRAY,color],[-1,1])):
        t = v[:,j]
        b = max(np.std(t,ddof=1) * len(t)**(-.2), .015*np.sqrt(high))
        gy = np.linspace(t.min(), t.max(), 128)
        density = np.exp(-.5*((gy[:,None]-t[None,:])/b)**2).sum(axis=1)
        gx = cx + sign * .31 * density/density.max()
        ax.fill_betweenx(gy,cx,gx,color=fill,alpha=.73 if j == 0 else .61,lw=0,zorder=1)
        ax.plot(gx,gy,color=edge,lw=.45,zorder=2,alpha=.86)
        lo,q1,med,q3,hi = np.sqrt(np.quantile(pairs[:,j],[.05,.25,.5,.75,.95]))
        ax.vlines(cx,lo,hi,color=edge,lw=.75,zorder=3)
        ax.hlines([lo,hi],cx-.031,cx+.031,color=edge,lw=.68,zorder=3)
        ax.add_patch(Rectangle((cx-.034,q1),.068,q3-q1,edgecolor=edge,facecolor='white',lw=.76,zorder=4))
        ax.hlines(med,cx-.043,cx+.043,color=INK,lw=.96,zorder=5)


def draw(fig,root):
    groups,coords,raw,partial = data(root)
    for label,x in [('A',.037),('B',.625)]:
        fig.text(x,.978,label,va='top',ha='left',fontsize=13,weight='bold',color=INK,
                 fontfamily='DejaVu Sans')
    for x,label,c in [(.117,'Before QC','#BFCBD0'),(.260,'After QC, RNA',BLUE),(.426,'After QC, ATAC',TEAL)]:
        fig.add_artist(Rectangle((x,.9655),.011,.0078,transform=fig.transFigure,
                                 fc=c,ec='none',alpha=.85))
        _ab_text(fig,x+.017,.9693,label)
    left,width = .099,.511
    for i,(label,n) in enumerate(zip(GROUPS,COUNTS)):
        x = left + (i+.5)*width/6
        _ab_text(fig,x,.9435,label.replace('Other ','Other\n'),7.35,INK,'center','bold',linespacing=1.03)
        _ab_text(fig,x,.9245,f'n = {n:,}',7.05,TEXT,'center')
    for base,metric,ylabel,high,ticks,c in [
        (.838,'rna_n_genes','RNA genes / cell',7600,[0,500,2000,4000,7000],BLUE),
        (.722,'atac_n_peaks','ATAC peaks / cell',42000,[0,2500,10000,20000,40000],TEAL)]:
        ax = fig.add_axes([left,base,width,.072])
        ax.set_ylim(0,np.sqrt(high))
        ax.set_xlim(-.5,5.5)
        ax.set_xticks([])
        ax.set_yticks(np.sqrt(ticks),[str(t) if t<1000 else f'{t/1000:g}k' for t in ticks])
        ax.tick_params(axis='y',labelsize=7,length=0,pad=3,colors=TEXT)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=GRID,lw=.45)
        ax.set_axisbelow(True)
        _ab_text(fig,.046,base+.036,ylabel,7.2,c,'center','bold',rotation=90)
        _ab_text(fig,left-.005,base-.011,'Before',7.0,TEXT,'right')
        _ab_text(fig,left-.005,base-.021,'After',7.0,c,'right')
        for i,d in enumerate(groups):
            pair = d[[metric+'_before',metric+'_after']].to_numpy()
            _violin(ax,i,pair,high,c)
            pre,post = np.median(pair,axis=0)
            x=left+(i+.5)*width/6
            for v,dy,co in [(pre,.011,TEXT),(post,.021,c)]:
                _ab_text(fig,x,base-dy,f'{v:,.2f}'.rstrip('0').rstrip('.'),7.05,co,'center')
    for x,label,c in [(.665,'10x Multiome',TEAL),(.785,'DOGMA-seq',GOLD),(.888,'Unreported',BLUE)]:
        fig.add_artist(Line2D([x],[.9693],transform=fig.transFigure,marker='o',
                              markersize=4.2,mec='none',mfc=c,ls='none'))
        _ab_text(fig,x+.009,.9693,label,7.15)
    span=.274
    ax = fig.add_axes([.688,.730,span,span*210/297])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(190,10000)
    ax.set_ylim(450,50000)
    ax.set_xticks([250,500,1000,2000,5000,10000],['250','500','1k','2k','5k','10k'])
    ax.set_yticks([500,1000,2000,5000,10000,20000,50000],['500','1k','2k','5k','10k','20k','50k'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=7,length=2,pad=2,width=.45,colors=TEXT)
    ax.set_xlabel('Median RNA genes / cell',weight='bold',color=BLUE,fontsize=7.6,labelpad=3)
    ax.set_ylabel('Median ATAC peaks / cell',weight='bold',color=TEAL,fontsize=7.6,labelpad=3)
    ax.grid(color=GRID,lw=.45)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color('#9BAEB6')
        spine.set_linewidth(.5)
    for label,c,size,alpha in [('10x Multiome',TEAL,5,.51),('Unreported',BLUE,8,.80),('DOGMA-seq',GOLD,9,.93)]:
        sub = coords.loc[coords.platform.eq(label)]
        ax.scatter(sub.rna_median_detected_genes,sub.atac_median_detected_peaks,s=size,
                   facecolors=c,alpha=alpha,linewidths=0,edgecolors='none')
    for j,label in enumerate([f'Raw ρ = {raw:.2f}',f'Partial ρ = {partial:.3f}',f'n = {len(coords):,}']):
        ax.text(.038,.974-.056*j,label,transform=ax.transAxes,ha='left',va='top',
                fontsize=7.45,color=INK)


if __name__=='__main__':
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.transforms import Bbox
    path=Path(__file__).resolve()
    root=path.parent / 'fig2_assets'
    fig=plt.figure(figsize=(210/25.4,297/25.4))
    draw(fig,root)
    w,h=fig.get_size_inches()
    fig.savefig(path.with_name('ab_preview.png'),dpi=180,bbox_inches=Bbox.from_extents(0,.68*h,w,h))
