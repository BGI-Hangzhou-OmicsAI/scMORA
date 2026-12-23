"""Render manuscript Figure 5 (provenance-aware cross-study Blood benchmark and GSM8392674 reference)."""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
FAIR = Path(os.environ.get("SCMORA_CROSSSTUDY_TABLES", str(RELEASE_ROOT / "source_tables" / "result5_crossstudy"))).resolve()
OLD = Path(os.environ.get("SCMORA_BENCHMARK_ROOT", str(RELEASE_ROOT / "analysis" / "atac_to_rna_benchmark"))).resolve()
FIGDIR = Path(os.environ.get("SCMORA_FIGURE_OUT", str(RELEASE_ROOT / "figures" / "main" / "output"))).resolve()
FIGDIR.mkdir(parents=True, exist_ok=True)
W,H=np.array([210,297])*72/25.4
INK='#172E3B'; GRAY='#526571'; GRID='#D4DADD'; TEAL='#15806F'; PURPLE='#584766'; ORANGE='#BB6C23'; BLUE='#326CB0'; MT='#9D667A'; NUC='#284B58'
COND_COL={'Within-library':'#6C8DA3','Leaky random':'#A98F5B','Source-grouped':'#15806F'}
CLASSES=['B cell','T cell','Myeloid cell']; CLASS_COL=['#326CB0','#15806F','#BB6C23']

def lab(fig,x,y,s,size=7,**kw):
    kw.setdefault('color',INK)
    fig.text(x/W,1-y/H,s,va='center',fontsize=size,**kw)
def ax(fig,x,y,w,h): return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def head(fig,y,letter,title): lab(fig,20,y,letter,14,weight='bold'); lab(fig,37,y,title,10.3,weight='bold')
def rule(fig,y): fig.add_artist(plt.Line2D([20/W,575/W],[1-y/H]*2,color=GRID,lw=.65,transform=fig.transFigure))

def q(df): return (df.quantile(.25),df.median(),df.quantile(.75))

def load():
  fair=json.loads((FAIR/'Result5_fair_equal_metrics.json').read_text(encoding='utf8'))
  sg=pd.read_csv(FAIR/'Result5_source_grouped_per_gene.tsv',sep='\t')
  lr=pd.read_csv(FAIR/'Result5_leaky_random_per_gene.tsv',sep='\t')
  sgc=pd.read_csv(FAIR/'Result5_source_grouped_per_cell.tsv',sep='\t')
  lrc=pd.read_csv(FAIR/'Result5_leaky_random_per_cell.tsv',sep='\t')
  oldg=pd.read_csv(OLD/'output/target_genes.tsv',sep='\t')
  oldm=json.loads((OLD/'output/metrics.json').read_text(encoding='utf8'))
  obs=np.load(OLD/'output/observed_rna.npy'); pred=np.load(OLD/'output/predicted_rna.npy')
  test=pd.read_csv(OLD/'output/test_cells.tsv',sep='\t')
  top=oldg.sort_values(['training_variance','source_feature_column'],ascending=[False,True]).head(20).reset_index(drop=True)
  genes=oldg.copy(); genes['mitochondrial']=genes.feature_name.str.startswith('MT-',na=False)
  return fair,sg,lr,sgc,lrc,oldg,oldm,obs,pred,test,top,genes

def panel_a(fig,fair):
  head(fig,17,'A','Release scale and provenance-aware benchmark design')
  a=ax(fig,20,33,555,54); a.set(xlim=(0,555),ylim=(54,0)); a.axis('off')
  a.text(0,10,'scMORA release',fontsize=10,weight='bold'); a.text(0,25,'1,520 libraries · 24 species',fontsize=7); a.text(0,38,'9,608,137 paired cells · 215.71 GB sparse matrices',fontsize=7)
  a.plot([160,178],[25,25],color=GRAY,lw=.9); a.plot([178,178,196],[25,11,11],color=GRAY,lw=.9); a.plot([178,178,196],[25,39,39],color=GRAY,lw=.9)
  a.text(204,11,'Public matrices',fontsize=8.4,weight='bold'); a.text(204,25,'.npz + Parquet axes · native and ref40 projections',fontsize=6.7); a.text(204,39,'Benchmark cohort',fontsize=8.4,weight='bold'); a.text(204,51,'human Blood · 13 libraries · 5 held-out source groups',fontsize=6.7)
  lab(fig,21,103,'Catalog split by source group',8.1,weight='bold'); lab(fig,306,103,'Equal-size benchmark cells',8.1,weight='bold')
  # left catalog table
  counts=pd.DataFrame({'Groups':[198,24,26],'Libraries':[1208,170,142],'Retained cells':[7518213,1160000,929924]},index=['Train','Validation','Test'])
  cols=[('Groups','#584766',198),('Libraries','#B4A4BE',1208),('Retained cells','#9AAEB4',7518213)]
  xcols=[78,143,208]
  for x,(title,col,_) in zip(xcols,cols):
    fig.add_artist(Rectangle((x/W,1-120/H),5/W,5/H,facecolor=col,transform=fig.transFigure)); lab(fig,x+8,122,title,6.1,weight='bold')
  for i,(name,row) in enumerate(counts.iterrows()):
    yy=138+i*14
    lab(fig,64,yy,name,6.4,ha='right',weight='bold')
    for x,(title,col,maximum) in zip(xcols,cols):
      w=42*(row[title]/maximum)
      fig.add_artist(Rectangle((x/W,1-(yy+3.0)/H),w/W,6/H,facecolor=col,alpha=.88,transform=fig.transFigure))
      lab(fig,x+w+3,yy,f'{int(row[title]):,}',6.1,color=GRAY)
  lab(fig,22,183,'All related libraries remain in one split.',6.5,color=GRAY)
  # right benchmark blocks
  ab=ax(fig,316,117,240,48); ab.set(xlim=(0,1.72),ylim=(2.7,-.5)); ab.axis('off')
  rows=[('Train',6,1200,PURPLE),('Validation',2,400,'#B4A4BE'),('Test',5,1000,TEAL)]
  for i,(name,groups,cells,col) in enumerate(rows):
    ab.text(0,i,name,ha='left',va='center',fontsize=6.6,weight='bold'); barw=cells/1500; ab.barh(i,barw,left=.28,height=.58,color=col,alpha=.9); ab.text(.30+barw+.03,i,f'{groups} source groups · {cells:,} cells',va='center',fontsize=6.5)
  lab(fig,318,183,'Each condition uses 1,200 / 400 / 1,000 cells.',6.5,color=GRAY)
  lab(fig,318,194,'Within-library reference: GSM8392674, 893 / 111 / 101 cells.',6.5,color=GRAY)
  rule(fig,204)

def panel_b(fig,oldg,sg,lr,oldm):
  head(fig,216,'B','Within-library baseline and cross-study leakage contrast')
  lab(fig,22,236,'Within-library reference',8,weight='bold'); lab(fig,318,236,'Equal-size cross-study comparison',8,weight='bold')
  a=ax(fig,48,248,225,86); mt=oldg.feature_name.str.startswith('MT-',na=False)
  a.scatter(oldg.training_variance,oldg.test_pearson,s=6,color='#B8C4C8',alpha=.65,lw=0,label='Nuclear genes')
  a.scatter(oldg.loc[mt,'training_variance'],oldg.loc[mt,'test_pearson'],s=15,color=MT,marker='D',edgecolor='white',lw=.25,label='MT-* genes (n = 13)')
  fit=np.polyfit(oldg.training_variance,oldg.test_pearson,1); xx=np.array([oldg.training_variance.min(),oldg.training_variance.max()]); a.plot(xx,np.polyval(fit,xx),ls='--',lw=.8,color=GRAY)
  a.set(xlim=(.46,4.68),ylim=(-.15,.94),xticks=[1,2,3,4],yticks=[0,.3,.6,.9],xlabel='Training RNA variance',ylabel='Test Pearson r'); a.grid(axis='y',color=GRID,lw=.3)
  a.legend(frameon=False,fontsize=5.8,loc='lower right',handletextpad=0.3,borderaxespad=0.3)
  lab(fig,48,366,'GSM8392674: median r = 0.426 · 101 held-out cells',6.5,color=GRAY)
  # summary intervals
  b=ax(fig,330,248,235,86); b.set(xlim=(0,.76),ylim=(-.7,2.7),yticks=[0,1,2],yticklabels=['Within-library','Leaky random','Source-grouped'],xlabel='Per-gene Pearson r'); b.axvline(0,color=GRAY,lw=.5)
  stats=[('Within-library',oldg.test_pearson),('Leaky random',lr.pearson),('Source-grouped',sg.pearson)]
  for i,(name,vals) in enumerate(stats):
    q25,med,q75=q(vals); col=COND_COL[name]; b.plot([q25,q75],[i,i],color=col,lw=5,solid_capstyle='butt'); b.plot(med,i,'o',color=col,ms=6); b.text(min(q75+.016,.565),i,f'{med:.3f} [{q25:.3f}–{q75:.3f}]',va='center',fontsize=6.3)
  b.set_xticks([0,.2,.4,.6]); b.grid(axis='x',color=GRID,lw=.3); b.spines['left'].set_visible(False)
  lab(fig,318,366,'Δ median r (leaky − source-grouped) = 0.192',6.6,weight='bold',color=TEAL)
  lab(fig,318,378,'Leaky random mixes the same 13 libraries across splits (leakage diagnostic only).',6.1,color=GRAY)
  rule(fig,390)

def panel_c(fig,sg,lr,sgc,lrc,fair):
  head(fig,404,'C','Cross-study prediction under matched cell counts')
  h=ax(fig,45,432,250,90)
  bins=np.linspace(-.15,.75,31)
  h.hist(lr.pearson,bins=bins,color='#B7A98A',alpha=.60,label='Leaky random',edgecolor='white',lw=.3)
  h.hist(sg.pearson,bins=bins,color=TEAL,alpha=.58,label='Source-grouped',edgecolor='white',lw=.3)
  for vals,col,name in [(lr.pearson,'#8D7540','0.331'),(sg.pearson,TEAL,'0.138')]: h.axvline(vals.median(),color=col,lw=1.1,ls='--'); h.text(vals.median()+.012,h.get_ylim()[1]*.88,f'{name}',fontsize=6.5,color=col,weight='bold')
  h.set(xlim=(-.15,.75),xlabel='Per-gene Pearson r across test cells',ylabel='Genes',xticks=[0,.3,.6]); h.grid(axis='y',color=GRID,lw=.3); h.legend(frameon=False,fontsize=6,loc='upper left')
  lab(fig,45,423,'1,000 genes',7.3,weight='bold')
  # class medians and cell medians
  SHORT={'Leaky random':'Leaky','Source-grouped':'Grouped'}
  vals=[]; labels=[]; colors=[]
  for cond,df in [('Leaky random',lrc),('Source-grouped',sgc)]:
    for cl in CLASSES:
      x=df.loc[df.cell_type_major==cl,'pearson']; vals.append(x.median()); labels.append(f"{SHORT[cond]} {cl.replace(' cell','')}"); colors.append(COND_COL[cond])
    vals.append(df.pearson.median()); labels.append(f"{SHORT[cond]} all cells"); colors.append(COND_COL[cond])
  b=ax(fig,352,432,216,90); y=np.arange(len(vals)); b.barh(y,vals,color=colors,height=.65); b.set(yticks=y,yticklabels=labels,ylim=(len(vals)-.5,-.5),xlim=(0,.72),xlabel='Per-cell Pearson r'); b.grid(axis='x',color=GRID,lw=.3)
  for yy,v in zip(y,vals): b.text(v+.012,yy,f'{v:.3f}',va='center',fontsize=5.8)
  lab(fig,352,423,'Cell-level summary',7.3,weight='bold')
  lab(fig,45,553,'Source-grouped gene-level: 92.4% positive · 17.0% > 0.3 · 2.6% > 0.5',6.5,color=TEAL)
  lab(fig,45,565,'Leaky random gene-level: 100.0% positive · 58.3% > 0.3 · 15.3% > 0.5',6.5,color='#8D7540')
  lab(fig,352,553,'Source-grouped per-cell median = 0.489',6.5,color=TEAL)
  lab(fig,352,565,'Leaky random per-cell median = 0.564',6.5,color='#8D7540')
  rule(fig,578)

def panel_d(fig,obs,pred,test,top,oldg):
  head(fig,592,'D','Within-library observed and predicted expression reference')
  lab(fig,22,611,'GSM8392674 retained as a runnable reference example; cross-study distributions are shown in B–C.',6.7,color=GRAY)
  cl=['Neuron','Glial cell','Myeloid cell']; cc=['#326CB0','#15806F','#BB6C23']; encoded=pd.Categorical(test.cell_type_major,cl,ordered=True).codes
  order=test.assign(major=pd.Categorical(test.cell_type_major,cl,ordered=True)).sort_values(['major','cell_id']).index
  cm=LinearSegmentedColormap.from_list('RNA_z',['#425C62','#FAF6ED','#873750'])
  with np.load(OLD/'output/model.npz') as m: mean=m['training_gene_mean']; sd=m['training_gene_std']
  gi=top.target_column.to_numpy(); heats=[((arr[:,gi]-mean[gi])/np.maximum(sd[gi],1e-8))[order].T for arr in [obs,pred]]
  enc=encoded[order]
  for x,title,vals in zip([66,266],['Observed RNA','Predicted RNA'],heats):
    lab(fig,x+92,627,title,8.2,ha='center',weight='bold'); strip=ax(fig,x,635,184,6); strip.imshow(enc[None,:],aspect='auto',cmap=ListedColormap(cc),vmin=0,vmax=2,interpolation='nearest'); strip.axis('off'); aa=ax(fig,x,643,184,136); im=aa.imshow(vals,cmap=cm,aspect='auto',interpolation='nearest',vmin=-2,vmax=2); aa.set(xticks=[],yticks=np.arange(20) if x==66 else [],yticklabels=top.feature_name if x==66 else []); aa.tick_params(axis='y',length=0,labelsize=6.2,pad=4); aa.spines[:].set_visible(False)
    for bd in np.flatnonzero(np.diff(enc))+.5: aa.axvline(bd,color='white',lw=.5)
  bb=ax(fig,480,643,86,136); bb.barh(np.arange(20),top.test_pearson,color=np.where(top.feature_name.str.startswith('MT-'), '#BDC0C5',NUC),height=.7); bb.set(ylim=(19.5,-.5),xlim=(0,1.12),xticks=[0,.5,1],yticks=[]); bb.spines['left'].set_visible(False)
  for i,v in enumerate(top.test_pearson): bb.text(v+.022,i,f'{v:.3f}',fontsize=5.4,va='center')
  lab(fig,523,627,'Test Pearson r',7.8,ha='center',weight='bold')
  # Bottom legends: Gene z colorbar, Cell classes, Bar colors
  lab(fig,24,804,'Gene z (training mean and SD)',6.4,color=INK)
  ca=ax(fig,128,801,72,5); cb=fig.colorbar(im,cax=ca,orientation='horizontal',ticks=[-2,0,2]); cb.ax.tick_params(labelsize=5.8,pad=1,length=2)
  for idx,(cname,ccol) in enumerate(zip(['Neuron','Glial','Myeloid'],cc)):
    xx=236+idx*54
    fig.add_artist(Rectangle((xx/W,1-806.5/H),5.5/W,5.5/H,facecolor=ccol,transform=fig.transFigure))
    lab(fig,xx+8,804,cname,6.4,color=INK)
  for idx,(bname,bcol) in enumerate([('Nuclear',NUC),('MT-*', '#BDC0C5')]):
    xx=468+idx*52
    fig.add_artist(Rectangle((xx/W,1-806.5/H),5.5/W,5.5/H,facecolor=bcol,transform=fig.transFigure))
    lab(fig,xx+8,804,bname,6.4,color=INK)

def main():
  fair,sg,lr,sgc,lrc,oldg,oldm,obs,pred,test,top,genes=load()
  fig=plt.figure(figsize=(W/72,H/72))
  style={'font.family':'Arial','font.size':7,'axes.labelsize':6.8,'xtick.labelsize':6.1,'ytick.labelsize':6.1,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.edgecolor':GRAY,'axes.labelcolor':INK,'text.color':INK,'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'}
  with plt.rc_context(style):
    panel_a(fig,fair); panel_b(fig,oldg,sg,lr,oldm); panel_c(fig,sg,lr,sgc,lrc,fair); panel_d(fig,obs,pred,test,top,oldg)
    for ext in ['pdf','svg','png']: fig.savefig(FIGDIR/f'scMORA_Figure5.{ext}',dpi=300)
  plt.close(fig)
if __name__=='__main__': main()
