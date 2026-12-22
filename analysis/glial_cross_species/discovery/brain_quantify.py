import os
"""Read-only brain pilot: current retained cells, paired counts, native promoter-overlap summaries.

No source matrices, released labels, or catalog entries are modified.
"""
from pathlib import Path
import json, hashlib, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from scipy.stats import spearmanr
from anndata.io import read_elem, sparse_dataset

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve()
R=Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(ROOT / '07_resource' / 'v1'))).resolve()
O=Path(__file__).resolve().parent
for sub in ['profiles','windows','logs','references']:(O/sub).mkdir(exist_ok=True,parents=True)
import importlib.util
spec=importlib.util.spec_from_file_location('brain_resource',R/'resource.py')
resource=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource)

PANEL={
 'Astrocyte':['AQP4','ALDH1L1','SLC1A2','SLC1A3','GLUL','GJA1','SOX9','S100B'],
 'Oligodendrocyte':['MBP','PLP1','MOG','MAG','MOBP','CNP','CLDN11','UGT8','SOX10','MYRF'],
 'OPC':['PDGFRA','CSPG4','VCAN','PTPRZ1','OLIG1','OLIG2'],
 'Neuron':['SNAP25','SYT1','RBFOX3','STMN2','MAP2','SLC17A7','CAMK2A','GAD1','GAD2'],
 'Brain myeloid':['P2RY12','CX3CR1','CSF1R','AIF1','TYROBP','C1QA','C1QB','C1QC','TMEM119']}
LABEL_MAP={'Astrocyte':'Astrocyte','Oligodendrocyte':'Oligodendrocyte','Oligodendrocyte precursor cell':'OPC','Neuron':'Neuron','Microglia':'Brain myeloid','Monocyte/macrophage':'Brain myeloid','Myeloid cell':'Brain myeloid','Macrophage':'Brain myeloid'}
MIN_CELLS=50
FLANK=2000
CHUNK=256

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def orthologs():
    path=R/'examples/biology/references/HOM_MouseHumanSequence.rpt'
    d=pd.read_csv(path,sep='\t',dtype=str,keep_default_na=False)
    n=d.groupby(['DB Class Key','NCBI Taxon ID']).size().unstack(fill_value=0)
    keys=n.index[(n['9606']==1)&(n['10090']==1)]
    h=d[(d['NCBI Taxon ID']=='9606')&d['DB Class Key'].isin(keys)]
    m=d[(d['NCBI Taxon ID']=='10090')&d['DB Class Key'].isin(keys)]
    q=h[['DB Class Key','Symbol','EntrezGene ID']].merge(m[['DB Class Key','Symbol','EntrezGene ID']],on='DB Class Key',suffixes=('_human','_mouse'))
    q.columns=['mgi_class','human_symbol','human_entrez','mouse_symbol','mouse_entrez']
    q=q[~q.human_symbol.duplicated(False)&~q.mouse_symbol.duplicated(False)].sort_values('human_symbol').reset_index(drop=True)
    q.to_csv(O/'orthologs_one_to_one.tsv',sep='\t',index=False)
    return q,path

def reference(build):
    cols=['bin','name','chrom','strand','txStart','txEnd','cdsStart','cdsEnd','exonCount','exonStarts','exonEnds','score','symbol','cdsStartStat','cdsEndStat','exonFrames']
    d=pd.read_csv(O/'references'/f'{build}_ncbiRefSeqCurated.txt.gz',sep='\t',names=cols)
    d=d[d.chrom.str.match(r'^chr(?:[0-9]+|X|Y)$')].copy()
    d['tss']=np.where(d.strand.eq('+'),d.txStart,d.txEnd-1)
    # All curated TSS per symbol, exact duplicates removed. A peak is counted once per gene.
    return d[['symbol','chrom','tss','name','strand']].drop_duplicates(['symbol','chrom','tss'])

def project_peaks(v,genes,ref):
    raw=v['interval'] if 'interval' in v else v['feature_name']
    p=raw.astype(str).str.extract(r'^(.+?)(?::|_)(\d+)[-_](\d+)$')
    assert p.notna().all().all(),'Unparseable peak'
    chrom=p[0].to_numpy();start=p[1].astype(np.int64).to_numpy();end=p[2].astype(np.int64).to_numpy()
    assert np.all(end>start)
    peakids=[];geneids=[];windows=[]
    lookup={}
    for c in np.unique(chrom):
        ii=np.flatnonzero(chrom==c);order=np.argsort(start[ii]);ii=ii[order]
        lookup[c]=(ii,start[ii],end[ii],int(np.max(end[ii]-start[ii])))
    rg=ref.groupby('symbol',sort=False)
    for j,gene in enumerate(genes):
        found=set();n_tss=0
        if gene in rg.groups:
            for row in rg.get_group(gene).itertuples():
                n_tss+=1;lo=max(0,int(row.tss)-FLANK);hi=int(row.tss)+FLANK+1
                if row.chrom in lookup:
                    ix,s,e,maxwidth=lookup[row.chrom]
                    a=np.searchsorted(s,lo-maxwidth,side='right');b=np.searchsorted(s,hi,side='left')
                    found.update(ix[a:b][e[a:b]>lo].tolist())
        peakids.extend(sorted(found));geneids.extend([j]*len(found))
        windows.append((gene,n_tss,len(found)))
    mapping=sparse.csr_matrix((np.ones(len(peakids),dtype=np.float64),(peakids,geneids)),shape=(len(v),len(genes)))
    return mapping,pd.DataFrame(windows,columns=['native_symbol','n_curated_tss','n_overlapping_peaks'])

def run_one(rec,q,refs):
    did=rec['dataset_id'];path=O/'profiles'/f'{did}.parquet'
    if path.exists() and (O/'logs'/f'{did}.json').exists():
        prior=json.loads((O/'logs'/f'{did}.json').read_text())
        assert prior['profile_sha256']==sha(path)
        return prior
    started=time.time();cells=pd.read_parquet(R/rec['cell_table'])
    assert len(cells)==int(rec['cells_retained']) and cells.cell_id.is_unique
    labels=cells.display_cell_type.astype(str).map(LABEL_MAP).fillna('Other')
    types=[t for t in PANEL if ((labels==t)&cells.label_eligible.astype(bool)).sum()>=MIN_CELLS]
    mask=cells.label_eligible.astype(bool)&labels.isin(types)
    chosen=cells[mask].copy();labs=labels[mask].to_numpy();rows=chosen.source_row.to_numpy(np.int64)
    build='hg38' if rec['species']=='Homo_sapiens' else 'mm10'
    symbolcol='human_symbol' if build=='hg38' else 'mouse_symbol'
    with h5py.File(R/rec['matrix_path'],'r') as f:
        resource._check_source(f,rec,cells)
        rv=read_elem(f['mod/rna/var']);av=read_elem(f['mod/atac/var'])
        symbols=rv.feature_name.astype(str)
        unique=~symbols.duplicated(False)
        sl=pd.Series(np.arange(len(rv))[unique],index=symbols[unique])
        genes=q[q[symbolcol].isin(sl.index)].copy().reset_index(drop=True)
        gi=sl.loc[genes[symbolcol]].to_numpy(np.int64)
        proj,windows=project_peaks(av,genes[symbolcol].tolist(),refs[build])
        windows['human_symbol']=genes.human_symbol
        windows.to_csv(O/'windows'/f'{did}.tsv.gz',sep='\t',index=False)
        ng=len(genes);nt=len(types)
        rs=np.zeros((nt,ng));ats=rs.copy();rl=rs.copy();al=rs.copy();rd=rs.copy();ad=rs.copy()
        rtot=np.zeros(nt);atot=np.zeros(nt);nn=np.zeros(nt,dtype=int)
        typeidx={t:i for i,t in enumerate(types)}
        rsparse=sparse_dataset(f['mod/rna/layers/counts']);asparse=sparse_dataset(f['mod/atac/layers/counts'])
        # Retain only the fixed illustrative panel for within-cell coupling summaries.
        panel_idx=np.flatnonzero(genes.human_symbol.isin([x for z in PANEL.values() for x in z]))
        panels=[]
        for a in range(0,len(rows),CHUNK):
            row=rows[a:a+CHUNK];lab=labs[a:a+CHUNK]
            xr=rsparse[row,:].tocsr().astype(np.float64);xa=asparse[row,:].tocsr().astype(np.float64)
            rt=np.asarray(xr.sum(axis=1)).ravel();at=np.asarray(xa.sum(axis=1)).ravel()
            assert np.allclose(rt,chosen.qc_rna_total_counts.iloc[a:a+CHUNK])
            assert np.allclose(at,chosen.qc_atac_total_peak_counts.iloc[a:a+CHUNK])
            xr=xr[:,gi];xa=(xa@proj).tocsr()
            nr=(sparse.diags(1e4/np.maximum(rt,1))@xr).tocsr();nr.data=np.log1p(nr.data)
            na=(sparse.diags(1e4/np.maximum(at,1))@xa).tocsr();na.data=np.log1p(na.data)
            panels.append((lab.copy(),nr[:,panel_idx].toarray(),na[:,panel_idx].toarray(),np.log1p(rt),np.log1p(at)))
            for t in np.unique(lab):
                k=typeidx[t];ix=np.flatnonzero(lab==t)
                nn[k]+=len(ix);rtot[k]+=rt[ix].sum();atot[k]+=at[ix].sum()
                rs[k]+=np.asarray(xr[ix].sum(axis=0)).ravel();ats[k]+=np.asarray(xa[ix].sum(axis=0)).ravel()
                rl[k]+=np.asarray(nr[ix].sum(axis=0)).ravel();al[k]+=np.asarray(na[ix].sum(axis=0)).ravel()
                rd[k]+=np.asarray((xr[ix]>0).sum(axis=0)).ravel();ad[k]+=np.asarray((xa[ix]>0).sum(axis=0)).ravel()
        frames=[]
        for i,t in enumerate(types):
            z=genes.copy();z['dataset_id']=did;z['study_id']=rec['study_id'];z['species']=rec['species'];z['cell_type']=t;z['n_cells']=int(nn[i])
            z['rna_sum']=rs[i];z['atac_sum']=ats[i];z['rna_total']=rtot[i];z['atac_total']=atot[i]
            z['rna_mean_log1p']=rl[i]/nn[i];z['atac_mean_log1p']=al[i]/nn[i]
            z['rna_detected_fraction']=rd[i]/nn[i];z['atac_detected_fraction']=ad[i]/nn[i]
            z['n_curated_tss']=windows.n_curated_tss.to_numpy();z['n_overlapping_peaks']=windows.n_overlapping_peaks.to_numpy()
            # No observed peak means unmeasured for this summary, not closed chromatin.
            z.loc[z.n_overlapping_peaks.eq(0),['atac_sum','atac_mean_log1p','atac_detected_fraction']]=np.nan
            frames.append(z)
        pd.concat(frames,ignore_index=True).to_parquet(path,index=False)
        coupling=[]
        if panels:
            pl=np.concatenate([x[0] for x in panels]);pr=np.concatenate([x[1] for x in panels]);pa=np.concatenate([x[2] for x in panels]);rt=np.concatenate([x[3] for x in panels]);at=np.concatenate([x[4] for x in panels])
            for t in types:
                ix=pl==t;design=np.column_stack([np.ones(ix.sum()),rt[ix],at[ix]])
                rres=pr[ix]-design@np.linalg.lstsq(design,pr[ix],rcond=None)[0]
                ares=pa[ix]-design@np.linalg.lstsq(design,pa[ix],rcond=None)[0]
                for j,gj in enumerate(panel_idx):
                    if windows.n_overlapping_peaks.iloc[gj]==0:continue
                    valid=np.std(pr[ix,j])>1e-10 and np.std(pa[ix,j])>1e-10
                    coupling.append(dict(dataset_id=did,study_id=rec['study_id'],species=rec['species'],cell_type=t,human_symbol=genes.human_symbol.iloc[gj],n_cells=int(ix.sum()),spearman=float(spearmanr(pr[ix,j],pa[ix,j]).statistic) if valid else np.nan,depth_adjusted_pearson=float(np.corrcoef(rres[:,j],ares[:,j])[0,1]) if valid and np.std(rres[:,j])>1e-10 and np.std(ares[:,j])>1e-10 else np.nan))
        pd.DataFrame(coupling).to_csv(O/'profiles'/f'{did}_coupling.tsv',sep='\t',index=False)
    report=dict(dataset_id=did,study_id=rec['study_id'],species=rec['species'],retained=len(cells),analyzed_cells=int(nn.sum()),types=dict(zip(types,nn.tolist())),orthologs=len(genes),genes_with_promoter_peaks=int((windows.n_overlapping_peaks>0).sum()),seconds=round(time.time()-started,2),matrix_path=rec['matrix_path'],source_sha256=rec['source_sha256'],cell_table_sha256=rec['cell_table_sha256'],profile_sha256=sha(path))
    (O/'logs'/f'{did}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    return report

def main():
    selected=pd.read_csv(O/'selected_libraries.tsv',sep='\t')
    catalog=pd.read_parquet(R/'catalog/datasets.parquet')
    d=catalog[catalog.dataset_id.isin(selected.dataset_id)]
    assert len(d)==len(selected)
    q,hom=orthologs();refs={k:reference(k) for k in ['hg38','mm10']}
    config=dict(version='brain_pilot_v1',minimum_cells_per_library_type=MIN_CELLS,promoter_tss_flank_bp=FLANK,tss_selection='union of all curated RefSeq TSS on main autosomes/X/Y; each native peak counted at most once per gene',atac_summary='native peak counts overlapping TSS windows; not fragment recount or homologous enhancers',normalization='per-cell whole-modality total to 10000 then log1p; pseudobulk raw sums also retained',label_map=LABEL_MAP,panel=PANEL,homology_file=str(hom),homology_sha256=sha(hom),selected_manifest_sha256=sha(O/'selected_libraries.tsv'),selection_basis='all recorded unaffected human midbrain controls; all mouse SN age groups; human PFC controls in two studies; three WT GFP mouse mPFC controls; no selection by molecular results',created_utc=pd.Timestamp.now(tz='UTC').isoformat())
    (O/'analysis_config.json').write_text(json.dumps(config,indent=2))
    reports=[];errors=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(run_one,r,q,refs):r['dataset_id'] for r in d.to_dict('records')}
        for future in as_completed(futures):
            try:reports.append(future.result())
            except Exception as e:
                errors.append(dict(dataset_id=futures[future],error=str(e),traceback=traceback.format_exc()));print(errors[-1],flush=True)
    (O/'quantification_summary.json').write_text(json.dumps(dict(completed=reports,errors=errors),indent=2))
    if errors:raise RuntimeError(f'{len(errors)} library failures')

if __name__=='__main__':main()
