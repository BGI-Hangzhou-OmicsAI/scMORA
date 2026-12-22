import os
"""Quantify fixed human/mouse gene programs in independently selected additional species."""
from pathlib import Path
import sys,json,hashlib,time,traceback,importlib.util
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from anndata.io import read_elem,sparse_dataset

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve();R=Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(ROOT / '07_resource' / 'v1'))).resolve()
E=Path(__file__).resolve().parents[1];O=Path(__file__).resolve().parent;P=E/'discovery'
for sub in ['profiles','windows','logs','tables','figures','scripts']:(O/sub).mkdir(parents=True,exist_ok=True)
SPEC={'Macaca_mulatta':('macaque','rheMac10'),'Rattus_norvegicus':('rat','rn7'),'Felis_catus':('cat','felCat9'),'Bos_taurus':('cow','bosTau9')}
TYPES=['Astrocyte','Oligodendrocyte','OPC'];LABEL={'Astrocyte':'Astrocyte','Oligodendrocyte':'Oligodendrocyte','Oligodendrocyte precursor cell':'OPC'}
spec=importlib.util.spec_from_file_location('source_resource',R/'resource.py');rr=importlib.util.module_from_spec(spec);spec.loader.exec_module(rr)
COLS=['bin','name','chrom','strand','txStart','txEnd','cdsStart','cdsEnd','exonCount','exonStarts','exonEnds','score','symbol','cdsStartStat','cdsEndStat','exonFrames']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stripver(s):return str(s).split('.')[0] if str(s).startswith('ENS') else str(s)
def reference(build):
    result={}
    for kind in ['ncbiRefSeq','ensGene']:
        p=E/'references'/f'{build}_{kind}.txt.gz'
        if not p.exists():continue
        d=pd.read_csv(p,sep='\t',names=COLS,dtype={'symbol':str,'chrom':str})
        d['chrom']=d.chrom.str.removeprefix('chr');d=d[d.chrom.str.match(r'^(?:[0-9]+|[A-F][1-9]|X|Y)$')].copy()
        d['tss']=np.where(d.strand.eq('+'),d.txStart,d.txEnd-1);d['symbol']=d.symbol.map(stripver)
        groups={g:z[['chrom','tss','name','strand']].drop_duplicates(['chrom','tss']) for g,z in d.groupby('symbol') if z.chrom.nunique()==1}
        result[kind]=groups
    return result
def mapping(short):
    eligible=pd.read_csv(P/'tables/gene_analysis_eligibility.tsv',sep='\t');bg=set(eligible.loc[eligible.joint_eligible,'human_symbol'])
    d=pd.read_csv(E/'references'/f'{short}_human_orthology.tsv',sep='\t',names=['human_ensembl','human_symbol','native_ensembl','native_symbol','orthology_type'],keep_default_na=False)
    d=d[d.orthology_type.eq('ortholog_one2one')&d.human_symbol.isin(bg)].drop_duplicates()
    d=d[~d.human_symbol.duplicated(False)&~d.native_ensembl.duplicated(False)]
    return d.sort_values('human_symbol').reset_index(drop=True)
def attach_axis(q,v):
    keys={}
    for col in ['feature_name','original_feature_id']:
        if col in v:
            for i,k in enumerate(v[col].astype(str)):keys.setdefault(stripver(k),set()).add(i)
    for i,k in enumerate(v.index.astype(str)):keys.setdefault(stripver(k),set()).add(i)
    rows=[]
    for r in q.to_dict('records'):
        for source,key in [('ensembl',r['native_ensembl']),('symbol',r['native_symbol'])]:
            hit=keys.get(key,set()) if key else set()
            if len(hit)==1:r.update(rna_axis=int(next(iter(hit))),rna_match=source);rows.append(r);break
    d=pd.DataFrame(rows);d=d[~d.rna_axis.duplicated(False)].reset_index(drop=True);assert len(d)>1000
    return d
def projection(av,q,refs):
    raw=av['interval'] if 'interval' in av else av['feature_name'];a=raw.astype(str).str.extract(r'^(.+?)(?::|_)(\d+)[-_](\d+)$')
    assert a.notna().all().all();chrom=a[0].str.removeprefix('chr').to_numpy();start=a[1].astype(np.int64).to_numpy();end=a[2].astype(np.int64).to_numpy()
    lookup={}
    for c in np.unique(chrom):
        ix=np.flatnonzero(chrom==c);ix=ix[np.argsort(start[ix])];lookup[c]=(ix,start[ix],end[ix],int((end[ix]-start[ix]).max()))
    pi=[];gi=[];rows=[];detail=[]
    for j,r in enumerate(q.to_dict('records')):
        source='';ts=None
        for kind,key in [('ncbiRefSeq',r['native_symbol']),('ensGene',r['native_ensembl'])]:
            if key and key in refs.get(kind,{}):ts=refs[kind][key];source=kind;break
        hits=set()
        if ts is not None:
            for x in ts.itertuples():
                lo=max(0,int(x.tss)-2000);hi=int(x.tss)+2001
                detail.append(dict(human_symbol=r['human_symbol'],native_symbol=r['native_symbol'],native_ensembl=r['native_ensembl'],chrom=x.chrom,tss=int(x.tss),start=lo,end=hi,reference_source=source))
                if x.chrom not in lookup:continue
                ix,ss,ee,mw=lookup[x.chrom];aa=np.searchsorted(ss,lo-mw,side='right');bb=np.searchsorted(ss,hi,side='left')
                hits.update(ix[aa:bb][ee[aa:bb]>lo].tolist())
        pi.extend(sorted(hits));gi.extend([j]*len(hits));rows.append(dict(human_symbol=r['human_symbol'],n_tss=0 if ts is None else len(ts),n_peaks=len(hits),reference_source=source))
    proj=sparse.csr_matrix((np.ones(len(pi)),(pi,gi)),shape=(len(av),len(q)))
    return proj,pd.DataFrame(rows),pd.DataFrame(detail)
def run_one(rec,prep=False):
    started=time.time();did=rec['dataset_id'];out=O/'profiles'/f'{did}.parquet';log=O/'logs'/f'{did}.json'
    if not prep and out.exists() and log.exists():
        prior=json.loads(log.read_text());assert prior['profile_sha256']==sha(out);return prior
    short,build=SPEC[rec['species']];refs=reference(build);q=mapping(short)
    cells=pd.read_parquet(R/rec['cell_table']);labels=cells.display_cell_type.astype(str).map(LABEL).fillna('Other')
    types=[t for t in TYPES if int((labels.eq(t)&cells.label_eligible.astype(bool)).sum())>=50]
    if short=='macaque':types=[t for t in types if t in ['Astrocyte','OPC']]
    assert len(types)==(2 if short=='macaque' else 3)
    mask=cells.label_eligible.astype(bool)&labels.isin(types);chosen=cells[mask];labs=labels[mask].to_numpy();rows=chosen.source_row.to_numpy(np.int64)
    with h5py.File(R/rec['matrix_path'],'r') as f:
        rr._check_source(f,rec,cells);rv=read_elem(f['mod/rna/var']);av=read_elem(f['mod/atac/var']);q=attach_axis(q,rv)
        proj,win,detail=projection(av,q,refs)
        summary=dict(dataset_id=did,analysis_id=rec['analysis_id'],species=rec['species'],study_id=rec['study_id'],build=build,
           paired_cells_retained=len(cells),analysis_cells=len(chosen),types={t:int((labs==t).sum()) for t in types},mapped_genes=len(q),genes_with_tss=int(win.n_tss.gt(0).sum()),genes_with_peaks=int(win.n_peaks.gt(0).sum()),reference_sources=win.reference_source.value_counts().to_dict())
        print(json.dumps(summary),flush=True)
        if prep:return summary
        q.to_csv(O/'windows'/f'{did}_ortholog_axis.tsv',sep='\t',index=False);win.to_csv(O/'windows'/f'{did}_coverage.tsv',sep='\t',index=False);detail.to_csv(O/'windows'/f'{did}_tss.tsv.gz',sep='\t',index=False)
        ng=len(q);nt=len(types);rs=np.zeros((nt,ng));ats=rs.copy();rl=rs.copy();al=rs.copy();rd=rs.copy();ad=rs.copy();nn=np.zeros(nt,int)
        rx=sparse_dataset(f['mod/rna/layers/counts']);ax=sparse_dataset(f['mod/atac/layers/counts']);gi=q.rna_axis.to_numpy();CHUNK=256
        for aa in range(0,len(rows),CHUNK):
            row=rows[aa:aa+CHUNK];lab=labs[aa:aa+CHUNK];xr=rx[row,:].tocsr().astype(float);xa=ax[row,:].tocsr().astype(float)
            rt=np.asarray(xr.sum(axis=1)).ravel();at=np.asarray(xa.sum(axis=1)).ravel()
            assert np.allclose(rt,chosen.qc_rna_total_counts.iloc[aa:aa+CHUNK]);assert np.allclose(at,chosen.qc_atac_total_peak_counts.iloc[aa:aa+CHUNK])
            xr=xr[:,gi];xa=(xa@proj).tocsr();nr=(sparse.diags(1e4/np.maximum(rt,1))@xr).tocsr();na=(sparse.diags(1e4/np.maximum(at,1))@xa).tocsr();nr.data=np.log1p(nr.data);na.data=np.log1p(na.data)
            for i,t in enumerate(types):
                ix=np.flatnonzero(lab==t);nn[i]+=len(ix)
                for dest,x in [(rs,xr),(ats,xa),(rl,nr),(al,na)]:dest[i]+=np.asarray(x[ix].sum(axis=0)).ravel()
                rd[i]+=np.asarray((xr[ix]>0).sum(axis=0)).ravel();ad[i]+=np.asarray((xa[ix]>0).sum(axis=0)).ravel()
        frames=[]
        for i,t in enumerate(types):
            z=q.copy();z['dataset_id']=did;z['study_id']=rec['study_id'];z['species']=rec['species'];z['cell_type']=t;z['n_cells']=nn[i]
            z['rna_sum']=rs[i];z['atac_sum']=ats[i];z['rna_mean_log1p']=rl[i]/nn[i];z['atac_mean_log1p']=al[i]/nn[i];z['rna_detected_fraction']=rd[i]/nn[i];z['atac_detected_fraction']=ad[i]/nn[i]
            z['n_tss']=win.n_tss.to_numpy();z['n_peaks']=win.n_peaks.to_numpy();z['reference_source']=win.reference_source.to_numpy()
            z.loc[z.n_peaks.eq(0),['atac_sum','atac_mean_log1p','atac_detected_fraction']]=np.nan;frames.append(z)
        pd.concat(frames,ignore_index=True).to_parquet(out,index=False)
    summary.update(seconds=round(time.time()-started,1),profile_sha256=sha(out),source_matrix=rec['matrix_path'],source_sha256=rec['source_sha256'],cell_table_sha256=sha(R/rec['cell_table']))
    log.write_text(json.dumps(summary,indent=2));print('COMPLETE '+json.dumps(summary),flush=True);return summary
def main():
    catalog=pd.read_parquet(R/'catalog/datasets.parquet');plan=pd.read_csv(E/'proposed_six_species_libraries.tsv',sep='\t')
    new=plan[plan.analysis_role.eq('five_species_core_extension')|plan.analysis_id.str.contains('GSM7503706_|GSM7503711_',regex=True)].copy()
    selected=catalog[catalog.dataset_id.isin(new.dataset_id)].copy();assert len(selected)==8
    new.to_csv(O/'selected_new_libraries.tsv',sep='\t',index=False)
    config=dict(seed=20261102,selection='All six complete rat/cat/cow cortical libraries; macaque GSM7503706 (pcd87) and GSM7503711 (pcd155 R1), chosen before molecular results',
        program_source='Frozen human/mouse 268 joint genes; 951 RNA genes; 6492 common eligible background',
        orthology='Ensembl BioMart ortholog_one2one; unique human symbols and target gene IDs; RNA axis match by version-stripped Ensembl IDs then exact target symbol',
        atac='Union of native RefSeq TSS +/-2kb on canonical chromosomes; Ensembl native-build gene IDs as fallback; peaks counted once per gene; no-peak genes missing',
        normalization='whole-modality total per cell -> 10000 -> log1p -> class mean; current labels; >=50 cells per class',
        minimum_libraries_per_species=1,workers=3,macaque_classes=['Astrocyte','OPC'])
    (O/'quantification_config.json').write_text(json.dumps(config,indent=2))
    done=[];errors=[];prep='--prepare' in sys.argv
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(run_one,r,prep):r['dataset_id'] for r in selected.to_dict('records')}
        for job in as_completed(jobs):
            try:done.append(job.result())
            except Exception as e:errors.append(dict(dataset_id=jobs[job],error=str(e),traceback=traceback.format_exc()));print(errors[-1],flush=True)
    (O/('preparation_summary.json' if prep else 'quantification_summary.json')).write_text(json.dumps(dict(completed=done,errors=errors),indent=2))
    if errors:raise RuntimeError('Library failures: '+str(len(errors)))
if __name__=='__main__':main()
