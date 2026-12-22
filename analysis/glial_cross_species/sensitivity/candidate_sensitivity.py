import os
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import h5py
from anndata.io import read_elem,sparse_dataset

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve()
R=Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(ROOT / '07_resource' / 'v1'))).resolve();O=Path(__file__).resolve().parent
T=O/'tables';TYPES=['Astrocyte','Oligodendrocyte','OPC']
METHODS={'all_TSS_2kb':('all',2000),'all_TSS_1kb':('all',1000),'longest_transcript_TSS_2kb':('longest',2000),'longest_transcript_TSS_1kb':('longest',1000)}

def one(rec,candidates):
    did=rec['dataset_id'];p=pd.read_parquet(O/'profiles'/f'{did}.parquet')
    if not set(TYPES).issubset(set(p.cell_type)):return []
    genes=candidates+['AQP4','MBP','PDGFRA']
    p=p[p.human_symbol.isin(genes)&p.cell_type.isin(TYPES)].copy()
    cells=pd.read_parquet(R/rec['cell_table']);labels=cells.display_cell_type.astype(str).replace({'Oligodendrocyte precursor cell':'OPC'})
    mask=cells.label_eligible.astype(bool)&labels.isin(TYPES)
    c=cells[mask];lab=labels[mask].to_numpy();total=c.qc_atac_total_peak_counts.to_numpy()
    human=rec['species']=='Homo_sapiens';build='hg38' if human else 'mm10'
    ref=pd.read_csv(O/'references'/f'{build}_ncbiRefSeqCurated.txt.gz',sep='\t',header=None)
    ref=ref[ref[2].str.match(r'^chr(?:[0-9]+|X|Y)$')].copy()
    ref['tss']=np.where(ref[3].eq('+'),ref[4],ref[5]-1);ref['span']=ref[5]-ref[4]
    records=[]
    with h5py.File(R/rec['matrix_path'],'r') as f:
        v=read_elem(f['mod/atac/var']);pk=v.interval.astype(str).str.extract(r'^(.+?)(?::|_)(\d+)[-_](\d+)$')
        chrom=pk[0].to_numpy();starts=pk[1].astype(int).to_numpy();ends=pk[2].astype(int).to_numpy()
        x=sparse_dataset(f['mod/atac/layers/counts'])[c.source_row.to_numpy(),:].tocsr()
        assert np.allclose(np.asarray(x.sum(axis=1)).ravel(),total)
        for gene in genes:
            g=p[p.human_symbol.eq(gene)]
            if g.empty:continue
            sym=gene if human else g.mouse_symbol.iloc[0]
            rg=ref[ref[12].eq(sym)]
            for method,(which,flank) in METHODS.items():
                use=rg if which=='all' else rg.sort_values(['span',1],ascending=[False,True]).head(1)
                peak=np.zeros(len(v),dtype=bool)
                for row in use.itertuples(index=False,name=None):
                    tss=row[-2];peak|=(chrom==row[2])&(starts<tss+flank+1)&(ends>max(0,tss-flank))
                a=np.asarray(x[:,peak].sum(axis=1)).ravel()
                a=np.log1p(a/total*1e4)
                for t in TYPES:
                    ix=lab==t;value=float(a[ix].mean()) if peak.any() else np.nan
                    if method=='all_TSS_2kb':assert np.isclose(value,g.loc[g.cell_type.eq(t),'atac_mean_log1p'].iloc[0],equal_nan=True,rtol=1e-8,atol=1e-10)
                    records.append(dict(dataset_id=did,study_id=rec['study_id'],species=rec['species'],human_symbol=gene,cell_type=t,method=method,atac_mean_log1p=value,n_peaks=int(peak.sum()),n_tss=len(use.drop_duplicates(['tss',2])),n_cells=int(ix.sum())))
    print('sensitivity',did,flush=True)
    return records

def main():
    cand=pd.read_csv(T/'candidate_age_sensitivity.tsv',sep='\t')
    selected=pd.read_csv(O/'selected_libraries.tsv',sep='\t')
    d=pd.read_parquet(R/'catalog/datasets.parquet');d=d[d.dataset_id.isin(selected.dataset_id)]
    records=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(one,r,cand.human_symbol.tolist()) for r in d.to_dict('records')]
        for f in as_completed(fs):records.extend(f.result())
    z=pd.DataFrame(records);z.to_csv(T/'candidate_window_sensitivity_profiles.tsv',sep='\t',index=False)
    group=z.groupby(['study_id','species','human_symbol','method','cell_type']).atac_mean_log1p.mean().reset_index()
    group.to_csv(T/'candidate_window_sensitivity_study_means.tsv',sep='\t',index=False)
    rows=[];consistency=[];rng=np.random.default_rng(20261102)
    for gene in cand.human_symbol:
        row=dict(human_symbol=gene)
        for method in METHODS:
            passed=[]
            for study,gg in group[(group.human_symbol==gene)&(group.method==method)].groupby('study_id'):
                target=cand.loc[cand.human_symbol.eq(gene),study+'_atac_preferred_type'].iloc[0]
                if gg.atac_mean_log1p.isna().any():winning='not_measured'
                else:winning=gg.loc[gg.atac_mean_log1p.idxmax(),'cell_type']
                passed.append(winning==target);row[study+'_'+method]=winning
                dd=z[(z.human_symbol==gene)&(z.method==method)&(z.study_id==study)].pivot(index='dataset_id',columns='cell_type',values='atac_mean_log1p').reindex(columns=TYPES)
                valid=dd.notna().all(axis=1);dd=dd[valid]
                n=len(dd);w=dd.idxmax(axis=1)
                if n:
                    a=dd.to_numpy();draw=rng.integers(n,size=(1000,n));boot=a[draw].mean(axis=1).argmax(axis=1)
                    frac=float(np.mean(np.array(TYPES)[boot]==target))
                else:frac=np.nan
                consistency.append(dict(human_symbol=gene,method=method,study_id=study,expected_preference=target,observed_preference=winning,libraries=n,libraries_same_preference=int(w.eq(target).sum()),fraction_same_preference=float(w.eq(target).mean()) if n else np.nan,bootstrap_preference_fraction=frac))
            row[method+'_same_pattern_all_studies']=all(passed)
        row['stable_all_window_definitions']=all(row[m+'_same_pattern_all_studies'] for m in METHODS)
        rows.append(row)
    pd.DataFrame(rows).to_csv(T/'candidate_window_sensitivity_summary.tsv',sep='\t',index=False)
    pd.DataFrame(consistency).to_csv(T/'candidate_library_consistency.tsv',sep='\t',index=False)
    summary=dict(candidate_genes=cand.human_symbol.tolist(),stable_across_all_window_definitions=[r['human_symbol'] for r in rows if r['stable_all_window_definitions']],definitions=METHODS,original_summaries_independently_reproduced=True,bootstrap_replicates=1000)
    (O/'candidate_sensitivity_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
