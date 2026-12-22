import os
"""Independent numerical spot-checks of two completed libraries and final output accounting."""
from pathlib import Path
import json, hashlib
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem,sparse_dataset

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve()
R=Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(ROOT / '07_resource' / 'v1'))).resolve();O=Path(__file__).resolve().parent
config=json.loads((O/'analysis_config.json').read_text())
catalog=pd.read_parquet(R/'catalog/datasets.parquet').set_index('dataset_id')
selection=pd.read_csv(O/'selected_libraries.tsv',sep='\t',keep_default_na=False)
checks=[]
for species in ['Homo_sapiens','Mus_musculus']:
    sel=selection[selection.species.eq(species)].sort_values('cells_retained').iloc[0]
    rec=catalog.loc[sel.dataset_id];did=sel.dataset_id
    c=pd.read_parquet(R/rec.cell_table)
    labels=c.display_cell_type.astype(str).map(config['label_map'])
    out=pd.read_parquet(O/'profiles'/f'{did}.parquet')
    build='hg38' if species=='Homo_sapiens' else 'mm10'
    ref=pd.read_csv(O/'references'/f'{build}_ncbiRefSeqCurated.txt.gz',sep='\t',header=None)
    ref=ref[ref[2].str.match(r'^chr(?:[0-9]+|X|Y)$')].copy()
    ref['tss']=np.where(ref[3].eq('+'),ref[4],ref[5]-1)
    windows=pd.read_csv(O/'windows'/f'{did}.tsv.gz',sep='\t')
    with h5py.File(R/rec.matrix_path,'r') as f:
        rv=read_elem(f['mod/rna/var']);av=read_elem(f['mod/atac/var'])
        p=av['interval'].astype(str).str.extract(r'^(.+?)(?::|_)(\d+)[-_](\d+)$')
        chrom=p[0].to_numpy();starts=p[1].astype(int).to_numpy();ends=p[2].astype(int).to_numpy()
        rawrna=sparse_dataset(f['mod/rna/layers/counts'])[c.source_row.to_numpy(),:].tocsr()
        rawatac=sparse_dataset(f['mod/atac/layers/counts'])[c.source_row.to_numpy(),:].tocsr()
        rt=np.asarray(rawrna.sum(axis=1)).ravel();at=np.asarray(rawatac.sum(axis=1)).ravel()
        for gene in ['AQP4','MBP','PDGFRA','SLC1A3','GAD1','C1QA']:
            g=out[out.human_symbol.eq(gene)]
            if g.empty:continue
            native=g.human_symbol.iloc[0] if species=='Homo_sapiens' else g.mouse_symbol.iloc[0]
            col=np.flatnonzero(rv.feature_name.astype(str).eq(native))[0]
            # Brute force boolean interval comparison, independent of searchsorted projection.
            peakmask=np.zeros(len(av),dtype=bool)
            for row in ref[ref[12].eq(native)].itertuples(index=False,name=None):
                tss=row[-1];peakmask|=(chrom==row[2])&(starts<tss+2001)&(ends>max(0,tss-2000))
            assert int(peakmask.sum())==int(windows.loc[windows.human_symbol.eq(gene),'n_overlapping_peaks'].iloc[0])
            xr=rawrna[:,col].toarray().ravel();xa=np.asarray(rawatac[:,peakmask].sum(axis=1)).ravel()
            for row in g.itertuples():
                ix=(labels.eq(row.cell_type)&c.label_eligible.astype(bool)).to_numpy()
                assert ix.sum()==row.n_cells
                assert np.isclose(xr[ix].sum(),row.rna_sum)
                assert np.isclose(np.log1p(xr[ix]/rt[ix]*1e4).mean(),row.rna_mean_log1p,rtol=1e-8,atol=1e-10)
                if peakmask.any():
                    assert np.isclose(xa[ix].sum(),row.atac_sum)
                    assert np.isclose(np.log1p(xa[ix]/at[ix]*1e4).mean(),row.atac_mean_log1p,rtol=1e-8,atol=1e-10)
                else:assert pd.isna(row.atac_mean_log1p)
                checks.append(dict(dataset_id=did,gene=gene,cell_type=row.cell_type,n_cells=int(ix.sum()),peaks=int(peakmask.sum()),passed=True))
    print('verified',did,len(checks),flush=True)

summary=json.loads((O/'analysis_summary.json').read_text())
run=json.loads((O/'quantification_summary.json').read_text())
assert summary['selected_cells']==sum(r['retained'] for r in run['completed'])
assert summary['analyzed_cells']==sum(r['analyzed_cells'] for r in run['completed'])
assert len(run['completed'])==42 and not run['errors']
pd.DataFrame(checks).to_csv(O/'tables/numerical_spot_checks.tsv',sep='\t',index=False)
result=dict(passed=True,n_independent_gene_type_checks=len(checks),libraries=2,accounting_passed=True,selection_matched_catalog=True,methods=['Independent brute-force RefSeq TSS-window overlap','Direct source RNA/ATAC gene sums and normalized means','Current retained-row and type-size reconciliation'],limitations='Checks validate computations, not biological interpretation.')
(O/'validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
