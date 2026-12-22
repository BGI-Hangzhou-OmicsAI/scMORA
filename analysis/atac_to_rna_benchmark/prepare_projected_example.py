"""Export the released hg38 cPeaks matrix on the frozen benchmark cell axis."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
import pandas as pd
from scipy import sparse

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def run(multiome_root,native_example,root):
    multiome_root,native_example,root=map(Path,(multiome_root,native_example,root))
    package=multiome_root/'07_resource/scmora_human_cpeaks_hg38_20261203'
    folder=package/'libraries/SCMORA-L000523'
    pmeta=json.loads((folder/'metadata.json').read_text())
    matrix=folder/'SCMORA-L000523.atac.cpeaks.projected.npz'
    mapping=folder/'SCMORA-L000523.atac.peak_to_cpeaks.parquet'
    for p in [matrix,mapping]:assert sha(p)==pmeta['files'][p.name]
    row_file=multiome_root/'07_resource'/pmeta['native_package']/'libraries/SCMORA-L000523'/pmeta['row_index_file']
    assert sha(row_file)==pmeta['row_index_sha256']
    rows=pd.read_parquet(row_file).sort_values('row_index')
    ids=np.load(native_example/'data/cell_ids.npy',allow_pickle=False)
    obs=pd.read_csv(native_example/'data/cells.tsv.gz',sep='\t')
    assert rows.row_index.tolist()==list(range(1105))
    assert np.array_equal(rows.cell_id.to_numpy(),ids)
    assert np.array_equal(rows.source_row.to_numpy(),obs.source_row.to_numpy())
    x=sparse.load_npz(matrix).tocsr();x.sort_indices()
    assert x.shape==(1105,1657194) and x.nnz==2963963 and int(x.sum())==6093757
    # Independently rebuild the released projection from the native counts and map.
    from load_example import load_counts
    native=load_counts(native_example/'data','atac')
    edges=pd.read_parquet(mapping).dropna(subset=['cpeak_column_index'])
    row=edges.source_column_index.to_numpy(dtype=np.int64)
    col=edges.cpeak_column_index.to_numpy(dtype=np.int64)
    assignment=sparse.csr_matrix((np.ones(len(edges),dtype=np.int64),(row,col)),shape=(75643,1657194))
    rebuilt=(native@assignment).tocsr();rebuilt.sort_indices()
    assert rebuilt.shape==x.shape and (rebuilt!=x).nnz==0
    ref_path=package/pmeta['target_features']
    reference=pd.read_parquet(ref_path).sort_values('column_index')
    assert reference.column_index.tolist()==list(range(x.shape[1]))
    feature=pd.DataFrame({'feature_index':reference.ID,'feature_id':reference.ID,'feature_name':reference.ID,
        'genome':'GRCh38','interval':reference.chr_hg38.astype(str)+':'+reference.start_hg38.astype(str)+'-'+reference.end_hg38.astype(str),
        'reference_column_index':reference.column_index})
    data=root/'data';shutil.copytree(native_example/'data',data,dirs_exist_ok=True)
    for name,a in [('data',x.data),('indices',x.indices),('indptr',x.indptr),('shape',np.asarray(x.shape,dtype=np.int64))]:
        np.save(data/'atac'/f'{name}.npy',a,allow_pickle=False)
    feature.to_csv(data/'atac_features.tsv.gz',sep='\t',index=False)
    meta=json.loads((data/'metadata.json').read_text())
    meta['atac_feature_space']='hg38_cPeaks_projected'
    meta['library_accession']='SCMORA-L000523'
    meta['matrices']['atac']={'cells':1105,'features':x.shape[1],'nonzero_values':x.nnz,'total_counts':int(x.sum()),'dtype':str(x.dtype)}
    meta['projection']={'package':package.name,'matrix_file':matrix.name,'matrix_sha256':sha(matrix),
        'mapping_file':mapping.name,'mapping_sha256':sha(mapping),'reference_features_sha256':sha(ref_path),
        'reference_archive_sha256':pmeta['reference_archive_sha256'],'row_index_sha256':sha(row_file),
        'native_features':75643,'structurally_covered_cpeaks':int(len(np.unique(col))),
        'nonzero_cpeaks':int(len(np.unique(x.indices))),'full_reference_axis_retained':True,
        'independent_native_counts_times_mapping_exact_match':True}
    meta['export_checks']['native_cells_and_splits_unchanged']=True
    meta['export_checks']['rna_counts_and_features_unchanged']=True
    (data/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    sources=root/'sources';shutil.copytree(native_example/'sources',sources,dirs_exist_ok=True)
    for name in ['config.json','metrics.json','model.npz']:
        shutil.copy2(native_example/'output'/name,sources/('native_'+name))
    snapshot=sources/'native_snapshot'
    (snapshot/'data/atac').mkdir(parents=True,exist_ok=True);(snapshot/'output').mkdir(exist_ok=True)
    shutil.copy2(native_example/'data/checksums.json',snapshot/'data/checksums.json')
    shutil.copy2(native_example/'data/atac/shape.npy',snapshot/'data/atac/shape.npy')
    for name in ['config.json','metrics.json','model.npz','observed_rna.npy','predicted_rna.npy']:
        shutil.copy2(native_example/'output'/name,snapshot/'output'/name)
    shutil.copy2(folder/'metadata.json',sources/'projection_metadata.json')
    shutil.copy2(mapping,sources/mapping.name)
    checksums={str(p.relative_to(data)):sha(p) for p in sorted(data.rglob('*')) if p.is_file() and p.name!='checksums.json'}
    (data/'checksums.json').write_text(json.dumps(checksums,indent=2)+'\n')
    report={'passed':True,'projection_matches_released_sha256':True,'independent_projection_exact':True,
        'rna_and_cell_axes_unchanged':True,'shape':list(x.shape),'nonzero_cpeaks':int(len(np.unique(x.indices)))}
    (root/'validation').mkdir(exist_ok=True)
    (root/'validation/projection_input.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--multiome-root',type=Path,required=True);p.add_argument('--native-example',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True);a=p.parse_args();run(a.multiome_root,a.native_example,a.root)
