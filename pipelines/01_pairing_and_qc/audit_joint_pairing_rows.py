"""Compare archived joint feature-barcode matrices with released source-QC count layers.

Run on the data server with a TSV listing the selected libraries. One JSON record
per library records the number of matching rows and an ordered digest of their hashes.
"""
import argparse
import gzip
import hashlib
import json
import os
import traceback
from pathlib import Path

from filelock import FileLock, Timeout
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits


def array(node):
    if isinstance(node, h5py.Group):
        labels = array(node['categories'])
        codes = node['codes'][:]
        assert np.all(codes >= 0)
        return labels[codes]
    return node.asstr()[:] if node.dtype.kind in 'OS' else node[:]


def resolve(root, name):
    path = Path(name)
    if path.is_file():
        return path
    candidate = root / path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f'Cannot resolve source file {name!r} below {root}')


def source_matrices(root, row):
    path = Path(row.source)
    if row.format == '10x H5':
        with h5py.File(path) as f:
            mat = f['matrix']
            nfeatures, nbarcodes = mat['shape'][:]
            # A feature x barcode CSC has the same sparse buffers as its CSR transpose.
            counts = sparse.csr_matrix((mat['data'][:],mat['indices'][:],mat['indptr'][:]),
                                       shape=(nbarcodes,nfeatures))
            return counts, array(mat['barcodes']), array(mat['features/id']), array(mat['features/feature_type'])
    ev = json.loads(Path(row.ev).read_text())
    files = [resolve(root,x['path']) for x in ev.get('source_files',[])+ev.get('supporting_files',[])]
    for kind in ['feature_paths','barcode_paths']:
        files += [resolve(root,x) for x in ev.get('resolved_paths',{}).get(kind,[])]
    def sidecar(keyword):
        choices = [x for x in files if keyword in x.name.lower() and x.is_file()]
        if not choices:
            choices = [path.with_name(path.name.replace('matrix.mtx', keyword + '.tsv'))]
        choices = list(dict.fromkeys(choices))
        assert len(choices)==1 and choices[0].is_file(),(keyword,choices)
        return pd.read_csv(choices[0], sep='\t',header=None,dtype=str,keep_default_na=False)
    ft = sidecar('features')
    bc = sidecar('barcodes').iloc[:,0].to_numpy()
    with (gzip.open(path,'rb') if path.suffix=='.gz' else path.open('rb')) as f:
        counts = mmread(f).T.tocsr()
    assert counts.shape==(len(bc),len(ft))
    return counts, bc, ft[0].to_numpy(), ft[2].to_numpy()


def row_hashes(matrix):
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    ix = matrix.indices.astype('<i4',copy=False)
    x = matrix.data.astype('<f8',copy=False)
    return [hashlib.sha256(ix[a:b].tobytes()+x[a:b].tobytes()).digest()
            for a,b in zip(matrix.indptr,matrix.indptr[1:])]


def compare(root, row, digest_dir=None):
    counts,barcodes,ids,types = source_matrices(root,row)
    source_axis = pd.Index(barcodes)
    assert source_axis.is_unique
    result={}
    hashes={}
    source_positions=None
    with h5py.File(root/row.matrix_path) as f:
        obs=f['obs']
        cell_ids=array(obs[obs.attrs['_index']])
        assert len(cell_ids)==row.cells_before and len(set(cell_ids))==len(cell_ids)
        for mod,category in [('rna','Gene Expression'),('atac','Peaks')]:
            group=f['mod/'+mod]
            modobs=group['obs']
            assert np.array_equal(array(modobs[modobs.attrs['_index']]),cell_ids)
            original=array(obs[mod+'_original_barcode'])
            original_idx=source_axis.get_indexer(original)
            assert np.all(original_idx>=0) and len(np.unique(original_idx))==len(original_idx)
            positions=np.flatnonzero(types==category)
            var=group['var']
            # Verify identifiers in release column order before comparing count rows.
            fid=array(var['feature_id'])
            assert np.array_equal(ids[positions],fid),(mod,'feature identity',ids[positions][:3],fid[:3])
            current=group['layers/counts']
            assert current.attrs['encoding-type']=='csr_matrix'
            assert tuple(current.attrs['shape'])==(len(cell_ids),len(positions))
            ref=counts[original_idx][:,positions].tocsr()
            ptr=current['indptr'][:]
            source_roll=hashlib.sha256()
            current_roll=hashlib.sha256()
            mismatches=0
            for start in range(0,len(original_idx),256):
                end=min(len(original_idx),start+256)
                lo,hi=ptr[start],ptr[end]
                dest=sparse.csr_matrix((current['data'][lo:hi],current['indices'][lo:hi],
                                        ptr[start:end+1]-lo),shape=(end-start,len(positions)))
                h1=row_hashes(ref[start:end])
                h2=row_hashes(dest)
                mismatches+=sum(a!=b for a,b in zip(h1,h2))
                source_roll.update(b''.join(h1))
                current_roll.update(b''.join(h2))
                if digest_dir:
                    for label, values in [('source',h1),('release',h2)]:
                        hashes.setdefault(f'{mod}_{label}_sha256',[]).extend(h.hex() for h in values)
            result.update({mod+'_rows':len(original_idx),mod+'_mismatches':mismatches,
                           mod+'_source_digest':source_roll.hexdigest(),mod+'_release_digest':current_roll.hexdigest()})
            if mod=='rna':
                rna_idx=original_idx
                source_positions=original_idx
            else:
                assert np.array_equal(rna_idx,original_idx)
        if digest_dir:
            digest_dir.mkdir(parents=True,exist_ok=True)
            rows=pd.DataFrame({'library_accession':row.library_accession,'release_row_0based':np.arange(len(cell_ids)),
                               'source_barcode_column_0based':source_positions,'source_barcode':barcodes[source_positions],
                               'release_cell_id':cell_ids,**hashes})
            rows.to_csv(digest_dir/(row.library_accession+'_rows.tsv'),sep='\t',index=False)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('selected',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--root',type=Path,default=Path(os.environ.get('SCMORA_RESOURCE_ROOT', '.')))
    p.add_argument('--row-digest-dir',type=Path,help='Optional directory for individual cell-level source/release SHA-256 values.')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for row in pd.read_csv(args.selected,sep='\t').itertuples(index=False):
        out=args.output/(row.library_accession+'.json')
        if out.exists():continue
        try:
            lock = FileLock(str(out.with_suffix('.lock')), timeout=0)
            with lock:
                if out.exists():continue
                record=row._asdict()
                try:
                    with threadpool_limits(limits=1):
                        record.update(compare(args.root,row,args.row_digest_dir))
                    record['status']='passed' if record['rna_mismatches']==record['atac_mismatches']==0 else 'mismatch'
                except Exception:
                    record.update(status='not_evaluated',diagnostic=traceback.format_exc())
                tmp=out.with_suffix('.tmp')
                tmp.write_text(json.dumps(record,indent=2))
                tmp.replace(out)
        except Timeout:
            continue


if __name__=='__main__':
    main()
