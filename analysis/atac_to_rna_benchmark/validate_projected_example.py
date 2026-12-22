"""Validate the cPeaks rerun and compare it with the archived native-peak run."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,tempfile,shutil
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from load_example import load_counts,split_rows,predict_atac

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def correlation(a,b):
    a=a.astype(float);b=b.astype(float);a-=a.mean(axis=0);b-=b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    return np.divide((a*b).sum(axis=0),den,out=np.full(den.shape,np.nan),where=den>0)

def run(root,native):
    root,native=Path(root),Path(native);data=root/'data';out=root/'output';v=root/'validation';v.mkdir(exist_ok=True)
    checks=json.loads((data/'checksums.json').read_text())
    for name,h in checks.items():assert sha(data/name)==h,name
    native_checks=json.loads((native/'data/checksums.json').read_text())
    for name in ['rna/data.npy','rna/indices.npy','rna/indptr.npy','rna/shape.npy','rna_features.tsv.gz','cell_ids.npy','cells.tsv.gz','train_rows.npy','validation_rows.npy','test_rows.npy']:
        assert sha(data/name)==native_checks[name],name
    x=load_counts(data,'atac');rna=load_counts(data,'rna');ix=split_rows(data)
    assert x.shape==(1105,1657194) and x.nnz==2963963 and int(x.sum())==6093757
    features=pd.read_csv(data/'atac_features.tsv.gz',sep='\t')
    assert len(features)==1657194 and features.reference_column_index.tolist()==list(range(1657194))
    assert features.feature_id.str.startswith('CPHS').all() and features.feature_id.is_unique
    pred=np.load(out/'predicted_rna.npy');y=np.load(out/'observed_rna.npy')
    assert pred.shape==y.shape==(101,1000) and np.isfinite(pred).all()
    np.testing.assert_array_equal(y,np.load(native/'output/observed_rna.npy'))
    with np.load(out/'model.npz') as model,np.load(native/'output/model.npz') as old:
        np.testing.assert_array_equal(model['gene_columns'],old['gene_columns'])
        det=np.asarray((x[ix['train']]>0).sum(axis=0)).ravel()
        eligible=np.flatnonzero(det>=4)
        expected=eligible[np.argsort(det[eligible],kind='stable')[-10000:]]
        np.testing.assert_array_equal(model['peak_columns'],expected)
        np.testing.assert_array_max_ulp(model['idf'],np.log1p(893/np.maximum(det[expected],1)),maxulp=1)
        np.testing.assert_allclose(predict_atac(x[ix['test']],model),pred,rtol=1e-10,atol=1e-10)
        mapped=pd.read_csv(out/'input_peaks.tsv.gz',sep='\t')
        assert mapped.feature_id.tolist()==features.iloc[expected].feature_id.tolist()
    cfg=json.loads((out/'config.json').read_text());met=json.loads((out/'metrics.json').read_text())
    grid=met['validation_grid'];assert met['selected_alpha']==min(grid,key=lambda r:r['validation_mse'])['alpha']
    # Recompute the complete selection grid from training and validation arrays.
    arrays=out/'arrays'
    xt=np.load(arrays/'X_train.npy');yt=np.load(arrays/'Y_train.npy')
    xv=np.load(arrays/'X_validation.npy');yv=np.load(arrays/'Y_validation.npy')
    assert xt.shape==(893,32) and xv.shape==(111,32) and yv.shape==(111,1000)
    assert [r['alpha'] for r in grid]==[1.0,10.0,100.0,1000.0]
    for entry in grid:
        candidate=Ridge(alpha=entry['alpha']).fit(xt,yt)
        mse=float(np.mean((yv-candidate.predict(xv))**2))
        np.testing.assert_allclose(mse,entry['validation_mse'],rtol=1e-12,atol=1e-12)
    assert cfg['ridge_alpha']==met['selected_alpha']
    assert cfg['preprocessing_fit_population']=='train only' and not cfg['cell_labels_used_by_model']
    subprocess.run([sys.executable,str(Path(__file__).resolve().parent/'fit_from_arrays.py'),'--arrays',str(out/'arrays'),'--output',str(out/'predicted_from_arrays.npy')],check=True)
    np.testing.assert_allclose(np.load(out/'predicted_from_arrays.npy'),pred,rtol=1e-10,atol=1e-10)
    with tempfile.TemporaryDirectory(prefix='cpeaks_atac_only_') as tmp:
        tmp=Path(tmp);shutil.copytree(data/'atac',tmp/'atac');shutil.copy2(data/'test_rows.npy',tmp/'test_rows.npy')
        subprocess.run([sys.executable,str(Path(__file__).resolve().parent/'predict_example.py'),'--data',str(tmp),'--model',str(out/'model.npz'),'--output',str(tmp/'prediction.npy')],check=True)
        np.testing.assert_allclose(np.load(tmp/'prediction.npy'),pred,rtol=1e-10,atol=1e-10)
    obs=pd.read_csv(out/'test_cells.tsv',sep='\t')
    rows=[]
    for label,folder in [('native_peaks',native),('hg38_cPeaks',root)]:
        yy=np.load(folder/'output/observed_rna.npy');pp=np.load(folder/'output/predicted_rna.npy')
        cc=correlation(yy,pp);metrics=json.loads((folder/'output/metrics.json').read_text())
        row={'feature_space':label,'all_gene_median_r':float(np.nanmedian(cc)), 'all_gene_q25_r':float(np.nanquantile(cc,.25)),
             'all_gene_q75_r':float(np.nanquantile(cc,.75)),'positive_gene_count':int((cc>0).sum()),
             'genes_r_over_0_3':int((cc>.3).sum()),'genes_r_over_0_5':int((cc>.5).sum()),
             'per_cell_median_r':float(np.nanmedian(correlation(yy.T,pp.T))),'test_mse':float(np.mean((yy-pp)**2)),
             'selected_alpha':json.loads((folder/'output/config.json').read_text())['ridge_alpha'],
             'feature_count':int(np.load(folder/'data/atac/shape.npy')[1]),'input_peaks':10000,'target_genes':1000}
        for cl,key in [('Neuron','neuron'),('Glial cell','glial')]:
            mask=obs.cell_type_major.eq(cl).to_numpy();within=correlation(yy[mask],pp[mask])
            row[key+'_median_r']=float(np.nanmedian(within));row[key+'_evaluable']=int(np.isfinite(within).sum())
        row['mse_vs_train_mean_relative_reduction']=float(1-row['test_mse']/met['train_mean_baseline_test_mse'])
        rows.append(row)
    pd.DataFrame(rows).to_csv(v/'native_vs_cpeaks.tsv',sep='\t',index=False)
    report={'passed':True,'feature_space':'hg38_cPeaks_projected','same_cells_splits_rna_targets':True,
        'full_reference_axis':1657194,'input_peaks':10000,'checksums_verified':len(checks),
        'peak_selection_and_idf_train_only_verified':True,'validation_only_alpha_selection_verified':True,
        'validation_grid_independently_recomputed':True,
        'saved_model_replay_verified':True,'direct_numpy_training_reproduced':True,'atac_only_no_rna_or_labels_verified':True,
        'comparison':rows,'claim_scope':'Single-library held-out cells; not cross-study generalization.'}
    (v/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path)
    p.add_argument('--native-example',required=True,type=Path);a=p.parse_args();run(a.root,a.native_example)
