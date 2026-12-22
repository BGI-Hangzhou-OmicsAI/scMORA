"""One ATAC-to-RNA training example using paired NumPy arrays and ridge regression."""
from pathlib import Path
import argparse,json,time,importlib.metadata as packages
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from load_example import load_counts,split_rows,transform_atac,predict_atac

SEED=20261007


def normalize_rna(x):
    x=x.astype(np.float32)
    y=(sparse.diags(1e4/np.maximum(np.asarray(x.sum(axis=1)).ravel(),1))@x).tocsr()
    y.data=np.log1p(y.data)
    return y


def run(data,output):
    started=time.perf_counter();data,output=Path(data),Path(output);output.mkdir(parents=True,exist_ok=True)
    arrays=output/'arrays';arrays.mkdir(exist_ok=True)
    x=load_counts(data,'atac').astype(np.float32);y=normalize_rna(load_counts(data,'rna'));ix=split_rows(data)
    obs=pd.read_csv(data/'cells.tsv.gz',sep='\t',keep_default_na=False)
    assert x.shape[0]==y.shape[0]==len(obs)
    train=x[ix['train']];detect=np.asarray((train>0).sum(axis=0)).ravel()
    min_detect=max(3,int(train.shape[0]*.005))
    candidates=np.flatnonzero(detect>=min_detect)
    peak_cols=candidates[np.argsort(detect[candidates],kind='stable')[-min(10000,len(candidates)):]]
    yt=y[ix['train']];variance=np.asarray(yt.power(2).mean(axis=0)-np.square(yt.mean(axis=0))).ravel()
    positive=int((variance>0).sum());assert positive>0 and len(peak_cols)>1
    gene_cols=np.argsort(variance,kind='stable')[-min(1000,positive):]
    idf=np.log1p(train.shape[0]/np.maximum(detect[peak_cols],1))
    def tfidf(z):
        z=z[:,peak_cols].copy().tocsr();z.data[:]=1
        z=(sparse.diags(1/np.maximum(np.asarray(z.sum(axis=1)).ravel(),1))@z).multiply(idf).tocsr()
        z.data=np.log1p(z.data*1e4)
        return z
    ncomp=min(32,len(peak_cols)-1,len(ix['train'])-1)
    svd=TruncatedSVD(n_components=ncomp,random_state=SEED)
    embedding={'train':svd.fit_transform(tfidf(x[ix['train']]))}
    for s in ['validation','test']:embedding[s]=svd.transform(tfidf(x[ix[s]]))
    targets={s:y[rows][:,gene_cols].toarray() for s,rows in ix.items()}
    # Select the penalty using validation cells; test targets are not used for tuning.
    tuning=[];models={}
    for alpha in [1.0,10.0,100.0,1000.0]:
        candidate=Ridge(alpha=alpha).fit(embedding['train'],targets['train']);models[alpha]=candidate
        tuning.append({'alpha':alpha,'validation_mse':float(mean_squared_error(targets['validation'],candidate.predict(embedding['validation'])))})
    best=min(tuning,key=lambda row:row['validation_mse'])['alpha'];model=models[best]
    pred=model.predict(embedding['test']);valpred=model.predict(embedding['validation'])
    fitted=dict(peak_columns=peak_cols,gene_columns=gene_cols,idf=idf,svd_components=svd.components_,coef=model.coef_,intercept=model.intercept_,training_gene_mean=targets['train'].mean(axis=0),training_gene_std=targets['train'].std(axis=0),training_gene_variance=variance[gene_cols])
    np.savez_compressed(output/'model.npz',**fitted)
    replay=predict_atac(x[ix['test']],fitted)
    assert np.allclose(replay,pred,rtol=1e-10,atol=1e-10)
    for s in ix:
        np.save(arrays/f'X_{s}.npy',embedding[s],allow_pickle=False)
        np.save(arrays/f'Y_{s}.npy',targets[s],allow_pickle=False)
        np.save(arrays/f'{s}_cell_ids.npy',obs.cell_id.to_numpy(dtype=str)[ix[s]],allow_pickle=False)
    np.save(output/'predicted_rna.npy',pred,allow_pickle=False)
    np.save(output/'observed_rna.npy',targets['test'],allow_pickle=False)
    display_fields = ['cell_id', 'source_row', 'demo_cell_split', 'cell_type_major', 'annotation_status']
    obs.iloc[ix['test']][display_fields].to_csv(output/'test_cells.tsv',sep='\t',index=False)
    features=pd.read_csv(data/'rna_features.tsv.gz',sep='\t',keep_default_na=False)
    genes=features.iloc[gene_cols].copy();genes.insert(0,'target_column',np.arange(len(genes)));genes['source_feature_column']=gene_cols
    genes['training_variance']=variance[gene_cols];genes['training_mean']=targets['train'].mean(axis=0)
    corr=[]
    for j in range(len(genes)):
        a,b=targets['test'][:,j],pred[:,j]
        corr.append(float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else np.nan)
    cell_corr=[]
    for a,b in zip(targets['test'],pred):
        cell_corr.append(float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else np.nan)
    genes['test_pearson']=corr;genes.to_csv(output/'target_genes.tsv',sep='\t',index=False)
    pd.read_csv(data/'atac_features.tsv.gz',sep='\t',keep_default_na=False).iloc[peak_cols].assign(source_feature_column=peak_cols).to_csv(output/'input_peaks.tsv.gz',sep='\t',index=False)
    config={'task':'ATAC-to-RNA usage example','dataset_id':json.loads((data/'metadata.json').read_text())['dataset_id'],
        'seed':SEED,'peak_selection':'training detection count; top 10000 eligible peaks, stable sort','minimum_training_peak_detection':min_detect,
        'target_selection':'top 1000 training log-normalized RNA variances, stable sort','rna_normalization':'log1p(10000 * counts / full RNA library total)',
        'atac_transform':'binary selected peaks; row-frequency normalization; log1p(TF * training IDF * 10000)','idf':'log1p(n_train / training_peak_detection)',
        'svd_components':ncomp,'ridge_alpha':best,'alpha_origin':'selected on the same fixed validation cells from [1, 10, 100, 1000]', 'validation_grid':tuning, 'atac_feature_space':'hg38_cPeaks_projected', 'full_atac_axis':int(x.shape[1]),
        'split_scope':'fixed within-library cells','cell_labels_used_by_model':False,'preprocessing_fit_population':'train only',
        'display_gene_rule':'20 highest training-variance targets; no test-performance selection',
        'display_cell_rule':'all test cells, ordered by current major identity then cell_id',
        'versions':{p:packages.version(p) for p in ['numpy','scipy','pandas','scikit-learn']}}
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    finite=np.isfinite(corr)
    result={'dataset_id':config['dataset_id'],'n_cells':{s:len(ix[s]) for s in ix},'input_peaks':len(peak_cols),'target_genes':len(gene_cols),'svd_components':ncomp,
        'selected_alpha':best,'validation_grid':tuning,'train_mean_baseline_test_mse':float(mean_squared_error(targets['test'],np.broadcast_to(targets['train'].mean(axis=0),targets['test'].shape))), 'test_mse':float(mean_squared_error(targets['test'],pred)),'validation_mse':float(mean_squared_error(targets['validation'],valpred)),
        'median_gene_pearson':float(np.nanmedian(corr)),'genes_with_finite_test_correlation':int(finite.sum()),
        'median_cell_pearson':float(np.nanmedian(cell_corr)),'cells_with_finite_test_correlation':int(np.isfinite(cell_corr).sum()),
        'predicted_values_finite':bool(np.isfinite(pred).all()),'saved_model_prediction_replay':True,
        'elapsed_seconds':time.perf_counter()-started,'interpretation':'One-library example of loading paired data, fitting a standard model and exporting predictions.'}
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    root=Path(__file__).resolve().parent;p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=root/'data');p.add_argument('--output',type=Path,default=root/'output')
    a=p.parse_args();run(a.data,a.output)
