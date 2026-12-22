import os
"""Independent source-count and statistical checks for the multispecies figure."""
from pathlib import Path
import json,hashlib,re,platform,importlib.metadata
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import h5py
from anndata.io import read_elem,sparse_dataset
from scipy.stats import spearmanr,hypergeom

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve();R=Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(ROOT / '07_resource' / 'v1'))).resolve()
E=Path(__file__).resolve().parents[1];O=Path(__file__).resolve().parent;P=E/'discovery'
T=O/'tables';TYPES=['Astrocyte','Oligodendrocyte','OPC'];LABEL={'Astrocyte':'Astrocyte','Oligodendrocyte':'Oligodendrocyte','Oligodendrocyte precursor cell':'OPC'}
COLS=['bin','name','chrom','strand','txStart','txEnd','cdsStart','cdsEnd','exonCount','exonStarts','exonEnds','score','symbol','cdsStartStat','cdsEndStat','exonFrames']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(n):return pd.read_csv(T/(n+'.tsv'),sep='\t')
def raw_check(rec):
    did=rec['dataset_id'];profile=pd.read_parquet(O/'profiles'/f'{did}.parquet');types=[t for t in TYPES if t in set(profile.cell_type)]
    genes=[g for g in ['SLC4A4','PLP1','PDGFRA','GABBR1'] if g in set(profile.human_symbol)]
    rows=profile[profile.human_symbol.isin(genes)].drop_duplicates('human_symbol').set_index('human_symbol').loc[genes]
    log=json.loads((O/'logs'/f'{did}.json').read_text());cells=pd.read_parquet(R/rec['cell_table']);labels=cells.display_cell_type.astype(str).map(LABEL)
    keep=cells.label_eligible.astype(bool)&labels.isin(types);chosen=cells[keep];labs=labels[keep].to_numpy();ix=chosen.source_row.to_numpy(np.int64)
    tss=pd.read_csv(O/'windows'/f'{did}_tss.tsv.gz',sep='\t');checks=[]
    with h5py.File(R/rec['matrix_path'],'r') as f:
        rv=read_elem(f['mod/rna/var']);av=read_elem(f['mod/atac/var'])
        # Read the selected cell rows directly. Do not import the production projection code.
        xr=sparse_dataset(f['mod/rna/layers/counts'])[ix,:].tocsr().astype(float)
        xa=sparse_dataset(f['mod/atac/layers/counts'])[ix,:].tocsr().astype(float)
        rt=np.asarray(xr.sum(axis=1)).ravel();at=np.asarray(xa.sum(axis=1)).ravel()
        assert np.allclose(rt,chosen.qc_rna_total_counts) and np.allclose(at,chosen.qc_atac_total_peak_counts)
        iv=av['interval'] if 'interval' in av else av['feature_name'];parts=[re.match(r'^(.+?)(?::|_)(\d+)[-_](\d+)$',str(x)).groups() for x in iv]
        chrom=np.array([x[0].removeprefix('chr') for x in parts]);start=np.array([int(x[1]) for x in parts]);end=np.array([int(x[2]) for x in parts])
        annotations={}
        for source in rows.reference_source.unique():
            if not source:continue
            ref=pd.read_csv(E/'references'/f'{log["build"]}_{source}.txt.gz',sep='\t',names=COLS,dtype={'symbol':str,'chrom':str})
            ref['chrom']=ref.chrom.str.removeprefix('chr');ref=ref[ref.chrom.str.match(r'^(?:[0-9]+|[A-F][1-9]|X|Y)$')].copy()
            ref['symbol']=ref.symbol.str.replace(r'^(ENS[^.]+)\..*$',r'\1',regex=True);annotations[source]=ref
        for g,row in rows.iterrows():
            native_key=row.native_symbol if row.reference_source=='ncbiRefSeq' else row.native_ensembl
            ref=annotations[row.reference_source];ref=ref[ref.symbol.eq(native_key)]
            source_tss=set(zip(ref.chrom,np.where(ref.strand.eq('+'),ref.txStart,ref.txEnd-1)))
            tw=tss[tss.human_symbol.eq(g)];assert set(zip(tw.chrom,tw.tss))==source_tss
            use=np.zeros(len(av),dtype=bool)
            for c,pos in source_tss:use|=(chrom==c)&(start<int(pos)+2001)&(end>max(0,int(pos)-2000))
            assert int(use.sum())==int(row.n_peaks)
            idx=int(row.rna_axis);feature=rv.iloc[idx]
            keys={str(rv.index[idx]),*[str(feature[k]) for k in ['feature_name','original_feature_id'] if k in feature.index]}
            keys={x.split('.')[0] if x.startswith('ENS') else x for x in keys}
            assert row.native_ensembl in keys or row.native_symbol in keys
            rraw=xr[:,idx].toarray().ravel();araw=np.asarray(xa[:,np.flatnonzero(use)].sum(axis=1)).ravel()
            vals={'rna':np.log1p(rraw*1e4/rt),'atac':np.log1p(araw*1e4/at)}
            for typ in types:
                original=profile[profile.human_symbol.eq(g)&profile.cell_type.eq(typ)].iloc[0]
                assert int(original.n_cells)==int((labs==typ).sum())
                for mod in ['rna','atac']:
                    value=float(vals[mod][labs==typ].mean());expected=float(original[mod+'_mean_log1p'])
                    if mod=='atac' and not use.any():
                        assert np.isnan(expected) and value==0
                        value=np.nan;error=0.;status='no overlapping peaks; stored missing as specified'
                    else:
                        error=abs(value-expected);assert error<1e-9,(did,g,typ,mod,error);status='numeric match'
                    checks.append(dict(dataset_id=did,species=rec['species'],human_symbol=g,cell_type=typ,modality=mod,direct_source_value=value,profile_value=expected,absolute_error=error,n_promoter_peaks=int(use.sum()),comparison_status=status))
    print('Source-count checks passed: '+rec['species']+' '+did,flush=True)
    return checks
def main():
    co=read('cohort');cat=pd.read_parquet(R/'catalog/datasets.parquet');representatives=co.sort_values('analysis_cells').groupby('species').first().dataset_id
    records=cat[cat.dataset_id.isin(representatives)].to_dict('records');assert len(records)==4
    checks=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(raw_check,r) for r in records]):checks.extend(future.result())
    pd.DataFrame(checks).to_csv(T/'independent_source_count_checks.tsv',sep='\t',index=False)
    # Correlation recomputation uses scipy on the exported eligible gene sets.
    pref=read('library_gene_preferences');corr=read('program_correlations');source=pd.read_parquet(P/'study_glial_means.parquet');errs=[]
    anchors={}
    for mod in ['rna','atac']:
        anchors[mod]=source[source.modality.eq(mod)].groupby(['cell_type','human_symbol']).mean_log1p.mean().unstack()
    for did,z in corr.groupby('dataset_id'):
        p=pd.read_parquet(O/'profiles'/f'{did}.parquet');genes=sorted(pref.loc[pref.dataset_id.eq(did),'human_symbol'].unique());types=[t for t in TYPES if t in set(p.cell_type)]
        for mod in ['rna','atac']:
            x=p.pivot(index='cell_type',columns='human_symbol',values=mod+'_mean_log1p').loc[types,genes];y=anchors[mod].loc[types,genes]
            x=x-x.mean(axis=0);y=y-y.mean(axis=0)
            for _,r in z[z.modality.eq(mod)].iterrows():
                v=spearmanr(y.loc[r.reference_type],x.loc[r.new_type]).statistic;errs.append(abs(v-r.spearman))
    assert max(errs)<1e-12
    tr=read('fixed_program_transfer');ps=[]
    for _,r in tr.iterrows():
        p=hypergeom.sf(int(r.joint_matches)-1,int(r.assessable_background),int(r.joint_matches+r.background_joint_matches),int(r.assessable_program))
        assert np.isclose(p,r.p_value,rtol=1e-9,atol=1e-100);ps.append(p)
    ps=np.array(ps);order=np.argsort(ps);q=np.empty(len(ps));q[order]=np.minimum(1,np.minimum.accumulate((ps[order]*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1])
    assert np.allclose(q,tr.q_value,rtol=1e-9,atol=1e-100)
    five=read('five_species_fixed_program_genes');heat=read('five_species_93_gene_heatmap');strict=set(five.loc[five.strict_same_preference_all_five_species,'human_symbol'])
    assert len(five)==166 and len(strict)==93 and five.same_preference_all_five_species.sum()==116
    assert set(heat.human_symbol)==strict and len(heat)==93*5*3*2
    # Check all five displayed species against the original effect-size rule.
    truth=five.set_index('human_symbol').expected_type
    for (s,m,g),z in heat.groupby(['species','modality','human_symbol']):
        v=z.set_index('cell_type').mean_log1p.sort_values(ascending=False)
        assert v.index[0]==truth[g] and (v.iloc[0]-v.iloc[1])/v.iloc[0]>=(.15 if m=='rna' else .10)-1e-12
    reports=json.loads((O/'quantification_summary.json').read_text())['completed']
    for r in reports:assert sha(O/'profiles'/f'{r["dataset_id"]}.parquet')==r['profile_sha256']
    refs=[]
    for f in sorted((E/'references').glob('*.source.json')):
        meta=json.loads(f.read_text());p=E/'references'/meta['file'];assert sha(p)==meta['sha256'];refs.append(meta)
    result=dict(status='PASS',source_libraries_checked=4,source_species_checked=4,source_mean_checks=len(checks),source_numeric_checks=sum(x['comparison_status']=='numeric match' for x in checks),source_missing_signal_checks=sum(x['comparison_status']!='numeric match' for x in checks),source_max_absolute_error=max(x['absolute_error'] for x in checks),
        source_tss_and_peak_overlap_checks='Direct native annotation rows and brute-force peak intersections matched all checked genes',
        scipy_correlation_checks=len(errs),correlation_max_absolute_error=max(errs),program_enrichment_checks='22 p values independently reproduced by hypergeometric tails; all BH q values reproduced',
        five_species_strict_genes_checked=93,five_species_class_modality_means_checked=len(heat),profile_hashes_checked=len(reports),reference_hashes_checked=len(refs),
        python=platform.python_version(),versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','h5py','anndata','pyarrow','matplotlib','statsmodels']})
    (O/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
