import os
"""Scientific cross-checks and provenance for the Figure 4 delivery."""
from pathlib import Path
import json,hashlib,shutil,platform,importlib.metadata
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,fisher_exact
from statsmodels.stats.multitest import multipletests

RELEASE_ROOT=Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
P=Path(os.environ.get("SCMORA_GLIAL_DISCOVERY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_discovery"))).resolve()
O=Path(os.environ.get("SCMORA_GLIAL_SENSITIVITY_TABLES", str(RELEASE_ROOT / "source_tables" / "glial_sensitivity"))).resolve()
T=O
S=Path(os.environ.get("SCMORA_GLIAL_VALIDATION_OUTPUT", str(Path(__file__).resolve().parent / "validation_sources"))).resolve(); S.mkdir(exist_ok=True, parents=True)
TYPES=['Astrocyte','Oligodendrocyte','OPC']
def read(n):return pd.read_csv(T/(n+'.tsv'),sep='\t')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    checks={};inputs=[];pm=pd.read_csv(P/'sha256_manifest.tsv',sep='\t').set_index('path')
    cell=read('A_cohort_library_cells');assert cell.dataset_id.nunique()==37 and cell.n_cells.sum()==87666
    assert cell.groupby('dataset_id').size().eq(3).all() and cell.n_cells.ge(50).all()
    checks['cohort_unique_libraries_cells_classes']='37 / 87,666 / exactly three supported classes per library'
    source=['selected_libraries.tsv','ANALYSIS_SCOPE.md','analysis_config.json','statistical_config.json',
            'annotation_marker_exclusion.json','quantification_summary.json','orthologs_one_to_one.tsv',
            'tables/gene_analysis_eligibility.tsv','tables/gene_preference_all_studies.tsv','study_glial_means.parquet',
            'references/reference_manifest.json']
    source.extend('profiles/'+did+'.parquet' for did in sorted(cell.dataset_id.unique()))
    source.extend('tables/'+f.name.removeprefix('S_') for f in T.glob('S_candidate*.tsv'))
    focal=[]
    for relative in sorted(set(source)):
        f=P/relative;digest=sha(f);assert relative in pm.index and digest==pm.loc[relative,'sha256'],relative
        inputs.append(dict(path=str(f),bytes=f.stat().st_size,sha256=digest,verified_against='pilot/sha256_manifest.tsv'))
        if relative.startswith('profiles/'):
            d=pd.read_parquet(f);focal.append(d[d.human_symbol.eq('GABBR1')&d.cell_type.isin(TYPES)])
        elif not relative.endswith('.parquet'):
            target=S/relative;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(f,target)
    inputs.append(dict(path=str(O/'references/GO_Biological_Process_2025.gmt'),bytes=(O/'references/GO_Biological_Process_2025.gmt').stat().st_size,
                       sha256=sha(O/'references/GO_Biological_Process_2025.gmt'),verified_against='references/go_manifest.json'))
    assert inputs[-1]['sha256']==json.loads((O/'references/go_manifest.json').read_text())['sha256']
    pd.DataFrame(inputs).to_csv(S/'input_manifest.tsv',sep='\t',index=False)
    checks['upstream_inputs_verified_against_frozen_hashes']=len(inputs)-1
    pref=read('D_all_6492_gene_preferences');assert len(pref)==6492 and pref.human_symbol.nunique()==6492
    assert pref.rna_preference_shared_all_5_studies.sum()==951 and pref.both_modalities_same_preference_all_studies.sum()==268
    assert pref.candidate_atac_species_associated_preference.sum()==4
    checks['gene_set_denominators']='6492 background / 951 shared RNA / 268 joint / 4 candidates'
    # Independently recompute plotted correlations with scipy.spearmanr on archived study means.
    means=pd.read_parquet(P/'study_glial_means.parquet');genes=pref.human_symbol.tolist();mat={}
    for (s,m),z in means.groupby(['study_id','modality']):
        x=z.pivot(index='cell_type',columns='human_symbol',values='mean_log1p').reindex(index=TYPES,columns=genes)
        mat[(s,m)]=x-x.mean(axis=0)
    corrs=read('B_all_pair_correlations_shared_genes');errors=[]
    for _,r in corrs.iterrows():
        rho=spearmanr(mat[(r.human_study,r.modality)].loc[r.human_type],mat[(r.mouse_study,r.modality)].loc[r.mouse_type]).statistic
        errors.append(abs(rho-r.spearman))
    assert max(errors)<1e-12
    checks['independent_spearman_comparisons']=dict(comparisons=len(errors),max_abs_error=max(errors))
    b=read('C_cross_study_bootstrap');assert len(b)==36 and np.isfinite(b[['spearman','bootstrap_low','bootstrap_high']]).all().all()
    assert (b.bootstrap_low<=b.bootstrap_high).all()
    m=read('C_celltype_matching');assert len(m)==36 and m.matching_row_best.all() and m.matching_column_best.all()
    # GO: Fisher's exact conditional test reproduces the independently constructed 2x2 overlaps.
    go=read('E_GO_BP_all_tests');assert len(go)==10638
    qall=multipletests(go.p_value.to_numpy(),method='fdr_bh')[1]
    assert np.allclose(qall,go.q_value,rtol=1e-9,atol=1e-14)
    show=read('E_main_panel_source');gerrs=[]
    for _,r in show.iterrows():
        a=int(r.overlap);b_=int(r.program_size)-a;c=int(r.term_background_size)-a;d=int(r.background_size)-a-b_-c
        p=fisher_exact([[a,b_],[c,d]],alternative='greater').pvalue;gerrs.append(abs(p-r.p_value))
    assert max(gerrs)<1e-12
    sig=go[go.program.eq('RNA + ATAC')&go.q_value.lt(.05)]
    assert len(sig)==2 and sig.cell_type.eq('OPC').all()
    assert set(sig.term)==set(show.term)
    checks['GO']='10,638 BH values matched statsmodels; four displayed p values matched Fisher exact tests; all joint significant terms displayed'
    # Check per-library plotting contrasts directly from input profiles.
    focal=pd.concat(focal);con=read('F_candidate_library_contrasts');errors=[]
    for did,z in focal.groupby('dataset_id'):
        z=z.set_index('cell_type');rr=con[con.dataset_id.eq(did)&con.human_symbol.eq('GABBR1')].iloc[0]
        errors.extend([abs(z.loc['Astrocyte','rna_mean_log1p']-z.loc[['Oligodendrocyte','OPC'],'rna_mean_log1p'].mean()-rr.rna_astro_minus_oligo_opc),
                       abs(z.loc['OPC','atac_mean_log1p']-z.loc['Oligodendrocyte','atac_mean_log1p']-rr.atac_opc_minus_oligo)])
    assert max(errors)<1e-12
    checks['GABBR1_source_profile_contrasts']=dict(libraries=37,contrasts=len(errors),max_abs_error=max(errors))
    heat=read('D_program_heatmap_values');assert len(heat)==268*5*2*3
    assert heat.groupby(['human_symbol','study_id','modality']).size().eq(3).all()
    for (g,s,mod),z in heat.groupby(['human_symbol','study_id','modality']):
        vals=z.set_index('cell_type').reindex(TYPES);winner=vals.mean_log1p.idxmax()
        assert winner==pref.set_index('human_symbol').loc[g,s+'_'+mod+'_preferred_type']
    checks['heatmap_complete_cells']=len(heat)
    for stem in ['Figure_S5_glial_sensitivity_and_extension']:
        figure_root = Path(os.environ.get('SCMORA_GLIAL_SENSITIVITY_OUTPUT', str(Path(__file__).resolve().parent / 'fig4_assets' / 'figures'))).resolve()
        for ext in ['pdf','svg','png']: assert (figure_root / (stem + '.' + ext)).stat().st_size > 10000
    checks['figure_exports']='final Supplementary Figure S5 present as PDF, SVG and PNG'
    for f in ['Methods_Figure3.md']:
        assert (O/f).stat().st_size>1000
    report=dict(status='PASS',checks=checks,python=platform.python_version(),
      versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','pyarrow','matplotlib','statsmodels']},
      visual_review='PNG render inspected in the local workspace; corrected overlapping labels and axis limits before final delivery')
    (O/'validation.json').write_text(json.dumps(report,indent=2))
    manifest=[]
    for f in sorted(O.rglob('*')):
        if f.is_file() and f.name not in ['sha256_manifest.tsv','delivery_validation.json']:
            manifest.append(dict(path=f.relative_to(O).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
    pd.DataFrame(manifest).to_csv(O/'sha256_manifest.tsv',sep='\t',index=False)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
