import os
"""Summarize the completed brain pilot without editing manuscript claims or resource files."""
from pathlib import Path
import json, itertools, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve()
O=Path(__file__).resolve().parent
T=O/'tables';F=O/'figures'
T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
TYPES=['Astrocyte','Oligodendrocyte','OPC']
STUDIES=['GSE193688','GSE267831','GSE212630','GSE272082','GSE276656']
SHORT={'GSE193688':'Human midbrain','GSE267831':'Mouse substantia nigra','GSE212630':'Human dlPFC','GSE272082':'Human PFC','GSE276656':'Mouse mPFC (WT GFP)'}
SEED=20261102
rng=np.random.default_rng(SEED)

def save(d,name):d.to_csv(T/name,sep='\t',index=False)

def centered(x):return x-np.nanmean(x,axis=0,keepdims=True)

def corr_rows(x,y):
    x=rankdata(x,axis=1);y=rankdata(y,axis=1)
    x-=x.mean(axis=1,keepdims=True);y-=y.mean(axis=1,keepdims=True)
    x/=np.sqrt((x*x).sum(axis=1,keepdims=True));y/=np.sqrt((y*y).sum(axis=1,keepdims=True))
    return x@y.T

def main():
    selected=pd.read_csv(O/'selected_libraries.tsv',sep='\t',keep_default_na=False)
    run=json.loads((O/'quantification_summary.json').read_text())
    assert not run['errors'] and len(run['completed'])==len(selected)
    config=json.loads((O/'analysis_config.json').read_text())
    frames=[]
    for did in selected.dataset_id:
        frames.append(pd.read_parquet(O/'profiles'/f'{did}.parquet'))
    d=pd.concat(frames,ignore_index=True)
    size=d.groupby(['dataset_id','study_id','species','cell_type'],observed=True).n_cells.first().reset_index()
    save(size,'analyzed_cells_by_library_type.tsv')
    save(size.groupby(['study_id','species','cell_type'],observed=True).agg(libraries=('dataset_id','nunique'),cells=('n_cells','sum')).reset_index(),'analyzed_cells_by_study_type.tsv')
    panel={g:t for t,gs in config['panel'].items() for g in gs}
    pdpanel=d[d.human_symbol.isin(panel)].copy();pdpanel['expected_type']=pdpanel.human_symbol.map(panel)
    save(pdpanel,'fixed_panel_profiles.tsv')
    effects=[]
    for (did,gene),g in pdpanel.groupby(['dataset_id','human_symbol'],observed=True):
        typ=panel[gene];target=g[g.cell_type.eq(typ)];other=g[~g.cell_type.eq(typ)]
        if target.empty or len(other)<2:continue
        r=target.iloc[0]
        e=dict(dataset_id=did,study_id=r.study_id,species=r.species,human_symbol=gene,expected_type=typ,n_target=int(r.n_cells),n_other_types=len(other))
        for mod in ['rna','atac']:
            e[mod+'_target_minus_other']=r[mod+'_mean_log1p']-other[mod+'_mean_log1p'].mean()
        e['both_positive']=bool(e['rna_target_minus_other']>0 and e['atac_target_minus_other']>0)
        e['both_assessable']=bool(np.isfinite(e['rna_target_minus_other']) and np.isfinite(e['atac_target_minus_other']))
        effects.append(e)
    effects=pd.DataFrame(effects);save(effects,'fixed_panel_target_enrichment.tsv')
    eps=effects[effects.both_assessable].groupby(['study_id','species','expected_type'],observed=True).agg(combinations=('human_symbol','size'),joint_positive=('both_positive','sum')).reset_index()
    eps['fraction']=eps.joint_positive/eps.combinations;save(eps,'fixed_panel_enrichment_summary.tsv')
    marker_exclude=set(json.loads((O/'annotation_marker_exclusion.json').read_text()))|set(panel)

    # Use the identical three glial types in every included library for cell-type preference.
    core=d[d.cell_type.isin(TYPES)]
    ntypes=core.groupby('dataset_id').cell_type.nunique()
    complete_ids=ntypes[ntypes.eq(len(TYPES))].index
    core=core[core.dataset_id.isin(complete_ids)]
    nlib=core.groupby('study_id').dataset_id.nunique()
    assert (nlib.reindex(STUDIES)>=2).all()
    gene_sets=[set(g.human_symbol) for _,g in core.groupby('dataset_id',observed=True)]
    genes=sorted(set.intersection(*gene_sets))
    gene_index=pd.Index(genes)
    arrays={};cellarrays={};sampleids={}
    for study in STUDIES:
        z=core[core.study_id.eq(study)];ids=sorted(z.dataset_id.unique());sampleids[study]=ids
        idx=pd.MultiIndex.from_product([ids,TYPES,genes],names=['dataset_id','cell_type','human_symbol'])
        z=z.set_index(['dataset_id','cell_type','human_symbol']).reindex(idx)
        shape=(len(ids),len(TYPES),len(genes))
        arrays[study]={mod:z[mod+'_mean_log1p'].to_numpy().reshape(shape) for mod in ['rna','atac']}
        cellarrays[study]={mod:z[mod+'_detected_fraction'].to_numpy().reshape(shape) for mod in ['rna','atac']}
    means={s:{m:np.nanmean(arrays[s][m],axis=0) for m in ['rna','atac']} for s in STUDIES}
    masks={}
    for mod in ['rna','atac']:
        cov=[np.mean(np.isfinite(arrays[s][mod][:,0,:]),axis=0)>=.8 for s in STUDIES]
        detected=[np.nanmax(np.nanmean(cellarrays[s][mod],axis=0),axis=0) for s in STUDIES]
        threshold=.05 if mod=='rna' else .01
        # Observed in both species' core studies; no selection on conservation/correlation.
        masks[mod]=np.logical_and.reduce(cov)&(detected[0]>=threshold)&(detected[1]>=threshold)
    mask_joint=masks['rna']&masks['atac']
    mask_nonmarker=np.array([g.upper() not in marker_exclude for g in genes])
    save(pd.DataFrame(dict(human_symbol=genes,rna_eligible=masks['rna'],atac_eligible=masks['atac'],joint_eligible=mask_joint,not_annotation_marker=mask_nonmarker)),'gene_analysis_eligibility.tsv')

    comparisons=[];matrices={}
    for mod in ['rna','atac']:
        for left,right in itertools.combinations(STUDIES,2):
            mask=masks[mod]
            cm=corr_rows(centered(means[left][mod])[:,mask],centered(means[right][mod])[:,mask]);matrices[(left,right,mod)]=cm
            cm2=corr_rows(centered(means[left][mod])[:,mask&mask_nonmarker],centered(means[right][mod])[:,mask&mask_nonmarker])
            for i,ct1 in enumerate(TYPES):
                for j,ct2 in enumerate(TYPES):
                    comparisons.append(dict(modality=mod,study_left=left,study_right=right,type_left=ct1,type_right=ct2,spearman=cm[i,j],spearman_excluding_annotation_markers=cm2[i,j],n_genes=int(mask.sum()),n_libraries_left=int(nlib[left]),n_libraries_right=int(nlib[right]),matched_type=i==j))
    comparisons=pd.DataFrame(comparisons);save(comparisons,'celltype_program_correlations.tsv')

    # Library bootstrap intervals for the two core studies, retaining three types together.
    boots=[];B=200
    for mod in ['rna','atac']:
        aa=arrays[STUDIES[0]][mod];bb=arrays[STUDIES[1]][mod];mask=masks[mod]
        bv=[]
        for rep in range(B):
            xx=np.nanmean(aa[rng.integers(len(aa),size=len(aa))],axis=0)
            yy=np.nanmean(bb[rng.integers(len(bb),size=len(bb))],axis=0)
            bv.append(np.diag(corr_rows(centered(xx)[:,mask],centered(yy)[:,mask])))
        bv=np.array(bv)
        for i,t in enumerate(TYPES):
            boots.append(dict(modality=mod,cell_type=t,spearman=matrices[(STUDIES[0],STUDIES[1],mod)][i,i],bootstrap_low=float(np.quantile(bv[:,i],.025)),bootstrap_high=float(np.quantile(bv[:,i],.975)),bootstrap_unit='library, three cell types sampled together',replicates=B))
    save(pd.DataFrame(boots),'core_correlations_bootstrap.tsv')

    # All possible label permutations give a transparent matching check for three types.
    permutations=[]
    for mod in ['rna','atac']:
        cm=matrices[(STUDIES[0],STUDIES[1],mod)]
        for perm in itertools.permutations(range(3)):
            permutations.append(dict(modality=mod,mapping=';'.join(TYPES[i]+' -> '+TYPES[perm[i]] for i in range(3)),mean_match_score=float(np.mean([cm[i,perm[i]] for i in range(3)])),identity=perm==(0,1,2)))
    save(pd.DataFrame(permutations),'celltype_matching_permutations.tsv')

    # Exploratory preferences, not evolutionary differential-expression tests.
    prefs=pd.DataFrame({'human_symbol':genes,'eligible_both_modalities':mask_joint})
    for s in STUDIES:
        for m in ['rna','atac']:
            v=means[s][m]
            order=np.argsort(np.nan_to_num(v,nan=-1),axis=0)
            win=order[-1];top=np.take_along_axis(v,win[None,:],axis=0).ravel();second=np.take_along_axis(v,order[-2][None,:],axis=0).ravel()
            prefs[s+'_'+m+'_preferred_type']=np.array(TYPES)[win]
            prefs[s+'_'+m+'_relative_margin']=(top-second)/np.maximum(top,1e-12)
    rcols=[s+'_rna_preferred_type' for s in STUDIES];acols=[s+'_atac_preferred_type' for s in STUDIES]
    prefs['rna_preference_shared_all_5_studies']=prefs[rcols].nunique(axis=1).eq(1)&prefs[[s+'_rna_relative_margin' for s in STUDIES]].min(axis=1).ge(.15)&mask_joint
    prefs['atac_preference_shared_all_5_studies']=prefs[acols].nunique(axis=1).eq(1)&prefs[[s+'_atac_relative_margin' for s in STUDIES]].min(axis=1).ge(.10)&mask_joint
    prefs['both_modalities_same_preference_all_studies']=prefs.rna_preference_shared_all_5_studies&prefs.atac_preference_shared_all_5_studies&prefs[rcols[0]].eq(prefs[acols[0]])
    human=['GSE193688','GSE212630','GSE272082'];mouse=['GSE267831','GSE276656']
    prefs['candidate_atac_species_associated_preference']=prefs.rna_preference_shared_all_5_studies&prefs[[s+'_atac_preferred_type' for s in human]].nunique(axis=1).eq(1)&prefs[[s+'_atac_preferred_type' for s in mouse]].nunique(axis=1).eq(1)&prefs[[s+'_atac_relative_margin' for s in STUDIES]].min(axis=1).ge(.10)&prefs['GSE193688_atac_preferred_type'].ne(prefs['GSE267831_atac_preferred_type'])
    save(prefs,'gene_preference_all_studies.tsv')
    save(prefs[prefs.candidate_atac_species_associated_preference],'candidate_expression_accessibility_discordance.tsv')

    # Sensitivity to age strata within the core studies (labels are source ages, not lifespan equivalence).
    agegroups={}
    si=selected.set_index('dataset_id')
    for s in STUDIES[:2]:
        age=pd.to_numeric(si.loc[sampleids[s],'age_value'].astype(str).str.extract(r'(\d+)')[0],errors='coerce').to_numpy()
        younger=age<40 if s=='GSE193688' else age<=6
        for label,mask in [('younger',younger),('older',~younger)]:
            if mask.sum()>=2:agegroups[s+'_'+label]={m:np.nanmean(arrays[s][m][mask],axis=0) for m in ['rna','atac']}
    ages=[]
    for h in ['younger','older']:
        for mm in ['younger','older']:
            for m in ['rna','atac']:
                x=agegroups['GSE193688_'+h][m];y=agegroups['GSE267831_'+mm][m]
                cm=corr_rows(centered(x)[:,masks[m]],centered(y)[:,masks[m]])
                for i,t in enumerate(TYPES):ages.append(dict(human_age_group=h,mouse_age_group=mm,modality=m,cell_type=t,spearman=cm[i,i]))
    save(pd.DataFrame(ages),'age_stratum_sensitivity.tsv')
    cand=prefs[prefs.candidate_atac_species_associated_preference].copy()
    for key,vals in agegroups.items():
        for m in ['rna','atac']:
            v=vals[m];order=np.argsort(np.nan_to_num(v,nan=-1),axis=0);win=order[-1]
            cand[key+'_'+m+'_preferred_type']=np.array(TYPES)[win][gene_index.get_indexer(cand.human_symbol)]
    if len(cand):
        tests=[]
        for s in STUDIES[:2]:
            for age in ['younger','older']:
                for m in ['rna','atac']:tests.append(cand[s+'_'+age+'_'+m+'_preferred_type'].eq(cand[s+'_'+m+'_preferred_type']))
        cand['same_preferences_in_both_age_strata']=np.logical_and.reduce(tests)
    else:cand['same_preferences_in_both_age_strata']=pd.Series(dtype=bool)
    save(cand,'candidate_age_sensitivity.tsv')
    coupled=pd.concat([pd.read_csv(O/'profiles'/f'{did}_coupling.tsv',sep='\t') for did in selected.dataset_id],ignore_index=True)
    save(coupled,'within_celltype_paired_coupling.tsv')
    save(coupled.groupby(['study_id','cell_type'],observed=True).agg(n_gene_library_pairs=('spearman','count'),median_spearman=('spearman','median'),median_depth_adjusted_pearson=('depth_adjusted_pearson','median')).reset_index(),'paired_coupling_summary.tsv')

    # Study-level means allow every heat map and gene example to be reproduced.
    mframes=[]
    for s in STUDIES:
        for m in ['rna','atac']:
            for i,t in enumerate(TYPES):mframes.append(pd.DataFrame(dict(study_id=s,modality=m,cell_type=t,human_symbol=genes,mean_log1p=means[s][m][i])))
    pd.concat(mframes).to_parquet(O/'study_glial_means.parquet',index=False)
    save(pd.concat(mframes)[lambda z:z.human_symbol.isin(panel)],'fixed_panel_study_glial_means.tsv')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,m,title in zip(axes,['rna','atac'],['RNA cell-type programs','ATAC promoter-overlap programs']):
        cm=matrices[(STUDIES[0],STUDIES[1],m)]
        im=ax.imshow(cm,cmap='RdBu_r',vmin=-1,vmax=1)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{cm[i,j]:.2f}',ha='center',va='center',color='white' if abs(cm[i,j])>.6 else '#152744',fontsize=13)
        ax.set_xticks(range(3),['Astrocyte','Oligodendrocyte','OPC'],rotation=25,ha='right');ax.set_yticks(range(3),TYPES)
        ax.set_xlabel('Mouse substantia nigra');ax.set_ylabel('Human midbrain');ax.set_title(title+'\n'+f'{masks[m].sum():,} orthologous genes')
    fig.colorbar(im,ax=axes,shrink=.8,label='Spearman correlation of cell-type-centered profiles')
    fig.savefig(F/'brain_core_conservation.png',dpi=200);fig.savefig(F/'brain_core_conservation.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    colors=['#1261D8','#0B9D91','#9B56D4']
    comp_pairs=[('GSE193688','GSE267831'),('GSE212630','GSE267831'),('GSE272082','GSE267831'),('GSE193688','GSE276656'),('GSE212630','GSE276656'),('GSE272082','GSE276656')]
    labels=['H midbrain / M SN','H dlPFC / M SN','H PFC / M SN','H midbrain / M mPFC','H dlPFC / M mPFC','H PFC / M mPFC']
    for ax,m in zip(axes,['rna','atac']):
        for i,t in enumerate(TYPES):
            vals=[]
            for l,r in comp_pairs:
                z=comparisons[(comparisons.modality==m)&(comparisons.type_left==t)&(comparisons.type_right==t)&(((comparisons.study_left==l)&(comparisons.study_right==r))|((comparisons.study_left==r)&(comparisons.study_right==l)))]
                vals.append(float(z.spearman.iloc[0]))
            ax.plot(range(len(vals)),vals,'o-',color=colors[i],label=t)
        ax.set_xticks(range(6),labels,rotation=40,ha='right');ax.set_ylim(-.2,1);ax.set_ylabel('Matched-type program correlation');ax.set_title(m.upper());ax.axhline(0,color='#bbbbbb',lw=.8)
    axes[0].legend(frameon=False,fontsize=9);fig.savefig(F/'brain_cross_study_replication.png',dpi=200);fig.savefig(F/'brain_cross_study_replication.pdf');plt.close(fig)

    summary=dict(selected_libraries=len(selected),selected_cells=int(selected.cells_retained.sum()),analyzed_cells=int(size.n_cells.sum()),study_count=selected.study_id.nunique(),species_count=selected.species.nunique(),three_glial_libraries=int(len(complete_ids)),three_glial_cells=int(size[size.dataset_id.isin(complete_ids)&size.cell_type.isin(TYPES)].n_cells.sum()),three_glial_libraries_by_study={k:int(v) for k,v in nlib.items()},ortholog_pairs_in_shared_rna_axes=len(genes),rna_genes_tested=int(masks['rna'].sum()),atac_genes_tested=int(masks['atac'].sum()),joint_genes_tested=int(mask_joint.sum()),marker_genes_excluded_sensitivity=int((~mask_nonmarker).sum()),fixed_panel_genes=len(panel),panel_assessable_gene_library_pairs=int(effects.both_assessable.sum()),panel_joint_positive=int(effects.loc[effects.both_assessable,'both_positive'].sum()),rna_preference_shared_all_5_studies=int(prefs.rna_preference_shared_all_5_studies.sum()),both_modalities_same_preference_all_studies=int(prefs.both_modalities_same_preference_all_studies.sum()),candidate_expression_accessibility_discordance=int(prefs.candidate_atac_species_associated_preference.sum()),candidates_stable_across_core_age_strata=int(cand.same_preferences_in_both_age_strata.sum()),core_correlations=boots,interpretation='Exploratory conservation of broad glial cell-type programs; promoter-overlapping native peak summaries; no homologous-enhancer claim, species differential test, or causal rewiring claim.')
    (O/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
