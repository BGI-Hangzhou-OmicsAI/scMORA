import os
"""Reproducible Figure 4 analysis from verified library-level brain pilot aggregates.

No cell matrices, annotations or existing pilot results are modified.
Run on the data server with the epi environment and single-thread BLAS.
"""
from pathlib import Path
import json, shutil, hashlib, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata, hypergeom

ROOT=Path(os.environ.get('SCMORA_REPORT_ROOT', '.')).resolve()
E=Path(__file__).resolve().parents[1]; P=E/'discovery'; O=Path(__file__).resolve().parent
T=O/'tables'; T.mkdir(parents=True,exist_ok=True)
TYPES=['Astrocyte','Oligodendrocyte','OPC']
STUDIES=['GSE193688','GSE212630','GSE272082','GSE267831','GSE276656']
CODES=dict(zip(STUDIES,['H1','H2','H3','M1','M2']))
CONTEXT=['Unaffected midbrain','Control dlPFC','Control PFC','Substantia nigra','mPFC, WT GFP controls']
PAIRS=[(h,m) for m in STUDIES[3:] for h in STUDIES[:3]]
B=300; SEED=20261102; rng=np.random.default_rng(SEED)

def save(df,name): df.to_csv(T/(name+'.tsv'),sep='\t',index=False)
def center(x): return x-np.nanmean(x,axis=0,keepdims=True)
def corr(x,y):
    x=rankdata(x,axis=1); y=rankdata(y,axis=1)
    x-=x.mean(axis=1,keepdims=True); y-=y.mean(axis=1,keepdims=True)
    x/=np.sqrt((x*x).sum(axis=1,keepdims=True)); y/=np.sqrt((y*y).sum(axis=1,keepdims=True))
    return x@y.T
def bh(p):
    p=np.asarray(p); ix=np.argsort(p); q=np.empty(len(p))
    q[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def main():
    eligible=pd.read_csv(P/'tables/gene_analysis_eligibility.tsv',sep='\t')
    genes=eligible.loc[eligible.joint_eligible,'human_symbol'].tolist(); assert len(genes)==6492
    nonmarker=eligible.set_index('human_symbol').loc[genes,'not_annotation_marker'].to_numpy(bool)
    prefs=pd.read_csv(P/'tables/gene_preference_all_studies.tsv',sep='\t').set_index('human_symbol').loc[genes].reset_index()
    cell=pd.read_csv(P/'tables/analyzed_cells_by_library_type.tsv',sep='\t')
    cell=cell[cell.cell_type.isin(TYPES)]
    ids=cell.groupby('dataset_id').cell_type.nunique(); ids=ids[ids.eq(3)].index
    cell=cell[cell.dataset_id.isin(ids)].copy(); assert len(ids)==37 and cell.n_cells.sum()==87666
    cell['study_code']=cell.study_id.map(CODES);save(cell,'A_cohort_library_cells')
    selection=pd.read_csv(P/'selected_libraries.tsv',sep='\t')
    cohort=[]
    for s,context in zip(STUDIES,CONTEXT):
        ss=cell[cell.study_id.eq(s)]
        row=dict(study_id=s,study_code=CODES[s],species='Human' if s in STUDIES[:3] else 'Mouse',context=context,
                 selected_libraries=int(selection.study_id.eq(s).sum()),complete_libraries=ss.dataset_id.nunique(),glial_cells=int(ss.n_cells.sum()))
        row.update({t:int(ss.loc[ss.cell_type.eq(t),'n_cells'].sum()) for t in TYPES});cohort.append(row)
    save(pd.DataFrame(cohort),'A_cohort_summary')
    frames=[]
    for did in sorted(ids):
        df=pd.read_parquet(P/'profiles'/f'{did}.parquet')
        frames.append(df[df.human_symbol.isin(genes)&df.cell_type.isin(TYPES)][['dataset_id','study_id','species','cell_type','human_symbol','rna_mean_log1p','atac_mean_log1p']])
    d=pd.concat(frames,ignore_index=True); arrays={};means={}
    for s in STUDIES:
        sid=sorted(cell.loc[cell.study_id.eq(s),'dataset_id'].unique())
        idx=pd.MultiIndex.from_product([sid,TYPES,genes],names=['dataset_id','cell_type','human_symbol'])
        df=d[d.study_id.eq(s)].set_index(['dataset_id','cell_type','human_symbol']).reindex(idx)
        arrays[s]={m:df[m+'_mean_log1p'].to_numpy().reshape(len(sid),3,len(genes)) for m in ['rna','atac']}
        means[s]={m:np.nanmean(arrays[s][m],axis=0) for m in ['rna','atac']}
        assert all(np.isfinite(means[s][m]).all() for m in ['rna','atac'])
    print('Aggregates loaded: 37 libraries, 6492 common genes',flush=True)
    corrdata=[];bootdata=[];matchdata=[]
    for h,m in PAIRS:
        # Resample the entire three-type library jointly, using the same draws for RNA and ATAC.
        ih=rng.integers(len(arrays[h]['rna']),size=(B,len(arrays[h]['rna'])))
        im=rng.integers(len(arrays[m]['rna']),size=(B,len(arrays[m]['rna'])))
        for mod in ['rna','atac']:
            cm=corr(center(means[h][mod]),center(means[m][mod]))
            cmx=corr(center(means[h][mod])[:,nonmarker],center(means[m][mod])[:,nonmarker])
            bs=[]
            for j in range(B):
                xx=np.nanmean(arrays[h][mod][ih[j]],axis=0); yy=np.nanmean(arrays[m][mod][im[j]],axis=0)
                bs.append(np.diag(corr(center(xx),center(yy))))
            bs=np.array(bs)
            for i,t in enumerate(TYPES):
                bootdata.append(dict(human_study=h,mouse_study=m,pair=CODES[h]+' / '+CODES[m],modality=mod,cell_type=t,
                                     spearman=cm[i,i],bootstrap_low=np.quantile(bs[:,i],.025),bootstrap_high=np.quantile(bs[:,i],.975),bootstrap_replicates=B))
                matchdata.append(dict(human_study=h,mouse_study=m,modality=mod,cell_type=t,row_best=TYPES[np.argmax(cm[i])],column_best=TYPES[np.argmax(cm[:,i])],
                                      matching_row_best=bool(cm[i,i]==cm[i].max()),matching_column_best=bool(cm[i,i]==cm[:,i].max())))
                for k,u in enumerate(TYPES):corrdata.append(dict(human_study=h,mouse_study=m,pair=CODES[h]+' / '+CODES[m],modality=mod,human_type=t,mouse_type=u,
                    spearman=cm[i,k],spearman_excluding_markers=cmx[i,k],n_genes=len(genes),n_genes_excluding_markers=int(nonmarker.sum())))
        print('Correlation complete:',CODES[h],CODES[m],flush=True)
    corrs=pd.DataFrame(corrdata);boots=pd.DataFrame(bootdata);checks=pd.DataFrame(matchdata)
    save(corrs,'B_all_pair_correlations_shared_genes');save(boots,'C_cross_study_bootstrap');save(checks,'C_celltype_matching')
    # Equal library weighting, with per-gene centering and z scaling used only for display.
    shared=prefs[prefs.both_modalities_same_preference_all_studies].copy()
    shared['preferred_type']=shared['GSE193688_rna_preferred_type']
    shared['min_rna_margin']=shared[[s+'_rna_relative_margin' for s in STUDIES]].min(axis=1)
    shared['min_atac_margin']=shared[[s+'_atac_relative_margin' for s in STUDIES]].min(axis=1)
    save(shared,'D_shared_268_genes')
    gix=pd.Index(genes).get_indexer(shared.human_symbol);heat=[]
    for s in STUDIES:
        for mod in ['rna','atac']:
            vals=means[s][mod][:,gix];std=np.std(vals,axis=0,keepdims=True); z=center(vals)/np.maximum(std,1e-12)
            for j,g in enumerate(shared.human_symbol):
                for i,t in enumerate(TYPES):heat.append(dict(human_symbol=g,study_id=s,study_code=CODES[s],modality=mod,cell_type=t,mean_log1p=vals[i,j],within_study_gene_z=z[i,j]))
    save(pd.DataFrame(heat),'D_program_heatmap_values')
    save(prefs,'D_all_6492_gene_preferences')
    # GO BP overrepresentation; both selection levels and all classes enter one BH family.
    bg=set(genes);terms=[]
    for line in (O/'references/GO_Biological_Process_2025.gmt').read_text().splitlines():
        parts=line.rstrip('\n').split('\t');term=parts[0];members=set(parts[2:])&bg
        if 10<=len(members)<=500:terms.append((term,members))
    assert len(terms)>1000
    gorows=[]
    for level in ['RNA','RNA + ATAC']:
        for t in TYPES:
            gs=set(shared.loc[shared.preferred_type.eq(t),'human_symbol']) if level=='RNA + ATAC' else set(prefs.loc[prefs.rna_preference_shared_all_5_studies & prefs.GSE193688_rna_preferred_type.eq(t),'human_symbol'])
            for name,ts in terms:
                overlap=sorted(gs&ts);k=len(overlap)
                gorows.append(dict(program=level,cell_type=t,term=name,background_size=len(bg),program_size=len(gs),term_background_size=len(ts),overlap=k,
                    gene_ratio=k/len(gs),fold_enrichment=(k/len(gs))/(len(ts)/len(bg)),p_value=hypergeom.sf(k-1,len(bg),len(ts),len(gs)),overlap_genes=';'.join(overlap)))
    go=pd.DataFrame(gorows);go['q_value']=bh(go.p_value.to_numpy());go['minus_log10_q']=-np.log10(go.q_value.clip(lower=1e-300))
    go=go.sort_values(['q_value','p_value','term']);save(go,'E_GO_BP_all_tests')
    displayed=[]
    for t in TYPES:
        kept=[]
        for _,r in go[go.cell_type.eq(t)&go.q_value.lt(.05)&go.overlap.ge(3)].iterrows():
            hits=set(r.overlap_genes.split(';'))
            if any(len(hits&prev)/len(hits|prev)>.5 for prev in kept):continue
            if any(x['cell_type']==t and x['term']==r.term for x in displayed):continue
            displayed.append(r.to_dict());kept.append(hits)
            if len(kept)==2:break
    selected_terms=pd.DataFrame(displayed)[['cell_type','term']]
    godis=selected_terms.merge(go,on=['cell_type','term'],how='left');save(godis,'E_GO_BP_display_terms')
    print('GO significant tests by program/class:',go[go.q_value.lt(.05)].groupby(['program','cell_type']).size().to_dict(),flush=True)
    print(godis[['program','cell_type','term','overlap','q_value']].to_string(index=False),flush=True)
    # Candidate values from every library; directions are contrasts on log-normalized means.
    candidates=prefs[prefs.candidate_atac_species_associated_preference].human_symbol.tolist();assert len(candidates)==4
    cand=d[d.human_symbol.isin(candidates)].copy();cand['study_code']=cand.study_id.map(CODES);save(cand,'F_candidate_library_profiles')
    contrasts=[]
    for (did,g),z in cand.groupby(['dataset_id','human_symbol']):
        z=z.set_index('cell_type').reindex(TYPES);s=z.study_id.iloc[0]
        contrasts.append(dict(dataset_id=did,study_id=s,study_code=CODES[s],species=z.species.iloc[0],human_symbol=g,
            rna_astro_minus_oligo_opc=z.loc['Astrocyte','rna_mean_log1p']-z.loc[['Oligodendrocyte','OPC'],'rna_mean_log1p'].mean(),
            atac_opc_minus_oligo=z.loc['OPC','atac_mean_log1p']-z.loc['Oligodendrocyte','atac_mean_log1p']))
    contrast=pd.DataFrame(contrasts);save(contrast,'F_candidate_library_contrasts')
    cr=[]
    for (s,g),z in contrast.groupby(['study_id','human_symbol']):
        for col in ['rna_astro_minus_oligo_opc','atac_opc_minus_oligo']:
            vals=z[col].dropna().to_numpy();bb=vals[rng.integers(len(vals),size=(2000,len(vals)))].mean(axis=1)
            cr.append(dict(study_id=s,study_code=CODES[s],human_symbol=g,contrast=col,libraries=len(vals),mean=vals.mean(),bootstrap_low=np.quantile(bb,.025),bootstrap_high=np.quantile(bb,.975),positive_libraries=int((vals>0).sum()),negative_libraries=int((vals<0).sum())))
    save(pd.DataFrame(cr),'F_candidate_contrast_summaries')
    # Carry forward precisely identified auxiliary sensitivity evidence; no rerun is implied.
    for fn in ['candidate_window_sensitivity_summary.tsv','candidate_library_consistency.tsv','candidate_age_sensitivity.tsv',
               'candidate_window_sensitivity_study_means.tsv','candidate_summary_CN.tsv']:
        shutil.copy2(P/'tables'/fn,T/('S_'+fn))
    # Recompute age and marker checks on the same common background used in the main figure.
    lookup=selection.set_index('dataset_id');age_means={};age_count=[]
    for s in [STUDIES[0],STUDIES[3]]:
        sid=sorted(cell.loc[cell.study_id.eq(s),'dataset_id'].unique())
        age=pd.to_numeric(lookup.loc[sid,'age_value'].astype(str).str.extract(r'(\d+)')[0]).to_numpy()
        young=age<40 if s==STUDIES[0] else age<=6
        for label,mask in [('younger',young),('older',~young)]:
            age_count.append(dict(study_id=s,stratum=label,libraries=int(mask.sum())))
            age_means[(s,label)]={m:np.nanmean(arrays[s][m][mask],axis=0) for m in ['rna','atac']}
    ar=[]
    for h in ['younger','older']:
        for m in ['younger','older']:
            for mod in ['rna','atac']:
                cm=corr(center(age_means[(STUDIES[0],h)][mod]),center(age_means[(STUDIES[3],m)][mod]))
                for i,t in enumerate(TYPES):ar.append(dict(human_stratum=h,mouse_stratum=m,modality=mod,cell_type=t,spearman=cm[i,i]))
    save(pd.DataFrame(ar),'S_age_stratum_shared_genes');save(pd.DataFrame(age_count),'S_age_stratum_library_counts')
    summary=dict(selected_libraries=42,selected_retained_cells=152384,complete_libraries=37,glial_cells=87666,study_count=5,
        shared_ortholog_background=len(genes),common_background_excluding_markers=int(nonmarker.sum()),
        rna_stable_genes=int(prefs.rna_preference_shared_all_5_studies.sum()),joint_stable_genes=len(shared),
        shared_by_type=shared.preferred_type.value_counts().to_dict(),
        matching_row_best=int(checks.matching_row_best.sum()),matching_column_best=int(checks.matching_column_best.sum()),matching_comparisons=len(checks),
        correlations_range={m:[float(boots.loc[boots.modality.eq(m),'spearman'].min()),float(boots.loc[boots.modality.eq(m),'spearman'].max())] for m in ['rna','atac']},
        core_correlations=boots[boots.human_study.eq(STUDIES[0])&boots.mouse_study.eq(STUDIES[3])].to_dict('records'),
        go_tests=len(go),go_tested_terms=len(terms),go_significant_by_type={level:go[go.q_value.lt(.05)&go.program.eq(level)].groupby('cell_type').size().to_dict() for level in ['RNA','RNA + ATAC']},
        go_annotated_background=len(set.union(*(x[1] for x in terms))),go_display=godis.to_dict('records'),candidates=candidates,
        cohort=cohort,seed=SEED,correlation_bootstrap=B,candidate_bootstrap=2000)
    (O/'fig4_sensitivity_summary.json').write_text(json.dumps(summary,indent=2))
    config=dict(input_pilot=str(P),gene_background='RNA AND ATAC eligible: exactly the same 6,492 genes for both modalities',
        aggregation='equal weight per complete three-type library',bootstrap='library, resampling all three types and both modalities together; percentile intervals describe technical-library resampling',
        program_selection='same highest class in all 5 studies, RNA relative margin >=0.15 and ATAC >=0.10',
        enrichment='GO BP 2025; hypergeometric upper tail; term overlap with measured background 10-500 genes; BH over all terms x 3 classes x 2 program levels',
        auxiliary_go_display_table='q<0.05, >=3 hits in at least one level; sorted by q then p then term; retain up to 2 terms per class with overlap-hit Jaccard <=0.5; show both RNA and RNA+ATAC levels for these terms',
        main_panel_go_display='All terms with q<0.05 in joint programs; both are OPC terms. Show RNA and joint levels for each.',
        display_z='per study / modality / gene across 3 cell types, population SD; used only to visualize selected programs',
        candidate_selection='four exploratory species-associated ATAC preferences selected with all 5 studies; remaining studies are not held-out validation',
        focal_gene='GABBR1 chosen for greatest minimum preference stability over all study/window combinations in pilot',
        F_RNA_contrast='Astrocyte - mean(Oligodendrocyte, OPC)',F_ATAC_contrast='OPC - Oligodendrocyte',
        source_units='native peak counts overlapping union of curated TSS +/-2kb, normalized to total native peak counts per cell',seed=SEED)
    (O/'fig4_sensitivity_config.json').write_text(json.dumps(config,indent=2))
    print('Figure 4 analysis complete',flush=True)

if __name__=='__main__':main()
