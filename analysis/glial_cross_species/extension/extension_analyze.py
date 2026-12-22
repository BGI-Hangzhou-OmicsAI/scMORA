import os
"""Test frozen human/mouse programs in additional species; no selecting positive libraries."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata,fisher_exact,spearmanr
from statsmodels.stats.multitest import multipletests

ROOT=Path(os.environ.get('SCMORA_REPORT_ROOT', '.')).resolve()
E=Path(__file__).resolve().parents[1];P=E/'discovery';O=Path(__file__).resolve().parent;T=O/'tables';T.mkdir(exist_ok=True)
TYPES=['Astrocyte','Oligodendrocyte','OPC'];MODS=['rna','atac']
STUDIES=['GSE193688','GSE212630','GSE272082','GSE267831','GSE276656']
SPECIES=['Rattus_norvegicus','Felis_catus','Bos_taurus','Macaca_mulatta']
SHORT={'Rattus_norvegicus':'Rat','Felis_catus':'Cat','Bos_taurus':'Cow','Macaca_mulatta':'Macaque'}
def save(d,n):d.to_csv(T/(n+'.tsv'),sep='\t',index=False)
def centered(x):return x-x.mean(axis=0,keepdims=True)
def correlations(x,y):
    a=rankdata(x,axis=1);b=rankdata(y,axis=1);a-=a.mean(axis=1,keepdims=True);b-=b.mean(axis=1,keepdims=True)
    return (a/np.sqrt((a*a).sum(axis=1,keepdims=True)))@(b/np.sqrt((b*b).sum(axis=1,keepdims=True))).T
def preference(x):
    order=np.argsort(x,axis=0);win=order[-1];top=np.max(x,axis=0);second=np.take_along_axis(x,order[-2][None,:],axis=0).ravel()
    return win,(top-second)/np.maximum(top,1e-12)
def finite_mean(x,axis):
    count=np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x,axis=axis),count,out=np.full(count.shape,np.nan),where=count>0)

def main():
    run=json.loads((O/'quantification_summary.json').read_text());assert not run['errors'] and len(run['completed'])==8
    selected=pd.read_csv(O/'selected_new_libraries.tsv',sep='\t',keep_default_na=False)
    pref=pd.read_csv(P/'tables/gene_preference_all_studies.tsv',sep='\t');pref=pref[pref.eligible_both_modalities].copy().set_index('human_symbol');bg=pref.index.tolist()
    programs=pref[pref.both_modalities_same_preference_all_studies].copy();programs['expected_type']=programs.GSE193688_rna_preferred_type
    program_map=programs.expected_type.to_dict();assert len(program_map)==268
    source=pd.read_parquet(P/'study_glial_means.parquet');ref={}
    for mod in MODS:
        mats=[source[source.study_id.eq(s)&source.modality.eq(mod)].pivot(index='cell_type',columns='human_symbol',values='mean_log1p').reindex(index=TYPES,columns=bg).to_numpy() for s in STUDIES]
        ref[mod]=pd.DataFrame(np.mean(mats,axis=0),index=TYPES,columns=bg)
    allframes=[];cohort=[];corrs=[];transfer=[];genesout=[];newmat={}
    exclude=set(json.loads((P/'annotation_marker_exclusion.json').read_text()))
    config=json.loads((P/'analysis_config.json').read_text());exclude|={g for v in config['panel'].values() for g in v}
    for r in selected.to_dict('records'):
        did=r['dataset_id'];d=pd.read_parquet(O/'profiles'/f'{did}.parquet');allframes.append(d)
        sp=r['species'];types=[t for t in TYPES if t in set(d.cell_type)];genes=sorted(d.human_symbol.unique())
        values={m:d.pivot(index='cell_type',columns='human_symbol',values=m+'_mean_log1p').reindex(index=types,columns=genes).to_numpy() for m in MODS}
        detected={m:d.pivot(index='cell_type',columns='human_symbol',values=m+'_detected_fraction').reindex(index=types,columns=genes).to_numpy() for m in MODS}
        eligible=np.isfinite(values['rna']).all(axis=0)&np.isfinite(values['atac']).all(axis=0)&(np.nan_to_num(detected['rna'],nan=-1).max(axis=0)>=.05)&(np.nan_to_num(detected['atac'],nan=-1).max(axis=0)>=.01)
        gg=np.array(genes)[eligible];assert len(gg)>1000
        x={m:values[m][:,eligible] for m in MODS};newmat[did]=(types,gg,x)
        # The anchor is fixed from five discovery studies, with equal study weights.
        for mod in MODS:
            y=ref[mod].loc[types,gg].to_numpy();cm=correlations(centered(y),centered(x[mod]));keep=np.array([g.upper() not in exclude for g in gg])
            cmx=correlations(centered(y)[:,keep],centered(x[mod])[:,keep])
            for i,t in enumerate(types):
                for j,u in enumerate(types):corrs.append(dict(dataset_id=did,species=sp,analysis_id=r['analysis_id'],modality=mod,reference_type=t,new_type=u,spearman=cm[i,j],spearman_excluding_markers=cmx[i,j],genes=len(gg),same_class=t==u,row_best=int(np.argmax(cm[i]))==j,column_best=int(np.argmax(cm[:,j]))==i))
        wins={};margins={}
        for m in MODS:wins[m],margins[m]=preference(x[m])
        for j,g in enumerate(gg):genesout.append(dict(dataset_id=did,species=sp,human_symbol=g,expected_program=program_map.get(g,''),rna_preferred_type=types[wins['rna'][j]],atac_preferred_type=types[wins['atac'][j]],rna_margin=margins['rna'][j],atac_margin=margins['atac'][j]))
        for i,t in enumerate(types):
            fg=np.array([program_map.get(g,'')==t for g in gg]);assert fg.sum()>=10
            # Positive margins exclude ties from the winner-based replication indicator.
            rh=(wins['rna']==i)&(margins['rna']>0);ah=(wins['atac']==i)&(margins['atac']>0);joint=rh&ah
            strict=joint&(margins['rna']>=.15)&(margins['atac']>=.10)
            a=int((joint&fg).sum());b=int((~joint&fg).sum());c=int((joint&~fg).sum());dd=int((~joint&~fg).sum());test=fisher_exact([[a,b],[c,dd]],alternative='greater')
            transfer.append(dict(dataset_id=did,analysis_id=r['analysis_id'],species=sp,cell_type=t,comparison_classes=';'.join(types),assessable_background=len(gg),assessable_program=int(fg.sum()),rna_matches=int((rh&fg).sum()),atac_matches=int((ah&fg).sum()),joint_matches=a,joint_fraction=a/int(fg.sum()),strict_joint_matches=int((strict&fg).sum()),background_joint_matches=c,background_nonprogram=int((~fg).sum()),odds_ratio=test.statistic,p_value=test.pvalue))
        sizes=d.groupby('cell_type').n_cells.first();cohort.append(dict(dataset_id=did,species=sp,analysis_id=r['analysis_id'],study_id=r['study_id'],analysis_cells=int(sizes.sum()),classes=';'.join(types),mapped_genes=len(genes),joint_eligible_genes=len(gg),**{t:int(sizes.get(t,0)) for t in TYPES}))
    d=pd.concat(allframes,ignore_index=True);cohort=pd.DataFrame(cohort);corrs=pd.DataFrame(corrs);transfer=pd.DataFrame(transfer)
    transfer['q_value']=multipletests(transfer.p_value,method='fdr_bh')[1];save(cohort,'cohort');save(corrs,'program_correlations');save(transfer,'fixed_program_transfer');save(pd.DataFrame(genesout),'library_gene_preferences')
    # Species-level means are used only for the five-mammal extension of the fixed genes.
    sm=[];eligible_sets={};species_wins={};species_margins={}
    for sp in SPECIES[:3]:
        z=d[d.species.eq(sp)];nlib=z.dataset_id.nunique();genes=sorted(z.human_symbol.unique());idx=pd.MultiIndex.from_product([sorted(z.dataset_id.unique()),TYPES,genes],names=['dataset_id','cell_type','human_symbol'])
        zz=z.set_index(['dataset_id','cell_type','human_symbol']).reindex(idx);values={};det={};cov={}
        for mod in MODS:
            aa=zz[mod+'_mean_log1p'].to_numpy().reshape(nlib,3,len(genes));values[mod]=finite_mean(aa,axis=0);cov[mod]=np.isfinite(aa).mean(axis=0).min(axis=0)>=.8
            det[mod]=finite_mean(zz[mod+'_detected_fraction'].to_numpy().reshape(nlib,3,len(genes)),axis=0).max(axis=0)
        eligible=cov['rna']&cov['atac']&(det['rna']>=.05)&(det['atac']>=.01)&np.isfinite(values['rna']).all(axis=0)&np.isfinite(values['atac']).all(axis=0)
        eligible_sets[sp]=set(np.array(genes)[eligible]);species_wins[sp]={};species_margins[sp]={}
        for mod in MODS:
            win,margin=preference(np.nan_to_num(values[mod],nan=-1));species_wins[sp][mod]=dict(zip(genes,np.array(TYPES)[win]));species_margins[sp][mod]=dict(zip(genes,margin))
            for i,t in enumerate(TYPES):sm.extend(dict(species=sp,modality=mod,cell_type=t,human_symbol=g,mean_log1p=values[mod][i,j],eligible_both=bool(eligible[j])) for j,g in enumerate(genes))
    save(pd.DataFrame(sm),'new_species_mean_profiles')
    common=set.intersection(*eligible_sets.values());five=[]
    for g in sorted(common&set(program_map)):
        t=program_map[g];row=dict(human_symbol=g,expected_type=t)
        passed=True;direction=True
        for sp in SPECIES[:3]:
            for mod,threshold in [('rna',.15),('atac',.10)]:
                winner=species_wins[sp][mod][g];margin=species_margins[sp][mod][g]
                row[SHORT[sp]+'_'+mod+'_preferred_type']=winner;row[SHORT[sp]+'_'+mod+'_margin']=margin
                direction &= winner==t;passed &= winner==t and margin>=threshold
        row['same_preference_all_five_species']=bool(direction);row['strict_same_preference_all_five_species']=bool(passed);five.append(row)
    five=pd.DataFrame(five);save(five,'five_species_fixed_program_genes')
    save(pd.DataFrame({'human_symbol':sorted(common)}),'five_species_assessable_background')
    # All four original candidate genes, including weak or non-supporting observations.
    candidate_names=pref.index[pref.candidate_atac_species_associated_preference].tolist()
    cand=d[d.human_symbol.isin(candidate_names)].copy();save(cand,'candidate_library_profiles')
    cp=[]
    for (did,g),z in cand.groupby(['dataset_id','human_symbol']):
        sp=z.species.iloc[0];typ=[t for t in TYPES if t in set(z.cell_type)];x=z.set_index('cell_type').reindex(typ)
        row=dict(dataset_id=did,species=sp,human_symbol=g,comparison_classes=';'.join(typ))
        for mod in MODS:
            vals=x[mod+'_mean_log1p'];row[mod+'_preferred_type']=vals.idxmax() if vals.notna().all() else 'unmeasured'
            row[mod+'_astro_minus_opc']=float(vals.get('Astrocyte',np.nan)-vals.get('OPC',np.nan))
            row[mod+'_opc_minus_oligo']=float(vals.get('OPC',np.nan)-vals.get('Oligodendrocyte',np.nan))
        cp.append(row)
    cp=pd.DataFrame(cp)
    missing=[]
    for r in selected.to_dict('records'):
        for g in candidate_names:
            if not ((cp.dataset_id==r['dataset_id'])&(cp.human_symbol==g)).any():
                missing.append(dict(dataset_id=r['dataset_id'],species=r['species'],human_symbol=g,comparison_classes='Astrocyte;OPC' if r['species']=='Macaca_mulatta' else ';'.join(TYPES),rna_preferred_type='not_mapped',atac_preferred_type='not_mapped',mapping_note='not covered by unique orthology plus RNA-axis mapping'))
    cp=pd.concat([cp,pd.DataFrame(missing)],ignore_index=True);save(cp,'candidate_preference_summary')
    # Five-species heatmap and the same three examples used in the previous figure.
    allspecies=pd.DataFrame(sm)
    old=[]
    for sp,sts in [('Homo_sapiens',STUDIES[:3]),('Mus_musculus',STUDIES[3:])]:
        z=source[source.study_id.isin(sts)&source.human_symbol.isin(bg)].groupby(['modality','cell_type','human_symbol'],as_index=False).mean_log1p.mean()
        z['species']=sp;z['eligible_both']=True;old.append(z)
    allspecies=pd.concat([*old,allspecies],ignore_index=True)
    strictgenes=set(five.loc[five.strict_same_preference_all_five_species,'human_symbol'])
    heat=allspecies[allspecies.human_symbol.isin(strictgenes)].copy()
    heat['z']=heat.groupby(['species','modality','human_symbol']).mean_log1p.transform(lambda x:(x-x.mean())/max(x.std(ddof=0),1e-12))
    save(heat,'five_species_93_gene_heatmap')
    example_types={'SLC4A4':'Astrocyte','PLP1':'Oligodendrocyte','PDGFRA':'OPC'}
    assert set(example_types)<=strictgenes
    example=allspecies[allspecies.human_symbol.isin(example_types)].copy();example['cohort']=example.species
    for did,age in [('DATASET_fae892ddaa33a70668b5','Macaque_pcd87'),('DATASET_e1a44e82e7342f4b3c54','Macaque_pcd155')]:
        z=d[d.dataset_id.eq(did)&d.human_symbol.isin(example_types)]
        for mod in MODS:
            zz=z[['human_symbol','cell_type',mod+'_mean_log1p']].rename(columns={mod+'_mean_log1p':'mean_log1p'}).copy();zz['species']='Macaca_mulatta';zz['cohort']=age;zz['modality']=mod
            example=pd.concat([example,zz],ignore_index=True)
    save(example,'conserved_example_profiles');contr=[]
    for (co,mod,g),z in example.groupby(['cohort','modality','human_symbol']):
        target=example_types[g];v=z.set_index('cell_type').mean_log1p
        score=(v[target]-v.drop(target).mean())/v.max() if target in v.index and np.isfinite(v).all() else np.nan
        contr.append(dict(cohort=co,modality=mod,human_symbol=g,target_type=target,preference_score=score,classes=';'.join(v.index)))
    save(pd.DataFrame(contr),'conserved_example_preference_scores')
    matched=corrs[corrs.same_class].copy();summary=dict(new_libraries=len(cohort),new_species=4,new_analysis_cells=int(cohort.analysis_cells.sum()),
        new_macaque_libraries=int(cohort.species.eq('Macaca_mulatta').sum()),new_macaque_analysis_cells=int(cohort.loc[cohort.species.eq('Macaca_mulatta'),'analysis_cells'].sum()),
        main_five_species_libraries=43,main_five_species_cells=101468,all_six_species_libraries=45,all_six_species_analyzed_cells=int(87666+cohort.analysis_cells.sum()),
        assessed_library_class_programs=len(transfer),joint_programs_enriched_q05=int((transfer.q_value<.05).sum()),
        new_correspondence_best=int((matched.row_best&matched.column_best).sum()),new_correspondence_count=len(matched),
        interpretation_of_macaque_correlations='Two classes give one independent signed contrast per modality/library; do not count both diagonal entries as independent evidence',
        species_correlations={sp:{m:[float(matched[(matched.species==sp)&(matched.modality==m)].spearman.min()),float(matched[(matched.species==sp)&(matched.modality==m)].spearman.max())] for m in MODS} for sp in SPECIES},
        five_species_background=len(common),five_species_assessable_fixed_program_genes=len(five),five_species_same_preference=int(five.same_preference_all_five_species.sum()),
        five_species_strict_same_preference=int(five.strict_same_preference_all_five_species.sum()),
        five_species_strict_by_type=five[five.strict_same_preference_all_five_species].expected_type.value_counts().to_dict(),
        species_transfer_ranges=transfer.groupby('species').joint_fraction.agg(['min','max']).to_dict('index'),
        GABBR1=json.loads(cp[cp.human_symbol.eq('GABBR1')].to_json(orient='records')))
    (O/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
    cfg=dict(reference_studies=STUDIES,reference_aggregation='equal-weight study means, centered across the available types before Spearman',
        new_gene_eligibility='fixed discovery 6492 genes; verified one-to-one ortholog and unique RNA axis; all class means finite; max class detection RNA>=.05 and ATAC>=.01',
        program_test='Frozen 268 joint genes split by their human/mouse preferred class. Fisher exact upper tail: program membership versus joint RNA/ATAC preference; BH across all 22 library/class tests.',
        primary_transfer='same uniquely highest class in RNA and ATAC',strict_transfer='also RNA margin>=.15 and ATAC margin>=.10',
        five_species_rule='human/mouse five-study program fixed; rat/cat/cow equal-library species means; >=80% finite libraries and species detection filters; joint observed background in all three added species',
        minimum_species_libraries=1,macaque_rule='same rules, applied to the preselected Astrocyte versus OPC contrast in each of two fetal libraries; no oligodendrocyte value is imputed')
    (O/'analysis_config.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(summary,indent=2))
    print(transfer[['species','analysis_id','cell_type','assessable_program','joint_matches','joint_fraction','q_value']].to_string(index=False))
if __name__=='__main__':main()
