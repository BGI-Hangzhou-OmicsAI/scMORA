import os
from pathlib import Path
import json
import h5py
import pandas as pd
from anndata.io import read_elem

ROOT=Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve()
R=Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(ROOT / '07_resource' / 'v1'))).resolve();O=Path(__file__).resolve().parent
selected=pd.read_csv(O/'selected_libraries.tsv',sep='\t')
d=pd.read_parquet(R/'catalog/datasets.parquet')
d=d[d.dataset_id.isin(selected.dataset_id)]
records=[]
for r in d.to_dict('records'):
    info={k:r[k] for k in ['dataset_id','study_id','species','analysis_id','source_url','anatomical_region','age_value','condition_label','health_status_normalized','atac_assembly_label_reviewed','rna_assembly_label_reviewed']}
    with h5py.File(R/r['matrix_path'],'r') as f:
        for field in ['author_sample_characteristics_json','author_sample_title','author_source_accession','author_geo_sample_accessions']:
            if field in f['obs']:
                values=pd.Series(read_elem(f['obs'][field])).dropna().astype(str).unique().tolist()
                info[field]=values
    records.append(info)
(O/'selected_source_context.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print(json.dumps([x for i,x in enumerate(records) if x['study_id'] not in [z['study_id'] for z in records[:i]]],ensure_ascii=False,indent=2))
