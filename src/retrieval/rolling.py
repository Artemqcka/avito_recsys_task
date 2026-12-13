"""Rolling teachers match model age without ever scoring their own label windows."""
import json
from pathlib import Path
from validation.io import DAY_US,Recorder,digest,file_hash,write_json
from validation.splits import build_fold,load_config
from .common import config
from .catalog import Catalog,build as build_catalog
from .training_data import prepare_one

FAMILIES={
  'B':{'train':[12,10,8],'validation':7,'earliest_use':5},
  'C':{'train':[10,8,6],'validation':5,'earliest_use':3}}


def prepare(root,family):
    root=Path(root);c=config(root);plan=FAMILIES[family]
    old=json.loads((root/'reports/validation/latest.json').read_text());hi=old['folds']['dev_early']['cutoff_us']+3*DAY_US
    available_before=hi-plan['earliest_use']*DAY_US
    catalog=Catalog(build_catalog(root))
    existing=json.loads((root/'reports/neural_retrieval/snapshots.json').read_text())+json.loads((root/'reports/ranker/training_snapshots.json').read_text())
    by_cut={e['cutoff_us']:e for e in existing}
    cfg=load_config(root/'configs/validation.json');cfg.update(catalog_policies=['current'],memory_limit=c['memory'],threads=c['threads'])
    results=[]
    for offset in plan['train']+[plan['validation']]:
        t=hi-offset*DAY_US
        if t in by_cut:
            e=by_cut[t];entry={'name':e['name'],'context':e['context'],'labels':e['labels'],'cutoff_us':t,'label_end_us':t+DAY_US}
        else:
            key=digest({'data':old['cache_key'],'cfg':cfg,'cutoff':t,'rolling_builder_code':file_hash(__file__)})
            path=root/'data/neural_snapshots'/key[:16];path.mkdir(parents=True,exist_ok=True)
            rec=Recorder(root/f'reports/neural_retrieval/rolling_d{offset}_snapshot_log.json')
            built=build_fold(cfg,f'rolling_d{offset}',t,path,key,rec);e=built['policies']['current']
            entry={'name':f'rolling_d{offset}','context':e['context'],'labels':e['labels'],'cutoff_us':t,'label_end_us':t+DAY_US}
        entry.update(validation=offset==plan['validation'],available_before_us=available_before)
        results.append(prepare_one(root,entry,catalog))
        write_json(root/f'reports/neural_retrieval/rolling_{family}_data.json',results)
    write_json(root/f'reports/neural_retrieval/rolling_{family}_plan.json',{'family':family,'plan':plan,
      'earliest_use_us':available_before,'selected_on_development_labels':False,'source_checkpoint_age_at_first_use_days':1})
    return results
