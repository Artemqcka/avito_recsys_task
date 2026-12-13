"""Earlier completed query windows; standard builder, no change to dev contexts."""
import json
from pathlib import Path
from validation.io import DAY_US,Recorder,digest,file_hash,write_json
from validation.splits import build_fold,load_config
from .common import config


def prepare(root):
    root=Path(root);c=config(root)
    old=json.loads((root/'reports/validation/latest.json').read_text())
    cfg=load_config(root/'configs/validation.json');cfg.update(catalog_policies=['current'],memory_limit=c['memory'],threads=c['threads'])
    hi=old['folds']['dev_early']['cutoff_us']+3*DAY_US
    offsets=c['training_offsets_days']+[c['validation_offset_days']]
    result=[]
    for offset in offsets:
        t=hi-offset*DAY_US
        if t+DAY_US>hi-7*DAY_US:raise ValueError('Early checkpoints must precede old ranker training windows')
        name=f'neural_d{offset}'
        key=digest({'data':old['cache_key'],'config':cfg,'cutoff':t,'code':file_hash(__file__)})
        rec=Recorder(root/f'reports/neural_retrieval/{name}_snapshot_log.json')
        path=root/'data/neural_snapshots'/key[:16];path.mkdir(parents=True,exist_ok=True)
        built=rec.step(name,lambda:build_fold(cfg,name,t,path,key,rec))
        m=built['policies']['current']
        result.append({'name':name,'cutoff_us':t,'label_end_us':t+DAY_US,'context':m['context'],
          'labels':m['labels'],'validation':offset==c['validation_offset_days'],'statistics':m['statistics']})
        write_json(root/'reports/neural_retrieval/snapshots.json',result)
    return result
