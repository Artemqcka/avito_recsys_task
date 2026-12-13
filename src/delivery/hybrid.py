import gc,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from validation import FoldContext
from validation.io import connect,parquet,write_json,digest,file_hash,copy_parquet
from ranker.model import validate_groups
from retrieval.common import checkpoint_guard


def train(root):
    root=Path(root);start=time.perf_counter();report=root/'reports/final';report.mkdir(exist_ok=True)
    entries=json.loads((root/'reports/neural_retrieval/task06_feature_artifacts.json').read_text());features=entries[0]['schema']['features']
    assert len(features)==77 and len(set(features))==77
    c=json.loads((root/'configs/ranker.json').read_text());data=[]
    marker=report/'hybrid_model.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if ([d['feature_key'] for d in old['training']]==[e['key'] for e in entries]
          and old['features']==features and old['params']['depth']==c['depth']
          and old['params']['learning_rate']==c['learning_rate'] and old['params']['iterations']==c['iterations']
          and (Path(old['model_dir'])/'model.cbm').exists()
          and file_hash(Path(old['model_dir'])/'model.cbm')==old['model_sha256']):
            return old
    for e in entries:
        assert e['schema']==entries[0]['schema'] and e['feature_values_label_free']
        meta=json.loads((Path(e['checkpoint'])/'checkpoint.json').read_text());checkpoint_guard(meta,e['cutoff_us'])
        assert e['checkpoint_available_after_us']<e['cutoff_us'] and e['cutoff_us']+86400000000<-259201000000
        ctx=FoldContext.load(e['context']);labels=ctx.model_dir.parent/'private/labels.parquet';out=root/'data/final_training'/e['key'][:16];out.mkdir(parents=True,exist_ok=True)
        path=out/'training.parquet'
        if not path.exists():
            with connect('1000MB',1,out/'tmp') as con:
                fs=parquet(Path(e['root'])/'features/*.parquet');ls=parquet(labels)
                sql=f'''WITH joined AS(SELECT f.*,(l.target_item_id IS NOT NULL)::INT label FROM {fs} f LEFT JOIN {ls} l ON f.request_id=l.request_id AND f.item_id=l.target_item_id),
                  groups AS(SELECT request_id,count(*) n,sum(label) p FROM joined GROUP BY 1)
                  SELECT j.* FROM joined j JOIN groups g USING(request_id) WHERE g.p>0 AND g.p<g.n ORDER BY request_id,item_id'''
                copy_parquet(con,sql,path)
        frame=pd.read_parquet(path);group,_=pd.factorize(frame.request_id,sort=False);y=frame.label.to_numpy(np.float32);validate_groups(y,group)
        x=frame[features].to_numpy(np.float32);assert not np.isinf(x).any() and not frame.duplicated(['request_id','item_id']).any()
        data.append((x,y,group,{'cutoff_us':e['cutoff_us'],'label_end_us':e['cutoff_us']+86400000000,'rows':len(y),'groups':len(np.unique(group)),'feature_key':e['key']}));del frame
    out=root/'data/final_models/hybrid77';out.mkdir(parents=True,exist_ok=True)
    params=dict(iterations=c['iterations'],depth=c['depth'],learning_rate=c['learning_rate'],loss_function=c['loss_function'],eval_metric=c['eval_metric'],
      random_seed=c['seed'],l2_leaf_reg=3,nan_mode='Min',thread_count=4,allow_writing_files=False,task_type='GPU',devices='0',gpu_ram_part=.5,verbose=50)
    pools=[Pool(x,y,group_id=g,feature_names=features) for x,y,g,_ in data]
    selector=CatBoostRanker(**params);selector.fit(pools[0],eval_set=pools[1],early_stopping_rounds=60,use_best_model=True)
    best=max(1,selector.get_best_iteration()+1);selector.save_model(str(out/'selector.cbm'))
    del pools,selector;gc.collect()
    x=np.concatenate([d[0] for d in data]);y=np.concatenate([d[1] for d in data]);g=np.r_[data[0][2],data[1][2]+data[0][2].max()+1];validate_groups(y,g)
    model=CatBoostRanker(**dict(params,iterations=best));model.fit(Pool(x,y,group_id=g,feature_names=features));model.save_model(str(out/'model.cbm'))
    manifest={'model_dir':str(out),'model_sha256':file_hash(out/'model.cbm'),'features':features,'schema':entries[0]['schema'],'source_quotas':[100,50,150],
      'teacher':entries[0]['checkpoint'],'training': [d[3] for d in data],'max_label_end_us':max(d[3]['label_end_us'] for d in data),
      'used_development_labels':False,'best_iterations':best,'params':params,'seconds':time.perf_counter()-start,'code_sha256':file_hash(__file__)}
    write_json(out/'model.json',manifest);write_json(report/'hybrid_model.json',manifest);print(json.dumps({'model':str(out),'best_iterations':best,'seconds':manifest['seconds']}),flush=True)
    return manifest
