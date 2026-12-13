"""Reusable numeric CatBoostRanker fit/predict with schema/provenance guards."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostRanker,Pool
from validation.io import digest, file_hash, write_json
from .data import load_training
from .features import FEATURES, VERSION, matrix, schema
from .prepare import guard_training


def validate_groups(y,group):
    group=np.asarray(group);y=np.asarray(y)
    if len(group)!=len(y) or len(y)==0 or np.any(np.diff(group)<0):
        raise ValueError('Ranking groups must be nonempty, unique and contiguous')
    if not np.isin(y,[0,1]).all():
        raise ValueError('Binary first-message labels required')
    starts=np.r_[0,np.flatnonzero(np.diff(group))+1];ends=np.r_[starts[1:],len(y)]
    sums=np.add.reduceat(y,starts)
    if np.any(sums<=0) or np.any(sums>=ends-starts):
        raise ValueError('Every ranking group needs at least one positive and negative')


class MessageRanker:
    def __init__(self,model,metadata):
        self.model=model;self.metadata=metadata

    @classmethod
    def load(cls,path):
        path=Path(path)
        metadata=json.loads((path/'model.json').read_text())
        if metadata['schema']!=schema() or metadata['feature_code_sha256']!=file_hash(Path(__file__).with_name('features.py')):
            raise ValueError('Feature definition changed; retraining and evaluation required')
        model=CatBoostRanker();model.load_model(str(path/'model.cbm'))
        if model.feature_names_!=FEATURES:
            raise ValueError('Saved model feature order mismatch')
        return cls(model,metadata)

    def predict(self,frame,*,source_signature,schema_version=VERSION,thread_count=4):
        if source_signature!=self.metadata['source_signature']:
            raise ValueError('Candidate-source distribution changed; train/evaluate a compatible model first')
        return self.model.predict(matrix(frame,schema_version),thread_count=thread_count)


def train(root,manifests):
    root=Path(root);config=json.loads((root/'configs/ranker.json').read_text())
    val_cut=json.loads((root/'reports/validation/latest.json').read_text())['folds']['dev_early']['cutoff_us']
    for m in manifests:
        guard_training(m['cutoff_us'],m['label_end_us'],val_cut)
        if m['schema']!=schema():
            raise ValueError('Train/inference feature schema mismatch')
    if len({m['source_signature'] for m in manifests})!=1:
        raise ValueError('Mixing candidate source definitions in training')
    expected_validation_cutoff=val_cut+(3-config['validation_offset_days'])*86_400_000_000
    validation=next((m for m in manifests if m['cutoff_us']==expected_validation_cutoff),None)
    if validation is None:
        raise ValueError('Configured chronological validation snapshot is missing')
    earlier=[m for m in manifests if m['cutoff_us']<validation['cutoff_us']]
    if not earlier or any(m['label_end_us']>validation['cutoff_us'] for m in earlier):
        raise ValueError('A separate later chronological training-validation window is required')
    key=digest({'datasets':[m['key'] for m in manifests],'config':config,'schema':schema(),
      'model_code':file_hash(__file__),'feature_code':file_hash(Path(__file__).with_name('features.py'))})
    out=root/'data/ranker_models'/key[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'model.json').exists() and (out/'model.cbm').exists():
        return out
    start=time.perf_counter()
    train_frame,x,y,g=load_training(earlier);val_frame,vx,vy,vg=load_training([validation])
    validate_groups(y,g);validate_groups(vy,vg)
    pool=Pool(x,y,group_id=g,group_weight=np.ones(len(y),np.float32),feature_names=FEATURES)
    vpool=Pool(vx,vy,group_id=vg,group_weight=np.ones(len(vy),np.float32),feature_names=FEATURES)
    probe_path=root/'reports/ranker/gpu_probe.json'
    compatible=probe_path.exists() and json.loads(probe_path.read_text()).get('gpu_compatible',False)
    gpu=config['prefer_gpu'] and compatible
    params=dict(iterations=config['iterations'],depth=config['depth'],learning_rate=config['learning_rate'],
      loss_function=config['loss_function'],eval_metric=config['eval_metric'],random_seed=config['seed'],
      l2_leaf_reg=3,nan_mode='Min',thread_count=config['catboost_threads'],allow_writing_files=False,
      metric_period=10,verbose=50,task_type='GPU' if gpu else 'CPU')
    if gpu:
        params.update(devices='0',gpu_ram_part=config['gpu_memory_fraction'])
    attempts=[];selector=CatBoostRanker(**params)
    try:
        selector.fit(pool,eval_set=vpool,use_best_model=True,early_stopping_rounds=config['early_stopping_rounds'])
    except Exception as e:
        if not gpu:
            raise
        attempts.append({'task_type':'GPU','error':str(e)})
        params.pop('devices',None);params.pop('gpu_ram_part',None);params['task_type']='CPU'
        selector=CatBoostRanker(**params)
        selector.fit(pool,eval_set=vpool,use_best_model=True,early_stopping_rounds=config['early_stopping_rounds'])
    selector.save_model(str(out/'chronological_selector.cbm'))
    best=int(selector.get_best_iteration())+1
    if best<=0:
        best=int(selector.tree_count_)
    selection={'best_iterations':best,'validation_cutoff_us':validation['cutoff_us'],
      'validation_label_end_us':validation['label_end_us'],'fit_cutoffs_us':[m['cutoff_us'] for m in earlier],
      'internal_scores':selector.get_best_score(),'used_development_labels':False}
    if config['refit_all_training']:
        frame,allx,ally,allg=load_training(manifests)
        validate_groups(ally,allg)
        final_params=dict(params,iterations=best)
        model=CatBoostRanker(**final_params)
        model.fit(Pool(allx,ally,group_id=allg,group_weight=np.ones(len(ally),np.float32),feature_names=FEATURES),verbose=50)
        rows=len(ally);groups=len(np.unique(allg))
    else:
        model=selector;final_params=params;rows=len(y);groups=len(np.unique(g))
    model.save_model(str(out/'model.cbm'))
    importance=model.get_feature_importance(type='PredictionValuesChange',thread_count=config['catboost_threads'])
    pd.DataFrame({'feature':FEATURES,'importance':importance}).sort_values('importance',ascending=False).to_csv(out/'feature_importance.csv',index=False)
    profile=pd.DataFrame({'feature':FEATURES,'train_missing':np.isnan(x).mean(axis=0),
      'validation_missing':np.isnan(vx).mean(axis=0),'train_median':np.nanmedian(x,axis=0),
      'validation_median':np.nanmedian(vx,axis=0)})
    profile.to_csv(out/'feature_profile.csv',index=False)
    mem=psutil.Process().memory_info()
    metadata={'key':key,'schema':schema(),'feature_code_sha256':file_hash(Path(__file__).with_name('features.py')),
      'source_signature':manifests[0]['source_signature'],'config':config,'actual_params':final_params,
      'selection':selection,'training_datasets':manifests,'training_rows':rows,'training_groups':groups,
      'max_training_label_end_us':max(m['label_end_us'] for m in manifests),
      'earliest_development_cutoff_us':val_cut,'runtime_seconds':time.perf_counter()-start,
      'process_peak_ram_bytes':getattr(mem,'peak_wset',mem.rss),'gpu_attempts':attempts,
      'gpu_retraining_bitwise_determinism':'not guaranteed; saved-model CPU scoring and ID tie-break are deterministic',
      'raw_id_features':False,'feature_importance_is_not_causal':True}
    write_json(out/'model.json',metadata)
    write_json(root/'reports/ranker/model.json',metadata|{'model_dir':str(out)})
    return out
