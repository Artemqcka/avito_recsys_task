from __future__ import annotations
import json
from pathlib import Path
import time
import psutil
from validation import FoldContext
from validation.evaluate import evaluate
from validation.io import Recorder, digest, file_hash, write_json
from .features import fit_features
from .sources import generate_pop_history, generate_directional
from .directional import build_index
from .fusion import compose


def run_stage(path,key,action):
    path=Path(path);marker=path/'complete.json'
    if marker.exists() and json.loads(marker.read_text())['key']==key:
        return path
    path.mkdir(parents=True,exist_ok=True)
    action(path)
    write_json(marker,{'key':key,'complete':True})
    return path


def run(root,config_path,folds=None):
    root=Path(root);c=json.loads(Path(config_path).read_text(encoding='utf-8'))
    build=json.loads((root/'reports/validation/latest.json').read_text(encoding='utf-8'))
    folds=folds or ['dev_early','dev_late']
    if set(folds)-{'dev_early','dev_late'}:
        raise PermissionError('Task 03 never opens holdout')
    report=root/'reports/baseline';report.mkdir(exist_ok=True)
    start=time.perf_counter();results=[]
    for fold in folds:
        if psutil.disk_usage(str(root)).free<8*1024**3:
            raise OSError('Insufficient disk for model artifacts')
        context_path=build['folds'][fold]['policies']['current']['context']
        ctx=FoldContext.load(context_path)
        feature_fields=['buckets','event_weights','view_half_life_days','intent_half_life_days','repeat_cap']
        fkey=ctx.artifact_key({'stage':'features','config':{k:c[k] for k in feature_fields},'code':file_hash(Path(__file__).with_name('features.py'))})
        features=root/'data/baseline_cache'/fold/fkey[:16]
        recorder=Recorder(report/f'{fold}_run_log.json')
        run_stage(features,fkey,lambda p:fit_features(ctx,c,p,recorder))
        nkey=ctx.artifact_key({'feature_key':fkey,'stage':'pop_history','config':c,'code':file_hash(Path(__file__).with_name('sources.py'))})
        natives=root/'data/baseline_sources'/fold/nkey[:16]
        run_stage(natives,nkey,lambda p:generate_pop_history(ctx,c,features,p,recorder))
        dkey=ctx.artifact_key({'feature_key':fkey,'config':c,'code':file_hash(Path(__file__).with_name('directional.py'))})
        index=root/'data/baseline_cache'/fold/dkey[:16]
        for experiment in c['experiments']:
            if experiment in ['E03_directional','E04_hybrid']:
                run_stage(index,dkey,lambda p:build_index(ctx,c,features,p,recorder))
                run_stage(natives/'directional',dkey,lambda _:generate_directional(ctx,c,index,natives,recorder))
            ekey=ctx.artifact_key({'native_key':nkey,'directional_key':dkey,'experiment':experiment,'config':c,
              'fusion_code':file_hash(Path(__file__).with_name('fusion.py'))})
            out=root/'data/baseline_experiments'/fold/experiment/ekey[:16]
            generated_start=time.perf_counter()
            run_stage(out,ekey,lambda p:compose(ctx,c,natives,experiment,p,recorder))
            evaluation=out/'evaluation'
            if not(evaluation/'experiment.json').exists():
                recorder.step(f'{experiment}/evaluate',lambda:evaluate(context_path,candidates=out/'candidates.parquet',final=out/'final.parquet',
                  output=evaluation,experiment_id=experiment,model_config={'baseline_config':c,'model_key':ekey},seed=c['seed'],
                  notes='Task 03 measured baseline; current catalog proxy; no holdout access'))
            measured=json.loads((evaluation/'experiment.json').read_text(encoding='utf-8'))
            entry=dict(fold=fold,experiment=experiment,model_key=ekey,context=context_path,features=str(features),natives=str(natives),
              index=str(index),output=str(out),metrics=measured['summary'],evaluation_seconds=measured['elapsed_seconds'],
              generation_and_evaluation_seconds=time.perf_counter()-generated_start)
            results.append(entry)
            write_json(report/'results.json',results)
            print(json.dumps({'fold':fold,'experiment':experiment,'ndcg10':measured['summary']['ndcg10_positive_macro'],
              'recall100':measured['summary']['recall100_positive_macro']}),flush=True)
    write_json(report/'run.json',{'seconds':time.perf_counter()-start,'config':c,'data_key':build['cache_key'],
      'folds':folds,'holdout_opened':False,'results':results})
    return results
