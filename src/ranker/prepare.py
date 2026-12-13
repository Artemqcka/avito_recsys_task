"""Build earlier snapshots and frozen E04 retrieval without development labels."""
import json
from pathlib import Path
from validation import FoldContext
from validation.io import DAY_US, Recorder, digest, file_hash, write_json
from validation.splits import build_fold, load_config
from baseline.runner import run_stage
from baseline.features import fit_features
from baseline.sources import generate_pop_history, generate_directional
from baseline.directional import build_index
from baseline.fusion import compose


def guard_training(cutoff_us,label_end_us,earliest_dev_us):
    if label_end_us!=cutoff_us+DAY_US or label_end_us>earliest_dev_us:
        raise ValueError('Training label window is incomplete before earliest development cutoff')


def prepare(root,offsets=None):
    root=Path(root)
    c=json.loads((root/'configs/ranker.json').read_text())
    bc=json.loads((root/'configs/baseline.json').read_text())
    val=json.loads((root/'reports/validation/latest.json').read_text())
    earliest=val['folds']['dev_early']['cutoff_us'];hi=earliest+3*DAY_US
    offsets=offsets or c['training_offsets_days']
    plans=[]
    for offset in offsets:
        t=hi-int(offset)*DAY_US;guard_training(t,t+DAY_US,earliest)
        plans.append(dict(name=f'train_d{offset}',offset_days=offset,cutoff_us=t,label_end_us=t+DAY_US))
    report=root/'reports/ranker';report.mkdir(exist_ok=True)
    write_json(report/'training_plan.json',{'earliest_development_cutoff_us':earliest,'snapshots':plans,
      'selection':'H-5 chronological validation; refit both snapshots at the selected iteration count',
      'cohort':'full eligible pseudoqueries; no label filtering until after E04 candidates are frozen'})
    cfg=load_config(root/'configs/validation.json')
    cfg.update(catalog_policies=['current'],memory_limit=c['memory'],threads=c['threads'])
    entries=[]
    for plan in plans:
        name=plan['name'];t=plan['cutoff_us']
        rec=Recorder(report/f'{name}_prepare_log.json')
        key=digest({'validation_data_key':val['cache_key'],'cutoff_us':t,'policy':'current',
          'validation_code':val['code'],'cfg':cfg,'prepare_code':file_hash(__file__)})
        snapshot_root=root/'data/ranker_snapshots'/key[:16]
        snapshot_root.mkdir(parents=True,exist_ok=True)
        fold=rec.step(f'{name}/snapshot',lambda:build_fold(cfg,name,t,snapshot_root,key,rec))
        context=fold['policies']['current']['context'];ctx=FoldContext.load(context)
        # Stage-specific keys match the unchanged baseline's source implementations.
        ffields=['buckets','event_weights','view_half_life_days','intent_half_life_days','repeat_cap']
        fkey=ctx.artifact_key({'stage':'features','config':{k:bc[k] for k in ffields},
          'code':file_hash(root/'src/baseline/features.py')})
        features=root/'data/baseline_cache'/name/fkey[:16]
        run_stage(features,fkey,lambda p:fit_features(ctx,bc,p,rec))
        nkey=ctx.artifact_key({'feature_key':fkey,'stage':'pop_history','config':bc,
          'code':file_hash(root/'src/baseline/sources.py')})
        natives=root/'data/baseline_sources'/name/nkey[:16]
        run_stage(natives,nkey,lambda p:generate_pop_history(ctx,bc,features,p,rec))
        dkey=ctx.artifact_key({'feature_key':fkey,'config':bc,'code':file_hash(root/'src/baseline/directional.py')})
        index=root/'data/baseline_cache'/name/dkey[:16]
        run_stage(index,dkey,lambda p:build_index(ctx,bc,features,p,rec))
        run_stage(natives/'directional',dkey,lambda _:generate_directional(ctx,bc,index,natives,rec))
        ekey=ctx.artifact_key({'native_key':nkey,'directional_key':dkey,'experiment':'E04_hybrid','config':bc,
          'fusion_code':file_hash(root/'src/baseline/fusion.py')})
        out=root/'data/ranker_retrieval'/name/ekey[:16]
        run_stage(out,ekey,lambda p:compose(ctx,bc,natives,'E04_hybrid',p,rec))
        entry=dict(**plan,context=context,labels=fold['policies']['current']['labels'],output=str(out),
          features=str(features),natives=str(natives),index=str(index),retrieval_key=ekey,
          snapshot_key=key,query_statistics=fold['policies']['current']['statistics'])
        entries.append(entry)
        write_json(report/'training_snapshots.json',entries)
    return entries
