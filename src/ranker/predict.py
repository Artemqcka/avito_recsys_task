"""Query-complete float32 streaming scoring; retrieval is immutable."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import psutil
from validation import FoldContext
from validation.evaluate import evaluate
from validation.io import Recorder, copy_parquet, digest, file_hash, parquet, view, write_json
from .data import guard_source,source_signature
from .features import FEATURES,fit_item_features,transform_sql
from .model import MessageRanker


def ranked_frame(frame,scores):
    scores=np.asarray(scores,dtype=np.float64)
    if len(scores)!=len(frame) or not np.isfinite(scores).all():
        raise ValueError('Malformed prediction scores')
    ids=frame.item_id.to_numpy(dtype=np.int64)
    groups,_=pd.factorize(frame.request_id,sort=False)
    order=np.lexsort((ids,-scores,groups))
    g=groups[order]
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    lengths=np.diff(np.r_[starts,len(g)])
    rank=np.empty(len(frame),dtype=np.int64)
    rank[order]=np.arange(len(g))-np.repeat(starts,lengths)+1
    return pd.DataFrame({'request_id':frame.request_id.to_numpy(),'item_id':ids,'rank':rank,'score':scores})


def predict_fold(root,model_dir,entry):
    root=Path(root);model_dir=Path(model_dir)
    model=MessageRanker.load(model_dir)
    ctx=FoldContext.load(entry['context'])
    if ctx.fold not in ['dev_early','dev_late']:
        raise PermissionError('Task 04 scores development folds only')
    baseline=Path(entry['output'])
    baseline_metadata=json.loads((baseline/'evaluation/experiment.json').read_text())
    bc=baseline_metadata['model_config']['baseline_config']
    guard_source(entry,ctx,bc,root)
    c=model.metadata['config'];signature=source_signature(bc)
    candidate_hash=file_hash(baseline/'candidates.parquet')
    if candidate_hash!=baseline_metadata['inputs']['candidates']['sha256']:
        raise ValueError('Frozen development retrieval was modified')
    out=root/'data/ranker_predictions'/model.metadata['key'][:16]/ctx.fold
    report=root/'reports/ranker';report.mkdir(exist_ok=True)
    if (out/'evaluation/experiment.json').exists():
        return json.loads((out/'result.json').read_text())
    (out/'parts').mkdir(parents=True,exist_ok=True)
    rec=Recorder(report/f'{ctx.fold}_scoring_log.json');start=time.perf_counter()
    item=fit_item_features(ctx,root/'data/ranker_features'/ctx.fingerprint[:16]/'items',rec,c['memory'],c['threads'])
    base_manifest=json.loads((baseline/'candidate_features/manifest.json').read_text())
    if not base_manifest['label_free'] or base_manifest['snapshot']!=ctx.fingerprint:
        raise ValueError('Development base features belong to another snapshot')
    cache_spec={'feature_code':model.metadata['feature_code_sha256'],'source_signature':signature,
      'candidates_sha256':candidate_hash,'base_feature_artifact':base_manifest['artifact_key']}
    feature_cache=root/'data/ranker_features'/ctx.fingerprint[:16]/digest(cache_spec)[:16]
    feature_cache.mkdir(parents=True,exist_ok=True)
    write_json(feature_cache/'manifest.json',cache_spec|{'cutoff_us':ctx.cutoff_us,'label_free':True})
    summaries=[]
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        for b in range(bc['buckets']):
            path=feature_cache/f'bucket_{b}.parquet'
            if not path.exists():
                view(con,'base',baseline/f'candidate_features/bucket_{b}.parquet')
                sql=transform_sql(con,ctx,entry['features'],item,Path(entry['features'])/f'ui/bucket_{b}.parquet')
                # Store numeric predictors as float32; identifiers remain typed metadata.
                fields=','.join(f'{name}::FLOAT {name}' for name in FEATURES)
                project=f'SELECT request_id,item_id,user_id,{fields} FROM ({sql}) ORDER BY request_id,item_id'
                rec.step(f'features_{b}',lambda s=project,p=path:copy_parquet(con,s,p))
            frame=rec.step(f'load_query_batch_{b}',lambda p=path:con.execute(f'SELECT * FROM {parquet(p)} ORDER BY request_id,item_id').fetchdf())
            scores=rec.step(f'score_query_batch_{b}',lambda:model.predict(frame,source_signature=signature,thread_count=c['score_threads']))
            ranked=ranked_frame(frame,scores)
            con.register('ranked_batch',ranked)
            copy_parquet(con,'SELECT * FROM ranked_batch ORDER BY request_id,rank',out/f'parts/bucket_{b}.parquet')
            if b==0:
                for name in FEATURES:
                    col=frame[name]
                    summaries.append({'feature':name,'sample_rows':len(frame),'missing_fraction':float(col.isna().mean()),
                      'median':float(col.median()) if col.notna().any() else None,'p90':float(col.quantile(.9)) if col.notna().any() else None})
            con.unregister('ranked_batch')
            del frame,scores,ranked
        view(con,'scored',out/'parts/*.parquet')
        view(con,'original',baseline/'candidates.parquet')
        checks=con.execute('''SELECT
          (SELECT count(*) FROM scored) scored_rows,
          (SELECT count(*) FROM original WHERE item_id IS NOT NULL) original_rows,
          (SELECT count(*) FROM scored s ANTI JOIN original o USING(request_id,item_id)) extra,
          (SELECT count(*) FROM original o ANTI JOIN scored s USING(request_id,item_id) WHERE o.item_id IS NOT NULL) missing''').fetchdf().to_dict('records')[0]
        if checks['extra'] or checks['missing'] or checks['scored_rows']!=checks['original_rows']:
            raise AssertionError('Reranking changed the frozen top-100 membership')
        copy_parquet(con,'''SELECT q.request_id,s.item_id,s.rank,s.score FROM queries q
          LEFT JOIN scored s ON s.request_id=q.request_id AND s.rank<=10 ORDER BY q.request_id,s.rank''',out/'final.parquet')
    pd.DataFrame(summaries).to_csv(report/f'{ctx.fold}_feature_profile_sample.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'feature_profile_sample.csv',index=False)
    scored_seconds=time.perf_counter()-start
    evaluated=rec.step('external_evaluate',lambda:evaluate(entry['context'],candidates=baseline/'candidates.parquet',final=out/'final.parquet',
      output=out/'evaluation',experiment_id='E05_CatBoostRanker',model_config={'model_key':model.metadata['key'],
      'schema':model.metadata['schema'],'source_signature':signature,'frozen_retrieval_key':entry['model_key']},seed=c['seed'],
      notes='Earlier snapshots only; unchanged E04 candidate membership; no development labels in fit/early stopping'))
    for metric in ['recall100_positive_macro','candidate_oracle_ndcg10_positive_macro']:
        if abs(evaluated['summary'][metric]-entry['metrics'][metric])>1e-12:
            raise AssertionError(f'Frozen retrieval diagnostic changed: {metric}')
    mem=psutil.Process().memory_info()
    result={'fold':ctx.fold,'context':entry['context'],'output':str(out),'baseline_output':str(baseline),
      'model_key':model.metadata['key'],'metrics':evaluated['summary'],'membership_checks':checks,
      'feature_cache':str(feature_cache),'feature_cache_provenance':cache_spec,
      'feature_and_scoring_seconds':scored_seconds,'evaluation_seconds':evaluated['elapsed_seconds'],
      'process_peak_ram_bytes':getattr(mem,'peak_wset',mem.rss)}
    write_json(out/'result.json',result)
    return result
