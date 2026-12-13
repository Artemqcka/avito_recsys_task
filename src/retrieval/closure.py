"""Freeze completed research, retain rejected variants, summarize fixed pools."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.io import write_json
from validation.metrics import IDCG


def freeze(root):
    root=Path(root);report=root/'reports/neural_retrieval'
    teachers=json.loads((report/'teacher_registry.json').read_text());a=teachers['A']['checkpoint']
    registry=json.loads((report/'source_registry.json').read_text())
    sources=[s for s in registry if s.get('sample_mod',1)==1 and s.get('checkpoint')==a]
    sources.sort(key=lambda s:s['fold'])
    if len(sources)!=2:raise ValueError('Both frozen A development sources required')
    current=json.loads((report/'causal_sources_mod1.json').read_text())
    if current and current[0]['checkpoint']!=a:
        write_json(report/'causal_rolling_C_sources.json',current)
        if (report/'E09_causal_results.json').exists():
            values=json.loads((report/'E09_causal_results.json').read_text())
            if values and values[0]['source']['checkpoint']!=a:write_json(report/'E09_causal_rolling_C_results.json',values)
    write_json(report/'causal_sources_mod1.json',sources)
    write_json(report/'causal_training.json',teachers['A'])
    all_evaluations=[]
    for path in (root/'data/neural_evaluations').glob('*/*/metrics.json'):
        r=json.loads(path.read_text());r['artifact_modified_ns']=path.stat().st_mtime_ns;all_evaluations.append(r)
    latest={}
    for r in sorted(all_evaluations,key=lambda r:r['artifact_modified_ns']):latest[r['source']['key']]=r
    selected=[latest[s['key']] for s in sources]
    write_json(report/'E09_causal_results.json',selected)
    write_json(report/'evaluation_registry.json',list(latest.values()))
    decision={'selected_neural_checkpoint':a,'selected_neural_encoder':'causal','selected_family':'A_frozen',
      'rejected_rolling_C_reason':'Later teacher reduced development union300 coverage on both folds; retain fixed early teacher.',
      'task06_teachers':{'train_d7':'A','train_d5':'A','dev_early':'A','dev_late':'A'},
      'pool_quotas':{'E04':100,'E07':50,'neural':150},'candidate_budget_upper_bound':300,
      'not_actual_new_ranker_ndcg':True,'architecture_selection_used_development_comparisons':True}
    write_json(report/'selection.json',decision)
    return selected


def summarize_pool(root):
    root=Path(root);report=root/'reports/neural_retrieval';neural=json.loads((report/'E09_causal_results.json').read_text())
    multi=json.loads((report/'E07_multi_anchor_results.json').read_text());outputs=[];segments=[]
    for n in neural:
        e=next(x for x in multi if x['fold']==n['fold']);a=pd.read_parquet(Path(n['output'])/'target_pairs.parquet')
        b=pd.read_parquet(Path(e['output'])/'target_pairs.parquet')[['request_id','item_id','source_rank']].rename(columns={'source_rank':'e07_rank'})
        pairs=a.merge(b,on=['request_id','item_id'],validate='one_to_one')
        if len(pairs)!=len(a):raise AssertionError('Target denominators changed')
        pairs['hit'] = pairs.base_rank.notna()|(pairs.e07_rank<=50)|(pairs.source_rank<=150)
        labels=pairs.groupby('request_id').size();hits=pairs.groupby('request_id').hit.sum()
        base=pairs.groupby('request_id').base_rank.count()/labels
        recall=hits/labels;oracle=np.array(IDCG)[np.minimum(10,hits)]/np.array(IDCG)[np.minimum(10,labels)]
        per=pd.DataFrame({'label_count':labels,'recall300':recall,'oracle300':oracle,'base_recall100':base})
        ctx=FoldContext.load(n['source']['context'])
        queries=pd.read_parquet(ctx.model_dir/'query_features.parquet');nq=len(queries)
        per=per.reset_index().merge(queries[['request_id','user_id']],on='request_id',validate='one_to_one')
        user=per.assign(delta=per.recall300-per.base_recall100).groupby('user_id').agg(delta=('delta','sum'),n=('delta','size'))
        rng=np.random.default_rng(2027);ix=rng.integers(0,len(user),size=(500,len(user)))
        boot=user.delta.to_numpy()[ix].sum(1)/user.n.to_numpy()[ix].sum(1)
        result={'fold':n['fold'],'queries':nq,'positive_queries':len(labels),'target_pairs':len(pairs),
          'recall300_positive_macro':float(recall.mean()),'oracle300_positive_macro':float(np.mean(oracle)),
          'recall300_all_zero_macro':float(recall.sum()/nq),'oracle300_all_zero_macro':float(np.sum(oracle)/nq),
          'new_target_pairs':int((pairs.hit&pairs.base_rank.isna()).sum()),'base_target_losses':int((~pairs.hit&pairs.base_rank.notna()).sum()),
          'no_retrieved_target_positive_queries':int((hits==0).sum()),
          'paired_user_bootstrap_delta_vs_base100':{'delta':float(recall.mean()-base.mean()),'interval95':np.quantile(boot,[.025,.975]).tolist(),'replicates':500},
          'quotas':[100,50,150],'pool_size':'<=300 after deduplication; no invalid padding or target injection'}
        seen=pairs.assign(seen=(pairs.own_views>0)|(pairs.own_favorite>0)).groupby('request_id').seen.any()
        for flag,name in [(False,'all targets unseen'),(True,'any previously seen target')]:
            mask=seen==flag
            segments.append({'fold':n['fold'],'segment':name,'positive_queries':int(mask.sum()),
              'recall300':float(recall[mask].mean()),'oracle300':float(np.asarray(oracle)[mask.to_numpy()].mean())})
        per.to_parquet(report/f'{n["fold"]}_selected_pool_per_query.parquet',index=False)
        outputs.append(result)
    write_json(report/'selected_pool_metrics.json',outputs);pd.DataFrame(segments).to_csv(report/'selected_pool_segments.csv',index=False)
    return outputs
