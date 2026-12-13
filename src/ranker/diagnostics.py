"""Post-evaluation diagnostics. Private labels are used only in this layer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from baseline.diagnostics import paired_bootstrap
from validation import FoldContext
from validation.io import copy_parquet, parquet, view, write_json
from .features import FEATURES
from .model import MessageRanker


def run(root):
    root=Path(root);out=root/'reports/ranker'
    results=json.loads((out/'results.json').read_text())
    baseline=json.loads((root/'reports/baseline/results.json').read_text())
    model=json.loads((out/'model.json').read_text())
    comparisons=[];bootstrap={};segments=[];failures=[];taxonomy=[]
    for result in results:
        fold=result['fold'];ctx=FoldContext.load(result['context']);pred=Path(result['output'])
        refs={r['experiment']:r for r in baseline if r['fold']==fold}
        fold_out=out/fold;fold_out.mkdir(exist_ok=True)
        with ctx.open(memory=model['config']['memory'],threads=model['config']['threads']) as con:
            for name in ['E02_history','E04_hybrid']:
                ref=refs[name];m=result['metrics'];b=ref['metrics']
                comparisons.append({'fold':fold,'reference':name,**m,
                  'ndcg_reference':b['ndcg10_positive_macro'],
                  'gain_absolute':m['ndcg10_positive_macro']-b['ndcg10_positive_macro'],
                  'gain_relative':m['ndcg10_positive_macro']/b['ndcg10_positive_macro']-1,
                  'remaining_ranking_headroom':m['candidate_oracle_ndcg10_positive_macro']-m['ndcg10_positive_macro']})
                bootstrap[f'{fold}/E05_minus_{name}']=paired_bootstrap(con,ref['output'],pred,model['config']['seed'])
            view(con,'new',pred/'evaluation/per_query.parquet')
            view(con,'old',Path(refs['E04_hybrid']['output'])/'evaluation/per_query.parquet')
            view(con,'label_info',root/f'reports/baseline/{fold}/label_diagnostics.parquet')
            cache=Path(result.get('feature_cache',str(root/'data/ranker_features'/ctx.fingerprint[:16]/model['feature_code_sha256'][:12])))
            view(con,'features',cache/'bucket_*.parquet')
            # Projection/join touches a fixed frozen pool; the result is at most
            # the number of eligible target-query pairs, not 50M candidate rows.
            con.execute('''CREATE TEMP TABLE target_features AS SELECT f.request_id,f.item_id,
              f.has_personal,f.has_directional,f.has_popularity,f.source_count,f.prior_seen,
              f.global_view_users FROM features f JOIN label_info l USING(request_id,item_id)''')
            view(con,'scores',pred/'parts/*.parquet')
            con.execute('''CREATE TEMP TABLE target_details AS SELECT l.*,s.rank model_rank,s.score,
              f.has_personal,f.has_directional,f.has_popularity FROM label_info l
              LEFT JOIN target_features f USING(request_id,item_id)
              LEFT JOIN scores s USING(request_id,item_id)''')
            copy_parquet(con,'SELECT * FROM target_details ORDER BY request_id,item_id',fold_out/'target_diagnostics.parquet')
            con.execute('''CREATE TEMP TABLE dimensions AS SELECT request_id,
              CASE WHEN bool_or(own_views>0 OR own_favorite>0) THEN 'any previously seen target' ELSE 'all targets unseen' END prior_personal,
              CASE WHEN bool_or(cold_global) THEN 'any globally cold target'
                WHEN bool_or(target_view_users<=5) THEN 'any target <=5 viewers' ELSE 'all targets >5 viewers' END target_support,
              CASE WHEN bool_or(coalesce(has_personal,0)>0) AND bool_or(coalesce(has_directional,0)>0) THEN 'personal + directional target evidence'
                WHEN bool_or(coalesce(has_personal,0)>0) THEN 'personal target evidence'
                WHEN bool_or(coalesce(has_directional,0)>0) THEN 'directional target evidence'
                WHEN bool_or(model_rank IS NOT NULL) THEN 'popularity only target evidence' ELSE 'no retrieved target' END target_source
              FROM target_details GROUP BY 1''')
            for dimension in ['prior_personal','target_support','target_source']:
                rows=con.execute(f'''SELECT d.{dimension} segment,count(*) positive_queries,
                  avg(n.ndcg10) ndcg_model,avg(o.ndcg10) ndcg_e04,avg(n.ndcg10-o.ndcg10) delta,
                  avg(n.recall10) recall10,avg(n.recall100) recall100,
                  avg(n.candidate_oracle_ndcg10) oracle
                  FROM new n JOIN old o USING(request_id) JOIN dimensions d USING(request_id)
                  WHERE n.label_count>0 GROUP BY 1 ORDER BY 1''').fetchdf().to_dict('records')
                segments.extend({'fold':fold,'dimension':dimension,**r} for r in rows)
            # Candidate-count segments include every development request.
            count_rows=con.execute('''SELECT CASE WHEN n.candidate_length<10 THEN '<10'
                WHEN n.candidate_length<100 THEN '10-99' ELSE '100' END segment,
                count(*) queries,count(*) FILTER(WHERE n.label_count>0) positive_queries,
                avg(n.ndcg10) ndcg_model,avg(o.ndcg10) ndcg_e04,avg(n.ndcg10-o.ndcg10) delta,
                avg(n.recall10) recall10,avg(n.recall100) recall100,avg(n.candidate_oracle_ndcg10) oracle
              FROM new n JOIN old o USING(request_id) GROUP BY 1 ORDER BY 1''').fetchdf().to_dict('records')
            segments.extend({'fold':fold,'dimension':'candidate_count',**r} for r in count_rows)
            tax=con.execute('''SELECT count(*) target_pairs,
              count(*) FILTER(WHERE model_rank IS NULL) not_retrieved,
              count(*) FILTER(WHERE model_rank>10) retrieved_below_top10,
              count(*) FILTER(WHERE model_rank<=10) retrieved_top10,
              count(*) FILTER(WHERE hybrid_rank<=10) e04_top10,
              count(*) FILTER(WHERE hybrid_rank>10 AND model_rank<=10) promoted_to_top10,
              count(*) FILTER(WHERE hybrid_rank<=10 AND model_rank>10) demoted_from_top10,
              count(*) FILTER(WHERE model_rank IS NULL AND (own_views>0 OR own_favorite>0)) missed_seen,
              count(*) FILTER(WHERE model_rank IS NULL AND cold_global) missed_cold
              FROM target_details''').fetchdf().to_dict('records')[0]
            taxonomy.append({'fold':fold,**tax})
            for order,kind in [('ASC','largest losses'),('DESC','largest gains')]:
                cases=con.execute(f'''SELECT n.request_id,n.user_id,n.label_count,n.ndcg10 model_ndcg,
                  o.ndcg10 e04_ndcg,n.ndcg10-o.ndcg10 delta,d.prior_personal,d.target_support,d.target_source
                  FROM new n JOIN old o USING(request_id) JOIN dimensions d USING(request_id)
                  WHERE n.label_count>0 ORDER BY delta {order},n.request_id LIMIT 10''').fetchdf().to_dict('records')
                failures.extend({'fold':fold,'kind':kind,**r} for r in cases)
        old_segments=pd.read_csv(Path(refs['E04_hybrid']['output'])/'evaluation/segments.csv')
        new_segments=pd.read_csv(pred/'evaluation/segments.csv')
        merged=new_segments.merge(old_segments,on=['dimension','segment'],suffixes=('_new','_old'))
        for r in merged.to_dict('records'):
            segments.append({'fold':fold,'dimension':r['dimension'],'segment':r['segment'],
              'queries':r['queries_new'],'positive_queries':r['positive_queries_new'],
              'ndcg_model':r['ndcg10_positive_macro_new'],'ndcg_e04':r['ndcg10_positive_macro_old'],
              'delta':r['ndcg10_positive_macro_new']-r['ndcg10_positive_macro_old'],
              'recall10':r['recall10_positive_macro_new'],'recall100':r['recall100_positive_macro_new'],
              'oracle':r['candidate_oracle_ndcg10_positive_macro_new']})
    pd.DataFrame(comparisons).to_csv(out/'comparisons.csv',index=False)
    pd.DataFrame(segments).to_csv(out/'segments.csv',index=False)
    pd.DataFrame(failures).to_csv(out/'failure_cases.csv',index=False)
    pd.DataFrame(taxonomy).to_csv(out/'target_taxonomy.csv',index=False)
    write_json(out/'paired_bootstrap.json',bootstrap)
    # Full supervised group distribution; development profiles are a fixed,
    # label-independent user hash bucket, not a positive-query sample.
    distributions=[]
    training_groups=[]
    for dataset in model['training_datasets']:
        frame=pd.read_parquet(dataset['rows'],columns=FEATURES+['request_id','item_id','label','full_target_count'])
        groups=frame.groupby('request_id',sort=False).agg(candidates=('label','size'),retrieved_positives=('label','sum'),
          full_targets=('full_target_count','first'))
        for column in ['candidates','retrieved_positives','full_targets']:
            training_groups.append({'cutoff_us':dataset['cutoff_us'],'statistic':column,
              'median':groups[column].median(),'p90':groups[column].quantile(.9),
              'p99':groups[column].quantile(.99),'maximum':groups[column].max()})
        for name in FEATURES:
            col=frame[name]
            distributions.append({'population':f'train_cutoff_{dataset["cutoff_us"]}',
              'feature':name,'sample_rows':len(frame),'missing_fraction':float(col.isna().mean()),
              'median':float(col.median()) if col.notna().any() else None,
              'p90':float(col.quantile(.9)) if col.notna().any() else None})
    for r in results:
        profile=pd.read_csv(Path(r['output'])/'feature_profile_sample.csv')
        distributions.extend({'population':r['fold']+'_hash_bucket_0',**x} for x in profile.to_dict('records'))
    pd.DataFrame(distributions).to_csv(out/'feature_distributions.csv',index=False)
    pd.DataFrame(training_groups).to_csv(out/'training_group_distributions.csv',index=False)
    saved=MessageRanker.load(model['model_dir'])
    sample=frame.iloc[:2048].copy()
    scores=saved.predict(sample,source_signature=model['source_signature'],thread_count=1)
    sample['label']=1-sample['label'];sample['item_id']=-sample['item_id']
    sample['request_id']='changed';sample['user_id']=123
    isolated=saved.predict(sample,source_signature=model['source_signature'],thread_count=1)
    batched=np.concatenate([saved.predict(chunk,source_signature=model['source_signature'],thread_count=1)
      for chunk in np.array_split(sample,3)])
    np.testing.assert_array_equal(scores,isolated)
    np.testing.assert_array_equal(scores,batched)
    write_json(out/'saved_model_checks.json',{'rows':len(sample),'changed_labels_and_ids_preserve_scores':True,
      'batch_and_whole_frame_scores_identical':True,'schema_version':model['schema']['version']})
    robust=len(results)==2 and all(v['interval95'][0]>0 for v in bootstrap.values())
    write_json(out/'decision.json',{'robust_improvement_vs_E02_and_E04':robust,
      'preferred_model':'E05_CatBoostRanker' if robust else 'review both folds; preserve E02 fallback',
      'development_labels_used_for_training_or_early_stopping':False,
      'segment_definitions':'Target-based dimensions use future labels for post-hoc diagnostics only; positive query groups may mix target types.',
      'bootstrap_dependence':'User clusters within each fold; folds and historical windows overlap, so fold results are not independent.',
      'importance_caution':'PredictionValuesChange is descriptive, correlated features are not causal effects.'})
    return comparisons
