"""Arbitrary-K retrieval diagnostics using the existing strict eligibility validator.

Only this evaluation layer reads development labels. It does not modify the
original top-100/final-10 evaluator or any baseline artifact.
"""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from validation import FoldContext
from validation.evaluate import load_predictions
from validation.io import copy_parquet,digest,file_hash,parquet,view,write_json
from validation.metrics import IDCG,DISCOUNTS
from .common import config


def validate_streamed(ctx,path,c,out,sample_mod=1):
    """Run the unchanged validator on disjoint query-complete writer batches.

    Distinct-item checks on 150M rows exceed the original 1.6GB budget. Native
    neural parquet row groups are query-complete; intersections across batches
    are rejected, and global query membership is checked independently.
    """
    reader=pq.ParquetFile(path);seen=set();batches=0;temporary=Path(out)/'validation_chunk.parquet'
    start=0
    while start<reader.num_row_groups:
        end=start;rows=0
        while end<reader.num_row_groups and rows<2_500_000:
            rows+=reader.metadata.row_group(end).num_rows;end+=1
        table=reader.read_row_groups(list(range(start,end)),columns=['request_id','item_id','rank','score'])
        requests=set(table.column('request_id').unique().to_pylist())
        if requests&seen:raise AssertionError('A query is repeated or split across validation batches')
        seen.update(requests);pq.write_table(table,temporary,compression='zstd');del table
        with ctx.open(memory=c['memory'],threads=1) as con:
            full=parquet(ctx.model_dir/'queries.parquet');chunk=parquet(temporary)
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT q.* FROM {full} q SEMI JOIN {chunk} p USING(request_id) WHERE hash(q.user_id)%{sample_mod}=0')
            # The validator only looks up batch candidate IDs. Semijoin pruning
            # preserves the exact original universe/metadata for those IDs.
            con.execute(f'CREATE OR REPLACE TEMP VIEW catalog AS SELECT c.* FROM {parquet(ctx.model_dir/"catalog.parquet")} c SEMI JOIN (SELECT DISTINCT item_id FROM {chunk}) p USING(item_id)')
            check=load_predictions(con,temporary,'validated',c['search_k'])
            if check['missing_requests']:raise AssertionError('A validation batch omitted requests')
        temporary.unlink();batches+=1;start=end
    with ctx.open(memory='800MB',threads=1) as con:
        expected=set(con.execute(f'SELECT request_id FROM queries WHERE hash(user_id)%{sample_mod}=0').fetchnumpy()['request_id'])
    if seen!=expected:raise AssertionError('Global source query membership mismatch')
    return {'path':str(path),'sha256':file_hash(path),'missing_requests':0,'limit':c['search_k'],
      'query_complete_batches':batches,'queries':len(seen),'validator':'unchanged validation.load_predictions in bounded batches'}


def source_file(ctx,source,c):
    path=Path(source['path'])
    if '*' not in str(path):return path
    merged=Path(source['root'])/'candidates.parquet'
    if not merged.exists():
        with ctx.open(memory=c['memory'],threads=c['threads']) as con:
            copy_parquet(con,f'SELECT * FROM {parquet(path)}',merged)
    return merged


def bootstrap(con,metric,reference,seed):
    users=con.execute(f'''SELECT user_id,sum({metric}-{reference}) delta,count(*) n
      FROM per_query WHERE label_count>0 GROUP BY 1 ORDER BY 1''').fetchdf()
    rng=np.random.default_rng(seed);d=users.delta.to_numpy();n=users.n.to_numpy()
    ix=rng.integers(0,len(users),size=(500,len(users)))
    values=d[ix].sum(1)/n[ix].sum(1)
    return {'delta':float(d.sum()/n.sum()),'interval95':np.quantile(values,[.025,.975]).tolist(),
      'user_clusters':len(users),'replicates':500,'seed':seed}


def evaluate_source(root,source,baseline):
    root=Path(root);c=config(root);ctx=FoldContext.load(source['context'])
    if ctx.fold not in ['dev_early','dev_late']:raise PermissionError('Development evaluation only')
    source_path=source_file(ctx,source,c)
    key=digest({'source':source['key'],'evaluation_code':file_hash(__file__),'baseline':baseline['model_key']})
    out=root/'data/neural_evaluations'/ctx.fold/key[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():return json.loads((out/'metrics.json').read_text())
    start=time.perf_counter();base=Path(baseline['output'])
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        sample_mod=source.get('sample_mod',1)
        if sample_mod>1:
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM {parquet(ctx.model_dir/"queries.parquet")} WHERE hash(user_id)%{sample_mod}=0')
            con.execute(f'CREATE OR REPLACE TEMP VIEW query_features AS SELECT * FROM {parquet(ctx.model_dir/"query_features.parquet")} WHERE hash(user_id)%{sample_mod}=0')
        if source.get('encoder'):
            checked=validate_streamed(ctx,source_path,c,out,sample_mod)
            view(con,'source',source_path)
        else:checked=load_predictions(con,source_path,'source',c['search_k'])
        if checked['missing_requests']:raise AssertionError('Source silently omitted queries')
        view(con,'base',base/'candidates.parquet')
        if sample_mod>1:
            con.execute(f'CREATE OR REPLACE TEMP VIEW base AS SELECT b.* FROM {parquet(base/"candidates.parquet")} b SEMI JOIN queries q USING(request_id)')
        view(con,'personal',Path(baseline['natives'])/'personal/*.parquet')
        view(con,'labels',ctx.model_dir.parent/'private/labels.parquet')
        if sample_mod>1:
            con.execute(f'CREATE OR REPLACE TEMP VIEW labels AS SELECT l.* FROM {parquet(ctx.model_dir.parent/"private/labels.parquet")} l SEMI JOIN queries q USING(request_id)')
        view(con,'label_info',root/f'reports/baseline/{ctx.fold}/label_diagnostics.parquet')
        con.execute('CREATE TEMP TABLE evaluation_positive_requests AS SELECT DISTINCT request_id FROM labels')
        # Fixed-budget experiment: preserve E04 personal candidates, then up to
        # 40 new native ranks, then remaining E04 items. No learned score reuse.
        con.execute(f'''CREATE TEMP VIEW fixed100 AS WITH stacked AS(
          SELECT b.request_id,b.item_id,b.rank base_rank,NULL::BIGINT source_rank,
            (p.item_id IS NOT NULL)::INT personal FROM base b LEFT JOIN personal p USING(request_id,item_id)
            WHERE b.item_id IS NOT NULL AND EXISTS(SELECT 1 FROM evaluation_positive_requests q WHERE q.request_id=b.request_id)
          UNION ALL SELECT s.request_id,s.item_id,NULL::BIGINT,s.rank,0 FROM source s
            SEMI JOIN evaluation_positive_requests q USING(request_id) WHERE s.rank<={c['fusion_new_quota']}),
          unique_items AS(SELECT request_id,item_id,min(base_rank) base_rank,min(source_rank) source_rank,max(personal) personal
            FROM stacked GROUP BY 1,2),ordered AS(SELECT *,row_number() OVER(PARTITION BY request_id ORDER BY
              CASE WHEN personal=1 THEN 0 WHEN source_rank IS NOT NULL THEN 1 ELSE 2 END,
              CASE WHEN personal=1 THEN base_rank WHEN source_rank IS NOT NULL THEN source_rank ELSE base_rank END,item_id) rank
            FROM unique_items) SELECT request_id,item_id,rank FROM ordered WHERE rank<=100''')
        # Join after the window; targets never participate in candidate ranking.
        con.execute('''CREATE TEMP TABLE fused_hits AS SELECT f.request_id,f.item_id,f.rank
          FROM fixed100 f JOIN labels l ON l.request_id=f.request_id AND l.target_item_id=f.item_id''')
        con.execute('CREATE TEMP TABLE label_keys AS SELECT request_id,target_item_id item_id FROM labels')
        con.execute('CREATE TEMP TABLE base_hits AS SELECT b.request_id,b.item_id,b.rank FROM base b JOIN label_keys l USING(request_id,item_id)')
        con.execute('CREATE TEMP TABLE source_hits AS SELECT s.request_id,s.item_id,s.rank FROM source s JOIN label_keys l USING(request_id,item_id)')
        con.execute('''CREATE TEMP TABLE target_pairs AS SELECT l.request_id,l.item_id,
          b.rank base_rank,s.rank source_rank,f.rank fused_rank,
          i.own_views,i.own_favorite,i.cold_global,i.target_view_users
          FROM label_keys l LEFT JOIN base_hits b USING(request_id,item_id)
          LEFT JOIN source_hits s USING(request_id,item_id)
          LEFT JOIN fused_hits f USING(request_id,item_id)
          JOIN label_info i USING(request_id,item_id)''')
        variants={
          'base100':'base_rank IS NOT NULL',
          'native100':'source_rank<=100','native200':'source_rank<=200','native300':'source_rank<=300',
          'union200':'base_rank IS NOT NULL OR source_rank<=100',
          'union300':'base_rank IS NOT NULL OR source_rank<=200',
          'fixed100':'fused_rank IS NOT NULL'}
        hits=','.join(f'count(*) FILTER(WHERE {condition}) hits_{name}' for name,condition in variants.items())
        con.execute(f'''CREATE TEMP TABLE hit_counts AS SELECT request_id,count(*) label_count,{hits},
          bool_or(own_views>0 OR own_favorite>0) seen,bool_or(cold_global) cold,
          bool_or(target_view_users<=5) rare FROM target_pairs GROUP BY 1''')
        expr=[]
        for name in variants:
            expr.extend([f'CASE WHEN h.label_count>0 THEN h.hits_{name}*1.0/h.label_count END recall_{name}',
              f'CASE WHEN h.label_count>0 THEN list_extract({str(IDCG)},least(10,h.hits_{name})+1)/list_extract({str(IDCG)},least(10,h.label_count)+1) END oracle_{name}',
              f'CASE WHEN h.label_count>0 THEN (h.hits_{name}>0)::INT END hitrate_{name}'])
        con.execute('CREATE TEMP TABLE per_query AS SELECT q.*,coalesce(h.label_count,0) label_count,h.seen,h.cold,h.rare,'+
          ','.join(expr)+' FROM query_features q LEFT JOIN hit_counts h USING(request_id)')
        totals=con.execute('SELECT count(*) queries,count(*) FILTER(WHERE label_count>0) positive_queries FROM per_query').fetchdf().to_dict('records')[0]
        metrics=[]
        for name in variants:
            stats=con.execute(f'''SELECT avg(recall_{name}) recall_positive_macro,avg(coalesce(recall_{name},0)) recall_all_zero_macro,
              avg(oracle_{name}) oracle_ndcg10_positive_macro,avg(coalesce(oracle_{name},0)) oracle_ndcg10_all_zero_macro,
              avg(hitrate_{name}) hitrate_positive_macro,count(*) FILTER(WHERE label_count>0 AND hitrate_{name}=0) positive_queries_no_target
              FROM per_query''').fetchdf().to_dict('records')[0]
            metrics.append({'pool':name,**totals,**stats})
        increments=con.execute('''SELECT count(*) label_pairs,
          count(*) FILTER(WHERE base_rank IS NOT NULL) base_target_pairs,
          count(*) FILTER(WHERE source_rank<=100 AND base_rank IS NULL) new_pairs_native100,
          count(*) FILTER(WHERE source_rank<=200 AND base_rank IS NULL) new_pairs_native200,
          count(*) FILTER(WHERE source_rank<=300 AND base_rank IS NULL) new_pairs_native300,
          count(DISTINCT item_id) FILTER(WHERE source_rank<=100 AND base_rank IS NULL) distinct_new_item_ids_native100,
          count(*) FILTER(WHERE fused_rank IS NOT NULL AND base_rank IS NULL) added_pairs_fixed100,
          count(*) FILTER(WHERE fused_rank IS NULL AND base_rank IS NOT NULL) lost_pairs_fixed100,
          count(*) FILTER(WHERE fused_rank IS NULL AND base_rank IS NOT NULL AND (own_views>0 OR own_favorite>0)) lost_personal_target_pairs,
          count(*) FILTER(WHERE (base_rank IS NOT NULL OR source_rank<=100) AND fused_rank IS NULL) union200_pairs_lost_to_fixed100
          FROM target_pairs''').fetchdf().to_dict('records')[0]
        segment=[]
        dims={'prior_personal':"CASE WHEN seen THEN 'any previously seen target' ELSE 'all targets unseen' END",
          'target_support':"CASE WHEN cold THEN 'any globally cold target' WHEN rare THEN 'any target <=5 viewers' ELSE 'all targets >5 viewers' END",
          'anchor_support':"CASE WHEN anchor_support<=5 THEN '<=5' WHEN anchor_support<=20 THEN '6-20' ELSE '>20' END",
          'user_activity':"CASE WHEN user_events<20 THEN '<20' WHEN user_events<100 THEN '20-99' ELSE '100+' END"}
        for dimension,expression in dims.items():
            for name in variants:
                rows=con.execute(f'''SELECT {expression} segment,count(*) positive_queries,avg(recall_{name}) recall,
                  avg(oracle_{name}) oracle FROM per_query WHERE label_count>0 GROUP BY 1 ORDER BY 1''').fetchdf().to_dict('records')
                segment.extend({'dimension':dimension,'pool':name,**r} for r in rows)
        copy_parquet(con,'SELECT * FROM per_query ORDER BY request_id',out/'per_query.parquet')
        copy_parquet(con,'SELECT * FROM target_pairs ORDER BY request_id,item_id',out/'target_pairs.parquet')
        pair_segments=[]
        for dimension,expression in {
            'prior_interaction':"CASE WHEN own_views>0 OR own_favorite>0 THEN 'seen' ELSE 'unseen' END",
            'global_cold':"CASE WHEN cold_global THEN 'cold' ELSE 'observed' END",
            'rare':"CASE WHEN target_view_users<=5 THEN '<=5 viewers' ELSE '>5 viewers' END"}.items():
            values=con.execute(f'''SELECT {expression} segment,count(*) target_pairs,
              count(*) FILTER(WHERE base_rank IS NOT NULL) base_hits,
              count(*) FILTER(WHERE source_rank<=100) native100_hits,
              count(*) FILTER(WHERE source_rank<=200) native200_hits,
              count(*) FILTER(WHERE source_rank<=300) native300_hits,
              count(*) FILTER(WHERE fused_rank IS NOT NULL) fixed100_hits
              FROM target_pairs GROUP BY 1 ORDER BY 1''').fetchdf().to_dict('records')
            pair_segments.extend({'dimension':dimension,**v} for v in values)
        uncertainty={name:bootstrap(con,name,'recall_base100',c['seed']) for name in ['recall_fixed100','recall_union200','recall_union300']}
        counts=con.execute('SELECT count(item_id) rows,count(DISTINCT request_id) FILTER(WHERE item_id IS NOT NULL) native_requests FROM source').fetchdf().to_dict('records')[0]
    result={'fold':ctx.fold,'experiment':source['experiment'],'source':source,'output':str(out),'metrics':metrics,
      'incremental':increments,'source_coverage':counts,'paired_user_bootstrap':uncertainty,
      'strict_prediction_validation':checked,'seconds':time.perf_counter()-start,
      'notes':'Oracle is not achieved NDCG. union200/300 are deduplicated E04(100)+native(100/200), so actual size can be below budget.'}
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);pd.DataFrame(segment).to_csv(out/'segments.csv',index=False)
    pd.DataFrame(pair_segments).to_csv(out/'pair_segments.csv',index=False)
    write_json(out/'metrics.json',result)
    return result
