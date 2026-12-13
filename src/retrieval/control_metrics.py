"""Exact same-budget control metrics with bounded query-local evaluation.

All positive groups are scored; empty groups are retained in the zero-filled
denominator. Labels scope evaluation work only, never scores, items or ranking.
"""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.eligibility import eligible_sql
from validation.io import parquet,view,write_json,copy_parquet,file_hash
from validation.metrics import IDCG
from .common import development


def run(root):
    root=Path(root);result=[]
    for entry in development(root):
        ctx=FoldContext.load(entry['context']);start=time.perf_counter()
        output=root/f'reports/neural_retrieval/{ctx.fold}_expanded_control_metrics.json'
        if output.exists() and json.loads(output.read_text()).get('producer_code')==file_hash(__file__):
            result.append(json.loads(output.read_text()));continue
        with ctx.open(memory='1100MB',threads=1) as con:
            labels=pd.read_parquet(ctx.model_dir.parent/'private/labels.parquet')
            con.register('label_ids',labels)
            con.execute('CREATE TEMP TABLE all_queries AS SELECT * FROM query_features')
            nq=con.execute('SELECT count(*) FROM all_queries').fetchone()[0]
            con.execute('CREATE TEMP TABLE positive_ids AS SELECT DISTINCT request_id FROM label_ids')
            for name,path in [('old',Path(entry['output'])/'candidates.parquet'),
              ('personal',Path(entry['natives'])/'personal/*.parquet'),('directed',Path(entry['natives'])/'directional/*.parquet')]:
                con.execute(f'CREATE TEMP TABLE {name} AS SELECT s.* FROM {parquet(path)} s SEMI JOIN positive_ids p USING(request_id)')
            pools=list((root/'data/neural_controls'/ctx.fold).glob('*/popularity_pool.parquet'))
            if not pools:
                directory=root/'data/neural_controls'/ctx.fold/'metrics_only';directory.mkdir(parents=True,exist_ok=True)
                view(con,'support',Path(entry['features'])/'item_support.parquet')
                con.execute('CREATE TEMP TABLE limits AS SELECT microcat_id,region_id,max(pool_size-1-eligible_pool_size)+301 fetch_limit FROM all_queries GROUP BY 1,2')
                copy_parquet(con,'''SELECT c.item_id,c.microcat_id,c.region_id,coalesce(s.weighted_support,0) pop_score,
                  row_number() OVER(PARTITION BY c.microcat_id,c.region_id ORDER BY coalesce(s.weighted_support,0) DESC,c.item_id) pool_rank
                  FROM catalog c JOIN limits l USING(microcat_id,region_id) LEFT JOIN support s USING(item_id) QUALIFY pool_rank<=l.fetch_limit''',directory/'popularity_pool.parquet')
                pools=[directory/'popularity_pool.parquet']
            pool=max(pools,key=lambda p:p.stat().st_mtime);view(con,'pool',pool)
            con.execute(f'CREATE OR REPLACE TEMP VIEW catalog AS SELECT c.* FROM {parquet(ctx.model_dir/"catalog.parquet")} c SEMI JOIN pool p USING(item_id)')
            requests=sorted(labels.request_id.unique());hits=[];counts=[]
            for first in range(0,len(requests),128):
                con.register('batch_ids',pd.DataFrame({'request_id':requests[first:first+128]}))
                con.execute('CREATE OR REPLACE TEMP VIEW queries AS SELECT q.* FROM all_queries q SEMI JOIN batch_ids b USING(request_id)')
                con.execute('''CREATE OR REPLACE TEMP VIEW pairs AS SELECT q.request_id,p.item_id,p.pop_score
                  FROM queries q JOIN pool p USING(microcat_id,region_id) WHERE p.pool_rank<=q.pool_size-1-q.eligible_pool_size+301''')
                con.execute(f'''CREATE OR REPLACE TEMP VIEW expanded_pop AS SELECT *,row_number() OVER(PARTITION BY request_id
                  ORDER BY pop_score DESC,item_id) rank FROM ({eligible_sql()}) QUALIFY rank<=300''')
                con.execute('''CREATE OR REPLACE TEMP TABLE ranked AS WITH stacked AS(
                  SELECT p.request_id,p.item_id,3./(20+p.rank) contribution FROM personal p SEMI JOIN queries q USING(request_id)
                  UNION ALL SELECT p.request_id,p.item_id,2./(20+p.rank) FROM directed p SEMI JOIN queries q USING(request_id)
                  UNION ALL SELECT request_id,item_id,.5/(20+rank) FROM expanded_pop),
                  fused AS(SELECT request_id,item_id,sum(contribution) rrf FROM stacked GROUP BY 1,2)
                  SELECT f.request_id,f.item_id,row_number() OVER(PARTITION BY f.request_id ORDER BY
                    (o.rank IS NULL),o.rank,f.rrf DESC,f.item_id) expanded_rank FROM fused f LEFT JOIN old o USING(request_id,item_id)
                  QUALIFY expanded_rank<=300''')
                hits.extend(con.execute('''SELECT r.request_id,r.item_id,r.expanded_rank FROM ranked r JOIN label_ids l
                  ON l.request_id=r.request_id AND l.target_item_id=r.item_id''').fetchall())
                counts.extend(con.execute('SELECT request_id,count(*) n FROM ranked GROUP BY 1').fetchall())
        pairs=pd.DataFrame(hits,columns=['request_id','item_id','rank']);lc=labels.groupby('request_id').size()
        per=pd.DataFrame({'label_count':lc});rows=[]
        for k in [100,200,300]:
            h=pairs[pairs['rank']<=k].groupby('request_id').size().reindex(lc.index,fill_value=0)
            recall=h/lc;oracle=np.array(IDCG)[np.minimum(10,h)]/np.array(IDCG)[np.minimum(10,lc)]
            per[f'recall{k}']=recall;per[f'oracle{k}']=oracle
            rows.append({'k':k,'recall_positive_macro':float(recall.mean()),'oracle_ndcg10_positive_macro':float(oracle.mean()),
              'recall_all_zero_macro':float(recall.sum()/nq),'queries':nq,'positive_queries':len(lc),'target_hits':int(h.sum())})
        path=root/f'reports/neural_retrieval/{ctx.fold}_expanded_control_per_query.parquet';per.reset_index().to_parquet(path,index=False)
        item={'fold':ctx.fold,'metrics':rows,'seconds':time.perf_counter()-start,'positive_query_pool_mean':float(np.mean([n for _,n in counts])),
          'producer_code':file_hash(__file__),
          'policy':'E04 top100 preserved; unchanged personal/directed RRF plus popularity extended to300; bounded refill',
          'evaluation':'Exact all-positive query-local computation, all original queries in all-zero denominator; no full-population candidate file was materialized',
          'no_labels_in_scores_or_order':True,'per_query':str(path),'full_population_materialization_failed_memory':True}
        write_json(output,item);result.append(item)
    write_json(root/'reports/neural_retrieval/expanded_control_metrics.json',result)
    return result
