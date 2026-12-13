"""Fair E04-only 300-candidate control, with extended cutoff-safe popularity."""
import json
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from validation import FoldContext
from validation.eligibility import eligible_sql
from validation.io import Recorder,copy_parquet,digest,file_hash,parquet,view,write_json
from ranker.data import guard_source
from .common import config


def append_query_complete(path,writer):
    carry=None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=262144):
        table=pa.Table.from_batches([batch])
        if carry is not None:table=pa.concat_tables([carry,table])
        names=table.column('request_id').to_numpy(zero_copy_only=False)
        cut=int(np.searchsorted(names,names[-1],side='left'))
        if cut:writer.write_table(table.slice(0,cut),row_group_size=cut)
        carry=table.slice(cut)
    if carry is not None and len(carry):writer.write_table(carry,row_group_size=len(carry))


def generate(root,entry):
    root=Path(root);c=config(root);ctx=FoldContext.load(entry['context'])
    bc=json.loads((root/'configs/baseline.json').read_text());guard_source(entry,ctx,bc,root)
    key=digest({'snapshot':ctx.fingerprint,'base':entry['model_key'],'config':bc,'K':300,'code':file_hash(__file__)})
    out=root/'data/neural_controls'/ctx.fold/key[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return json.loads((out/'manifest.json').read_text())
    rec=Recorder(root/f'reports/neural_retrieval/{ctx.fold}_expanded_control_log.json');start=time.perf_counter()
    with ctx.open(memory='1500MB',threads=1) as con:
        view(con,'support',Path(entry['features'])/'item_support.parquet')
        con.execute('CREATE TEMP TABLE all_queries AS SELECT q.*,f.pool_size,f.eligible_pool_size FROM queries q JOIN query_features f USING(request_id)')
        con.execute('CREATE TEMP TABLE limits AS SELECT microcat_id,region_id,max(pool_size-1-eligible_pool_size)+301 fetch_limit FROM all_queries GROUP BY 1,2')
        sql='''SELECT c.item_id,c.microcat_id,c.region_id,coalesce(s.weighted_support,0) pop_score,
          row_number() OVER(PARTITION BY c.microcat_id,c.region_id ORDER BY coalesce(s.weighted_support,0) DESC,c.item_id) pool_rank
          FROM catalog c JOIN limits l USING(microcat_id,region_id) LEFT JOIN support s USING(item_id) QUALIFY pool_rank<=l.fetch_limit'''
        rec.step('extended_popularity_pool',lambda:copy_parquet(con,sql,out/'popularity_pool.parquet'))
        view(con,'pool',out/'popularity_pool.parquet')
        con.execute(f'CREATE OR REPLACE TEMP VIEW catalog AS SELECT c.* FROM {parquet(ctx.model_dir/"catalog.parquet")} c SEMI JOIN pool p USING(item_id)')
        writer=None;temporary=out/'candidates.building.parquet'
        try:
            for b in range(32):
                con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM all_queries WHERE hash(user_id)%32={b}')
                con.execute('''CREATE OR REPLACE TEMP VIEW pairs AS SELECT q.request_id,p.item_id,p.pop_score,p.pool_rank
                  FROM queries q JOIN pool p USING(microcat_id,region_id) WHERE p.pool_rank<=q.pool_size-1-q.eligible_pool_size+301''')
                con.execute(f'''CREATE OR REPLACE TEMP VIEW expanded_pop AS SELECT *,row_number() OVER(
                  PARTITION BY request_id ORDER BY pop_score DESC,item_id) rank FROM ({eligible_sql()}) QUALIFY rank<=300''')
                for name,path in [('old',Path(entry['output'])/f'parts/bucket_{b}.parquet'),
                  ('personal',Path(entry['natives'])/f'personal/bucket_{b}.parquet'),
                  ('directed',Path(entry['natives'])/f'directional/bucket_{b}.parquet')]:view(con,name,path)
                sql='''WITH stacked AS(
                  SELECT request_id,item_id,3./(20+rank) contribution FROM personal
                  UNION ALL SELECT request_id,item_id,2./(20+rank) FROM directed
                  UNION ALL SELECT request_id,item_id,.5/(20+rank) FROM expanded_pop),
                  fused AS(SELECT request_id,item_id,sum(contribution) rrf FROM stacked GROUP BY 1,2),
                  ordered AS(SELECT f.*,o.rank old_rank,row_number() OVER(PARTITION BY f.request_id ORDER BY
                    (o.rank IS NULL),o.rank,f.rrf DESC,f.item_id) rank FROM fused f LEFT JOIN old o USING(request_id,item_id)
                    QUALIFY rank<=300)
                  SELECT q.request_id,r.item_id,r.rank,(301-r.rank)::DOUBLE score,r.rrf control_rrf_score
                  FROM queries q LEFT JOIN ordered r USING(request_id) ORDER BY q.request_id,r.rank'''
                part=out/'bucket.parquet';con.execute('SET preserve_insertion_order=true')
                rec.step(f'expanded_control_{b}',lambda s=sql:copy_parquet(con,s,part))
                if writer is None:writer=pq.ParquetWriter(temporary,pq.ParquetFile(part).schema_arrow,compression='zstd')
                append_query_complete(part,writer);part.unlink()
        finally:
            if writer is not None:writer.close()
    temporary.replace(out/'candidates.parquet')
    result={'key':key,'experiment':'E04_expanded300_control','encoder':'expanded-control','context':entry['context'],
      'fold':ctx.fold,'path':str(out/'candidates.parquet'),'root':str(out),'cutoff_us':ctx.cutoff_us,'sample_mod':1,'cohort':'FULL',
      'label_free':True,'seconds':time.perf_counter()-start,'bytes':(out/'candidates.parquet').stat().st_size,
      'policy':'Preserve E04 top100; fill to300 with unchanged P/D RRF and extended cutoff-safe popularity. Per-query overfetch uses its own prior-message count.'}
    write_json(out/'manifest.json',result)
    return result
