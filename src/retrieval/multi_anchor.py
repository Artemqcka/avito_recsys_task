"""E07: fixed multi-seed reuse of existing directed edges, no graph rebuilding."""
import json
from pathlib import Path
import time
from validation import FoldContext
from validation.eligibility import eligible_sql
from validation.io import DAY_US,Recorder,copy_parquet,parquet,view,write_json
from .common import config,cache_key
from ranker.data import guard_source


def generate(root,entry):
    root=Path(root);c=config(root);ctx=FoldContext.load(entry['context'])
    bc=json.loads((root/'configs/baseline.json').read_text());guard_source(entry,ctx,bc,root)
    feature_key=json.loads((Path(entry['features'])/'complete.json').read_text())['key']
    from validation.io import file_hash
    expected_index=ctx.artifact_key({'feature_key':feature_key,'config':bc,'code':file_hash(root/'src/baseline/directional.py')})
    if json.loads((Path(entry['index'])/'complete.json').read_text())['key']!=expected_index:
        raise ValueError('Directed index cutoff/policy/configuration mismatch')
    edges=Path(entry['index'])/'edges/*.parquet'
    key=cache_key(ctx,'multi-anchor',c,__file__,{'index':str(edges),'features':str(entry['features'])})
    out=root/'data/neural_retrieval/E07'/ctx.fold/key[:16]
    if (out/'manifest.json').exists():return json.loads((out/'manifest.json').read_text())
    (out/'parts').mkdir(parents=True,exist_ok=True)
    rec=Recorder(root/f'reports/neural_retrieval/{ctx.fold}_E07_log.json');start=time.perf_counter()
    totals={'seeds':0,'seeds_with_index':0,'queries':0,'queries_with_edges':0}
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.execute('CREATE TEMP TABLE all_queries AS SELECT * FROM queries')
        # Small cached graph is loaded once. It was restricted to historical
        # request anchors in Task 03: absent seeds do not imply absent relations.
        con.execute(f'CREATE TEMP TABLE edges AS SELECT * FROM {parquet(edges)}')
        con.execute('CREATE TEMP TABLE indexed_seeds AS SELECT DISTINCT anchor_item_id item_id FROM edges')
        for b in range(32):
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM all_queries WHERE hash(user_id)%32={b}')
            view(con,'ui',Path(entry['features'])/f'ui/bucket_{b}.parquet')
            seed_sql=f'''WITH chosen AS(SELECT q.request_id,u.item_id,u.favorite,
              greatest(u.view_us,u.favorite_us) intent_us,(u.item_id=q.anchor_item_id) anchor_seed,
              (1+({c['multi_anchor_favorite_weight']}-1)*u.favorite)
                *exp(-0.6931471805599453*({ctx.cutoff_us}-greatest(u.view_us,u.favorite_us))/({c['multi_anchor_half_life_days']}*{DAY_US})) w
              FROM queries q JOIN ui u USING(user_id,microcat_id,region_id)
              WHERE u.views>0 OR u.favorite>0
              QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY anchor_seed DESC,intent_us DESC,u.item_id)<={c['multi_anchor_seeds']})
              SELECT *,w/sum(w) OVER(PARTITION BY request_id) seed_weight FROM chosen'''
            con.execute(f'CREATE OR REPLACE TEMP TABLE seeds AS {seed_sql}')
            counts=con.execute('SELECT count(*),count(i.item_id),count(DISTINCT s.request_id) FROM seeds s LEFT JOIN indexed_seeds i USING(item_id)').fetchone()
            totals['seeds']+=counts[0];totals['seeds_with_index']+=counts[1];totals['queries']+=con.execute('SELECT count(*) FROM queries').fetchone()[0]
            con.execute('''CREATE OR REPLACE TEMP VIEW pairs AS WITH weighted AS(
              SELECT s.request_id,e.item_id,s.item_id seed_item,e.directional_score,e.support,
                s.seed_weight*e.directional_score/sum(e.directional_score) OVER(PARTITION BY s.request_id,s.item_id) contribution
              FROM seeds s JOIN edges e ON e.anchor_item_id=s.item_id)
              SELECT request_id,item_id,sum(contribution) score,max(directional_score) best_edge_score,
                sum(support) support_sum,max(support) max_edge_support,count(DISTINCT seed_item) seed_count
              FROM weighted GROUP BY 1,2''')
            sql=f'''WITH allowed AS({eligible_sql()}),ranked AS(SELECT *,row_number() OVER(
              PARTITION BY request_id ORDER BY score DESC,item_id) rank FROM allowed QUALIFY rank<={c['search_k']})
              SELECT q.request_id,r.item_id,r.rank,r.score,r.best_edge_score,r.support_sum,r.max_edge_support,r.seed_count
              FROM queries q LEFT JOIN ranked r USING(request_id)'''
            rec.step(f'E07_{b}',lambda s=sql,p=out/f'parts/bucket_{b}.parquet':copy_parquet(con,s,p))
        view(con,'source',out/'parts/*.parquet')
        totals['queries_with_edges']=con.execute('SELECT count(DISTINCT request_id) FROM source WHERE item_id IS NOT NULL').fetchone()[0]
    manifest={'key':key,'experiment':'E07_multi_anchor','context':entry['context'],'fold':ctx.fold,'cutoff_us':ctx.cutoff_us,
      'path':str(out/'parts/*.parquet'),'root':str(out),'label_free':True,'statistics':totals,'seconds':time.perf_counter()-start,
      'formula':'sum normalized seed weights * edge score / sum(edge scores for that seed); anchor forced among <=5 seeds',
      'support_sum_is_not_independent_user_count':True,'existing_anchor_restricted_index':True}
    write_json(out/'manifest.json',manifest)
    return manifest
