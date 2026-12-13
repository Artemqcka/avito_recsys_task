from __future__ import annotations
import json
from pathlib import Path
import subprocess
import time
import duckdb
import pandas as pd
import psutil
from .context import FoldContext
from .eligibility import classification_sql
from .io import code_hash, copy_parquet, file_hash, literal, parquet, view, write_json
from .metrics import DISCOUNTS, IDCG, METRICS


def load_predictions(con, path, name, limit, *, multi_source=False):
    path=Path(path).resolve()
    sql=parquet(path) if path.suffix=='.parquet' else f'read_csv({literal(path.as_posix())},header=true,all_varchar=true)'
    con.execute(f'CREATE OR REPLACE TEMP VIEW raw_{name} AS SELECT * FROM {sql}')
    schema={r[0]:r[1] for r in con.execute(f'DESCRIBE raw_{name}').fetchall()}
    if not {'request_id','item_id','rank'}<=schema.keys():
        raise ValueError('Predictions require request_id,item_id,rank')
    source="coalesce(source,'')" if multi_source and 'source' in schema else "'merged'"
    if multi_source and 'source' not in schema:
        raise ValueError('Per-source predictions require source')
    score='try_cast(score AS DOUBLE)' if 'score' in schema else 'NULL::DOUBLE'
    if con.execute(f"""SELECT count(*) FROM raw_{name} WHERE request_id IS NULL
      OR (item_id IS NULL)<>(rank IS NULL)
      OR (item_id IS NOT NULL AND (NOT regexp_full_match(item_id::VARCHAR,'-?[0-9]+')
        OR NOT regexp_full_match(rank::VARCHAR,'[0-9]+')
        OR try_cast(item_id AS BIGINT) IS NULL OR try_cast(rank AS BIGINT) IS NULL))
      {'OR (item_id IS NOT NULL AND (try_cast(score AS DOUBLE) IS NULL OR NOT isfinite(try_cast(score AS DOUBLE))))' if 'score' in schema else ''}
      {'OR source IS NULL OR source=\'\'' if multi_source else ''}""").fetchall()[0][0]:
        raise ValueError('Malformed IDs, ranks, scores, source, or partial empty-list marker')
    con.execute(f"CREATE OR REPLACE TEMP VIEW {name}_provided AS SELECT DISTINCT request_id::VARCHAR request_id,{source} source FROM raw_{name}")
    con.execute(f"""CREATE OR REPLACE TEMP VIEW {name} AS SELECT request_id::VARCHAR request_id,
      item_id::BIGINT item_id,rank::BIGINT rank,{score} score,{source} source
      FROM raw_{name} WHERE item_id IS NOT NULL""")
    group='request_id,source' if multi_source else 'request_id'
    marker_group='request_id,source' if multi_source else 'request_id'
    if con.execute(f'''SELECT count(*) FROM (SELECT {marker_group},count(*) n,
      count(*) FILTER(WHERE item_id IS NULL) markers FROM raw_{name} GROUP BY {marker_group})
      WHERE markers>0 AND n>1''').fetchall()[0][0]:
        raise ValueError('An empty-list marker must be the only row for its request/source')
    checks=f"""SELECT count(*) FROM (SELECT {group},count(*) n,count(DISTINCT item_id) ni,
      count(DISTINCT rank) nr,min(rank) lo,max(rank) hi FROM {name} GROUP BY {group})
      WHERE n<>ni OR n<>nr OR lo<>1 OR hi<>n OR hi>{int(limit)}"""
    if con.execute(checks).fetchall()[0][0]:
        raise ValueError(f'Duplicate item/rank, noncontiguous ranks, or length >{limit}')
    if not multi_source and 'source' in schema:
        # In a merged list source can annotate provenance, but cannot create
        # multiple lists with colliding ranks for the same request.
        pass
    if 'score' in schema:
        bad=con.execute(f"""SELECT count(*) FROM (SELECT *,lag(score) OVER w prev_score,
          lag(item_id) OVER w prev_item FROM {name} WINDOW w AS(PARTITION BY {group} ORDER BY rank))
          WHERE score>prev_score OR (score=prev_score AND item_id<prev_item)""").fetchall()[0][0]
        if bad:
            raise ValueError('Score order must descend, with signed item_id ascending for score ties')
    unknown=con.execute(f'SELECT count(*) FROM {name}_provided p ANTI JOIN queries q USING(request_id)').fetchall()[0][0]
    if unknown:
        raise ValueError(f'{unknown} extra/unknown prediction requests')
    reasons=con.execute(f'SELECT eligibility_reason,count(*) n FROM ({classification_sql(name)}) GROUP BY 1').fetchall()
    invalid={reason:n for reason,n in reasons if reason!='eligible'}
    if invalid:
        raise ValueError(f'Ineligible predictions: {invalid}')
    missing=con.execute(f'SELECT count(*) FROM queries q ANTI JOIN {name}_provided p USING(request_id)').fetchall()[0][0]
    return dict(path=str(path),sha256=file_hash(path),missing_requests=missing,limit=limit)


def aggregate(con, relation='per_query', group=None):
    prefix=(group+',') if group else ''
    fields=['count(*) queries','count(*) FILTER(WHERE label_count>0) positive_queries','count(*) FILTER(WHERE label_count=0) empty_queries']
    for metric in METRICS:
        fields += [f'avg({metric}) {metric}_positive_macro',f'avg(coalesce({metric},0)) {metric}_all_zero_macro']
    sql=f'SELECT {prefix}'+','.join(fields)+f' FROM {relation}'+(f' GROUP BY {group} ORDER BY {group}' if group else '')
    return con.execute(sql).fetchdf().to_dict('records')


def source_diagnostics(con):
    """Bounded source lists; union-all coverage is explicitly not Recall@100."""
    sources=[x[0] for x in con.execute('SELECT DISTINCT source FROM sources_provided ORDER BY source').fetchall()]
    con.execute('CREATE TEMP TABLE source_hits AS SELECT s.* FROM sources s JOIN labels l ON l.request_id=s.request_id AND l.target_item_id=s.item_id')
    rows=[]
    previous=[]
    for source in sources:
        included=','.join(literal(x) for x in previous+[source])
        old=','.join(literal(x) for x in previous) or "''"
        row=con.execute(f"""WITH lc AS(SELECT request_id,count(*) n FROM labels GROUP BY 1),
          own AS(SELECT request_id,count(*) n FROM source_hits WHERE source={literal(source)} GROUP BY 1),
          new AS(SELECT DISTINCT request_id,item_id FROM source_hits WHERE source IN({included})
            EXCEPT SELECT DISTINCT request_id,item_id FROM source_hits WHERE source IN({old})),
          inc AS(SELECT request_id,count(*) n FROM new GROUP BY 1)
          SELECT avg(coalesce(o.n,0)*1.0/lc.n) recall100_positive_macro,
          avg(coalesce(i.n,0)*1.0/lc.n) incremental_recall_positive_macro,
          avg(list_extract({str(IDCG)},least(10,coalesce(o.n,0))+1)
            /list_extract({str(IDCG)},least(10,lc.n)+1)) candidate_oracle_ndcg10_positive_macro,
          sum(coalesce(i.n,0)) incremental_unique_target_query_pairs,
          count(*) positive_queries FROM lc LEFT JOIN own o USING(request_id) LEFT JOIN inc i USING(request_id)""").fetchdf().to_dict('records')[0]
        row['source']=source; rows.append(row); previous.append(source)
        row['provided_requests']=con.execute(f'SELECT count(*) FROM sources_provided WHERE source={literal(source)}').fetchall()[0][0]
        row['missing_requests']=con.execute(f'SELECT count(*) FROM queries q ANTI JOIN (SELECT request_id FROM sources_provided WHERE source={literal(source)}) p USING(request_id)').fetchall()[0][0]
    con.execute('''CREATE TEMP TABLE union_items AS SELECT request_id,item_id,min(rank) first_rank,min(source) first_source
      FROM sources GROUP BY 1,2''')
    con.execute('''CREATE TEMP VIEW union_ranked AS SELECT *,row_number() OVER(PARTITION BY request_id
      ORDER BY first_rank,first_source,item_id) union_rank FROM union_items''')
    union=con.execute(f'''WITH lc AS(SELECT request_id,count(*) n FROM labels GROUP BY 1),
      hits AS(SELECT u.request_id,count(*) n,count(*) FILTER(WHERE union_rank<=100) n100
        FROM union_ranked u JOIN labels l ON l.request_id=u.request_id AND l.target_item_id=u.item_id GROUP BY 1)
      SELECT avg(coalesce(h.n,0)*1.0/lc.n) union_all_positive_target_fraction,
        avg(coalesce(h.n100,0)*1.0/lc.n) union_top100_recall_positive_macro,
        avg(list_extract({str(IDCG)},least(10,coalesce(h.n100,0))+1)
          /list_extract({str(IDCG)},least(10,lc.n)+1)) union_top100_oracle_ndcg10_positive_macro
      FROM lc LEFT JOIN hits h USING(request_id)''').fetchdf().to_dict('records')[0]
    return {'source_order':sources,'per_source':rows,'union':union,
            'union_order':'minimum source rank, lexical first source, signed item_id; capped at 100 for Recall@100'}


def evaluate(context_path, *, candidates=None, final=None, sources=None, output,
             experiment_id='unnamed', model_config=None, seed=2027, notes='',
             diagnostic_missing=False, allow_holdout=False):
    start=time.perf_counter()
    ctx=FoldContext.load(context_path,allow_holdout=allow_holdout)
    if candidates is None and final is None:
        raise ValueError('Provide candidates and/or final predictions')
    output=Path(output)
    if (output/'experiment.json').exists():
        raise FileExistsError('Experiment exists; use a new output directory to preserve comparisons')
    output.mkdir(parents=True,exist_ok=True)
    # Private labels enter only here, never the model-facing context.
    labels=Path(context_path).resolve().parent.parent/'private/labels.parquet'
    with ctx.open() as con:
        view(con,'labels',labels)
        if con.execute('SELECT count(*) FROM (SELECT request_id,target_item_id,count(*) n FROM labels GROUP BY 1,2 HAVING count(*)>1)').fetchall()[0][0]:
            raise ValueError('Duplicate labels')
        inputs={}
        if candidates:
            inputs['candidates']=load_predictions(con,candidates,'candidates',100)
        else:
            con.execute('CREATE TEMP VIEW candidates AS SELECT NULL::VARCHAR request_id,NULL::BIGINT item_id,NULL::BIGINT rank WHERE false')
        if final:
            inputs['final']=load_predictions(con,final,'final',10)
        else:
            con.execute('CREATE TEMP VIEW final AS SELECT * FROM candidates WHERE rank<=10')
        if not diagnostic_missing and any(x['missing_requests'] for x in inputs.values()):
            raise ValueError(f'Missing requests in strict mode: {inputs}')
        if candidates and final and con.execute('SELECT count(*) FROM final f ANTI JOIN candidates c USING(request_id,item_id)').fetchall()[0][0]:
            raise ValueError('Final ranking includes items outside the actual top-100 candidate set')
        idcg='['+','.join(str(x) for x in IDCG)+']'
        discount='['+','.join(str(x) for x in DISCOUNTS)+']'
        con.execute(f"""CREATE TEMP TABLE per_query AS WITH
          lc AS(SELECT request_id,count(*) label_count FROM labels GROUP BY 1),
          fh AS(SELECT f.request_id,count(*) hits10,sum(list_extract({discount},f.rank)) dcg
            FROM final f JOIN labels l ON l.request_id=f.request_id AND l.target_item_id=f.item_id GROUP BY 1),
          ch AS(SELECT c.request_id,count(*) hits100 FROM candidates c JOIN labels l
            ON l.request_id=c.request_id AND l.target_item_id=c.item_id GROUP BY 1),
          fl AS(SELECT request_id,count(*) final_length FROM final GROUP BY 1),
          cl AS(SELECT request_id,count(*) candidate_length FROM candidates GROUP BY 1),
          b AS(SELECT q.*,coalesce(lc.label_count,0) label_count,coalesce(fh.hits10,0) hits10,
            coalesce(ch.hits100,0) hits100,coalesce(fh.dcg,0) dcg,coalesce(fl.final_length,0) final_length,
            coalesce(cl.candidate_length,0) candidate_length FROM query_features q
            LEFT JOIN lc USING(request_id) LEFT JOIN fh USING(request_id) LEFT JOIN ch USING(request_id)
            LEFT JOIN fl USING(request_id) LEFT JOIN cl USING(request_id))
          SELECT *,CASE WHEN label_count>0 THEN dcg/list_extract({idcg},least(10,label_count)+1) END ndcg10,
            CASE WHEN label_count>0 THEN hits10*1.0/label_count END recall10,
            CASE WHEN label_count>0 THEN (hits10>0)::INT END hitrate10,
            CASE WHEN label_count>0 AND {bool(candidates)} THEN hits100*1.0/label_count END recall100,
            CASE WHEN label_count>0 AND {bool(candidates)} THEN (hits100>0)::INT END hitrate100,
            CASE WHEN label_count>0 AND {bool(candidates)} THEN list_extract({idcg},least(10,hits100)+1)
              /list_extract({idcg},least(10,label_count)+1) END candidate_oracle_ndcg10
          FROM b""")
        if candidates and con.execute('SELECT count(*) FROM per_query WHERE ndcg10>candidate_oracle_ndcg10+1e-12').fetchall()[0][0]:
            raise AssertionError('Candidate oracle must upper-bound ranking NDCG')
        summary=aggregate(con)[0]
        if not candidates:
            for m in ['recall100','hitrate100','candidate_oracle_ndcg10']:
                summary[m+'_all_zero_macro']=None
        summary.update(con.execute('''SELECT avg(candidate_length) mean_candidates,avg(final_length) mean_final,
          count(*) FILTER(WHERE candidate_length<100) short_candidate_lists,
          count(*) FILTER(WHERE final_length<10) short_final_lists,
          count(*) FILTER(WHERE eligible_pool_size<10) insufficient_pool10,
          count(*) FILTER(WHERE final_length<least(10,eligible_pool_size)) final_model_shortfall,
          count(*) FILTER(WHERE candidate_length<least(100,eligible_pool_size)) candidate_model_shortfall
          FROM per_query''').fetchdf().to_dict('records')[0])
        if candidates:
            summary['positive_queries_with_any_candidate_target']=con.execute('SELECT count(*) FROM per_query WHERE hits100>0').fetchall()[0][0]
        else:
            for field in ['mean_candidates','short_candidate_lists','candidate_model_shortfall']:
                summary[field]=None
        segments=[]
        definitions={
            'anchor_support':"CASE WHEN anchor_support<=5 THEN '<=5' WHEN anchor_support<=20 THEN '6-20' ELSE '>20' END",
            'user_activity':"CASE WHEN user_events<20 THEN '<20' WHEN user_events<100 THEN '20-99' ELSE '100+' END",
            'anchor_age':f"CASE WHEN {ctx.cutoff_us}-anchor_view_offset_us<=3600e6 THEN '<=1h' WHEN {ctx.cutoff_us}-anchor_view_offset_us<=10800e6 THEN '1-3h' ELSE '3-6h' END",
            'pool_size':"CASE WHEN eligible_pool_size<=100 THEN '<=100' WHEN eligible_pool_size<=10000 THEN '101-10000' ELSE '>10000' END",
            'microcat_frequency':"CASE WHEN microcat_frequency<=100000 THEN '<=100k' WHEN microcat_frequency<=1000000 THEN '100k-1m' ELSE '>1m' END",
            'region_frequency':"CASE WHEN region_frequency<=10000 THEN '<=10k' WHEN region_frequency<=100000 THEN '10k-100k' ELSE '>100k' END",
            'label_count':"CASE WHEN label_count=0 THEN '0' WHEN label_count=1 THEN '1' WHEN label_count<=5 THEN '2-5' ELSE '6+' END",
            'microcat':'microcat_id::VARCHAR','region':'region_id::VARCHAR',
        }
        for dimension,expr in definitions.items():
            con.execute(f'CREATE OR REPLACE TEMP VIEW segment_data AS SELECT *,{expr} segment FROM per_query')
            rows=aggregate(con,'segment_data','segment')
            for r in rows:
                r['dimension']=dimension
                if not candidates:
                    for m in ['recall100','hitrate100','candidate_oracle_ndcg10']:
                        r[m+'_all_zero_macro']=None
            segments+=rows
        copy_parquet(con,'SELECT * FROM per_query ORDER BY request_id',output/'per_query.parquet')
        pd.DataFrame(segments).to_csv(output/'segments.csv',index=False)
        src=None
        if sources:
            inputs['sources']=load_predictions(con,sources,'sources',100,multi_source=True)
            src=source_diagnostics(con)
        mem=psutil.Process().memory_info()
        build_manifest=ctx.model_dir.parents[2]/'build.json'
        build_data=json.loads(build_manifest.read_text(encoding='utf-8')).get('data') if build_manifest.exists() else None
        context_metadata=json.loads(Path(context_path).read_text(encoding='utf-8'))
        gpu=None
        try:
            gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True,timeout=5).strip()
        except (OSError,subprocess.SubprocessError):
            pass
        experiment=dict(experiment_id=experiment_id,model_config=model_config or {},seed=seed,notes=notes,
          fold=ctx.fold,policy=ctx.policy,cutoff_us=ctx.cutoff_us,cache_key=ctx.fingerprint,code_sha256=code_hash(),
          context_path=str(Path(context_path).resolve()),build_cache_key=context_metadata.get('build_key'),
          data_fingerprint=build_data,protocol_version=context_metadata['protocol_version'],
          inputs=inputs,summary=summary,sources=src,diagnostic_missing=diagnostic_missing,
          objective='ndcg10_positive_macro (provisional, not official leaderboard equivalence)',
          ranking_role='final' if final else 'candidate_order_preview',
          elapsed_seconds=time.perf_counter()-start,process_peak_ram_bytes=getattr(mem,'peak_wset',mem.rss),
          gpu_process_memory=gpu or 'not measurable / no GPU compute used by evaluator')
        write_json(output/'experiment.json',experiment)
        pd.DataFrame([summary]).to_csv(output/'summary.csv',index=False)
    return json.loads((output/'experiment.json').read_text(encoding='utf-8'))
