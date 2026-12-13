from pathlib import Path
from validation.io import copy_parquet, literal, view


def compose(ctx,c,natives,experiment,output,recorder):
    """Native-first standalone sources or fixed RRF; shared popularity fallback."""
    natives=Path(natives);output=Path(output)
    parts=output/'parts';parts.mkdir(parents=True,exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.execute('CREATE TEMP TABLE all_queries AS SELECT * FROM queries')
        for b in range(c['buckets']):
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM all_queries WHERE hash(user_id)%{c["buckets"]}={b}')
            view(con,'pop',natives/f'popularity/bucket_{b}.parquet')
            if experiment=='E01_reference':
                view(con,'base',natives/f'reference/bucket_{b}.parquet')
                sql="SELECT request_id,item_id,rank,source,native FROM base"
            elif experiment=='E01_target':
                sql="SELECT request_id,item_id,rank,source,native FROM pop"
            elif experiment in ['E02_history','E03_directional']:
                name='personal' if experiment=='E02_history' else 'directional'
                view(con,'base',natives/f'{name}/bucket_{b}.parquet')
                sql="""WITH stacked AS(SELECT request_id,item_id,rank source_rank,source,1 priority,true native FROM base
                  UNION ALL SELECT request_id,item_id,rank source_rank,source,2 priority,false native FROM pop),
                  unique_items AS(SELECT * FROM stacked QUALIFY row_number() OVER(PARTITION BY request_id,item_id ORDER BY priority,source_rank)=1)
                  SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id ORDER BY priority,source_rank,item_id) rank,
                    source,native FROM unique_items QUALIFY rank<=100"""
            else:
                for name in ['personal','directional']:
                    view(con,name,natives/f'{name}/bucket_{b}.parquet')
                pieces=[]
                for name in ['popularity','personal','directional']:
                    relation='pop' if name=='popularity' else name
                    pieces.append(f"SELECT request_id,item_id,{c['rrf_weights'][name]}/({c['rrf_k']}+rank) contribution,{literal(name)} source FROM {relation}")
                sql=f"""WITH stacked AS({' UNION ALL '.join(pieces)}), fused AS(
                  SELECT request_id,item_id,sum(contribution) fusion_score,
                  string_agg(source,'+' ORDER BY source) source FROM stacked GROUP BY 1,2)
                  SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id ORDER BY fusion_score DESC,item_id) rank,
                    source,true native FROM fused QUALIFY rank<=100"""
            # Every source has passed the same eligibility function. Fusion only
            # unions/subsets eligible items; final evaluator independently rechecks.
            result=f'''WITH ranked AS({sql}) SELECT q.request_id,r.item_id,r.rank,r.source,r.native
              FROM queries q LEFT JOIN ranked r USING(request_id)'''
            recorder.step(f'{experiment}/compose_{b}',lambda s=result,p=parts/f'bucket_{b}.parquet':copy_parquet(con,s,p))
        view(con,'merged',parts/'*.parquet')
        copy_parquet(con,'SELECT * FROM merged',output/'candidates.parquet')
        copy_parquet(con,'SELECT * FROM merged WHERE rank<=10 OR rank IS NULL',output/'final.parquet')
    return output
