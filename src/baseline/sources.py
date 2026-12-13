from pathlib import Path
import math
from validation.eligibility import eligible_sql
from validation.io import DAY_US, copy_parquet, literal, parquet, view


def bucket_queries(con,bucket,total):
    con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM all_queries WHERE hash(user_id)%{total}={bucket}')


def write_ranked(con,sql,path,ordering='source_score DESC,item_id'):
    con.execute(f'CREATE OR REPLACE TEMP VIEW pairs AS {sql}')
    con.execute(f'CREATE OR REPLACE TEMP VIEW allowed AS {eligible_sql()}')
    copy_parquet(con,f'''SELECT *,row_number() OVER(PARTITION BY request_id ORDER BY {ordering}) rank
      FROM allowed QUALIFY rank<=100''',path)


def generate_pop_history(ctx,c,features,root,recorder):
    root=Path(root)
    for name in ['popularity','reference','personal']:
        (root/name).mkdir(parents=True,exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.execute('CREATE TEMP TABLE all_queries AS SELECT * FROM queries')
        for kind in ['target','reference']:
            view(con,f'pool_{kind}',Path(features)/f'pool_{kind}.parquet')
        for b in range(c['buckets']):
            bucket_queries(con,b,c['buckets'])
            for source,pool,ordering in [('popularity','target','source_score DESC,item_id'),
                ('reference','reference','native DESC,source_score DESC,fallback_score DESC,item_id')]:
                score='p.pop_score' if source=='popularity' else 'p.view_users::DOUBLE'
                native='p.pop_score>0' if source=='popularity' else 'p.view_users>0'
                sql=f'''SELECT q.request_id,p.item_id,{score} source_score,p.pop_score fallback_score,
                  p.view_users,p.favorite_users,p.message_users,{native} native,
                  {literal(source)} source FROM queries q JOIN pool_{pool} p USING(microcat_id,region_id)'''
                recorder.step(f'{source}_bucket_{b}',lambda s=sql,o=ordering,p=root/source/f'bucket_{b}.parquet':write_ranked(con,s,p,o))
            view(con,'ui',Path(features)/f'ui/bucket_{b}.parquet')
            ln2=math.log(2)
            age=f"({ctx.cutoff_us}-greatest(u.view_us,u.favorite_us))"
            score=f'''(1+{c['personal_favorite_weight']}*u.favorite
              +{c['personal_repeat_weight']}*ln(1+least(u.views,{c['repeat_cap']})))
              *exp(-{ln2}*{age}/({c['personal_half_life_days']}*{DAY_US}))
              *(1+{c['location_boost']}*(coalesce(u.location_id=q.catalog_location_id,false))::INT)'''
            sql=f'''SELECT q.request_id,u.item_id,{score} source_score,u.views repeat_views,
              u.favorite,u.view_us,u.favorite_us,{age}/1e6 age_seconds,
              coalesce(u.location_id=q.catalog_location_id,false) location_match,
              (u.views>0)::INT+u.favorite+u.messaged event_types,
              'personal' source FROM queries q JOIN ui u USING(user_id,microcat_id,region_id)
              WHERE u.views>0 OR u.favorite>0'''
            recorder.step(f'personal_bucket_{b}',lambda s=sql,p=root/'personal'/f'bucket_{b}.parquet':write_ranked(con,s,p))
    return root


def generate_directional(ctx,c,index,root,recorder):
    root=Path(root);(root/'directional').mkdir(parents=True,exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.execute('CREATE TEMP TABLE all_queries AS SELECT * FROM queries')
        view(con,'edges',Path(index)/'edges/*.parquet')
        for b in range(c['buckets']):
            bucket_queries(con,b,c['buckets'])
            sql=f'''SELECT q.request_id,e.item_id,
              e.directional_score*(1+{c['location_boost']}*coalesce(e.target_location_id=q.catalog_location_id,false)::INT) source_score,
              e.support,e.numerator,e.mean_gap_seconds,e.edge_rank,e.directional_score,
              e.anchor_weighted_support,e.target_weighted_support,e.target_message_users,
              coalesce(e.target_location_id=q.catalog_location_id,false) location_match,
              'directional' source FROM queries q JOIN edges e USING(anchor_item_id)'''
            recorder.step(f'directional_native_{b}',lambda s=sql,p=root/'directional'/f'bucket_{b}.parquet':write_ranked(con,s,p))
