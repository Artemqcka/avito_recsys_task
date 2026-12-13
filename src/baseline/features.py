from pathlib import Path
import math
from validation.io import DAY_US, copy_parquet, literal, parquet, view, write_json


def ui_sql(source):
    """Exact row deduplication before repeat counts; preserve real repeated views."""
    return f"""SELECT user_id,item_id,
      count(*) FILTER(WHERE event_type='view') views,
      max((event_type='favorite')::INT) favorite,
      max((event_type='first_text_message')::INT) messaged,
      max(event_time_offset_us) FILTER(WHERE event_type='view') view_us,
      max(event_time_offset_us) FILTER(WHERE event_type='favorite') favorite_us,
      min(event_time_offset_us) FILTER(WHERE event_type='first_text_message') message_first_us,
      max(event_time_offset_us) FILTER(WHERE event_type='first_text_message') message_us,
      max(event_time_offset_us) latest_us,count(*) unique_events
      FROM (SELECT DISTINCT user_id,item_id,event_type,event_time_offset_us,
        microcat_id,location_id,region_id FROM {source}) GROUP BY user_id,item_id"""


def weight_sql(t,c):
    e=c['event_weights'];r=c['repeat_cap'];ln2=math.log(2)
    return f"""coalesce({e['view']}*ln(1+least(views,{r}))*exp(-{ln2}*({t}-view_us)/({c['view_half_life_days']}*{DAY_US})),0)
      +coalesce({e['favorite']}*favorite*exp(-{ln2}*({t}-favorite_us)/({c['intent_half_life_days']}*{DAY_US})),0)
      +coalesce({e['message']}*messaged*exp(-{ln2}*({t}-message_us)/({c['intent_half_life_days']}*{DAY_US})),0)"""


def fit_features(ctx,c,root,recorder):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        parts=root/'events';ui=root/'ui';ui.mkdir(exist_ok=True)
        recorder.step('partition_pre_cutoff_events',lambda:con.execute(f"""COPY (SELECT *,hash(user_id)%{c['buckets']} user_bucket
          FROM history) TO {literal(parts.resolve().as_posix())}
          (FORMAT PARQUET,COMPRESSION ZSTD,PARTITION_BY(user_bucket),OVERWRITE_OR_IGNORE)"""))
        for b in range(c['buckets']):
            source=parquet(parts/f'user_bucket={b}'/'*.parquet')
            sql=f"""SELECT u.*,c.microcat_id,c.region_id,c.location_id,
              {weight_sql(ctx.cutoff_us,c)} weight
              FROM ({ui_sql(source)}) u JOIN catalog c USING(item_id)
              WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL"""
            recorder.step(f'ui_bucket_{b}',lambda s=sql,p=ui/f'bucket_{b}.parquet':copy_parquet(con,s,p))
        view(con,'ui',ui/'*.parquet')
        recorder.step('item_support',lambda:copy_parquet(con,"""SELECT item_id,any_value(microcat_id) microcat_id,
          any_value(region_id) region_id,any_value(location_id) location_id,
          count(*) FILTER(WHERE views>0) view_users,sum(favorite) favorite_users,
          sum(messaged) message_users,sum(weight) weighted_support FROM ui GROUP BY item_id""",root/'item_support.parquet'))
        view(con,'item_support',root/'item_support.parquet')
        con.execute('CREATE TEMP TABLE limits AS SELECT microcat_id,region_id,max(pool_size-1-eligible_pool_size)+101 fetch_limit FROM query_features GROUP BY 1,2')
        # Pool includes catalog-only items, so exclusions can never force invalid padding.
        poolbase="""SELECT c.item_id,c.microcat_id,c.region_id,c.location_id,
          coalesce(i.view_users,0) view_users,coalesce(i.weighted_support,0) pop_score,
          coalesce(i.favorite_users,0) favorite_users,coalesce(i.message_users,0) message_users,
          l.fetch_limit FROM catalog c JOIN limits l USING(microcat_id,region_id)
          LEFT JOIN item_support i USING(item_id)"""
        for name,ordering in [('target','pop_score DESC,item_id'),
          ('reference',"(view_users>0) DESC,view_users DESC,CASE WHEN view_users=0 THEN pop_score ELSE 0 END DESC,item_id")]:
            recorder.step(f'pool_{name}',lambda n=name,o=ordering:copy_parquet(con,
              f'SELECT * EXCLUDE(fetch_limit) FROM ({poolbase}) QUALIFY row_number() OVER(PARTITION BY microcat_id,region_id ORDER BY {o})<=fetch_limit',root/f'pool_{n}.parquet'))
        stats=con.execute('''SELECT count(*) ui_pairs,sum(unique_events) unique_events_in_universe,
          sum(views) deduplicated_views,count(DISTINCT user_id) users FROM ui''').fetchdf().to_dict('records')[0]
        write_json(root/'statistics.json',stats)
    return root
