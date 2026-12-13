"""Identical numeric feature transformation for training and streaming inference.

This module has no label reader. Optional query scope is passed by the training
layer after complete retrieval, never used to fit source statistics.
"""
from pathlib import Path
import json
import numpy as np
from validation.io import DAY_US, copy_parquet, digest, file_hash, parquet, view, write_json

VERSION='message-ranker-v1'
BASE_FEATURES=[
    'hybrid_rank','anchor_support','user_events','user_items','eligible_pool_size','anchor_age_seconds',
    'popularity_rank','popularity_score','view_users','favorite_users','message_users',
    'personal_rank','personal_score','repeat_views','favorite','age_seconds','event_types','personal_location_match',
    'directional_rank','directional_score','support','mean_gap_seconds','numerator','edge_rank',
    'anchor_weighted_support','target_weighted_support','target_message_users','directional_location_match','fusion_score',
]
EXTRA_FEATURES=[
    'has_personal','has_directional','has_popularity','source_count','only_popularity',
    'global_view_users','global_favorite_users','global_message_users','global_weighted_support','globally_cold',
    'message_view_ratio','favorite_view_ratio','candidate_location_match','prior_views','prior_favorite','prior_seen',
    'view_age_hours','favorite_age_hours','last_intent_age_hours','intent_relative_to_anchor_seconds','history_score_all',
    'context_items','context_views','context_favorites','context_recent_view_items','location_view_share','location_recent_view_share',
    'item_observed_age_days','item_last_event_age_hours','item_recent_view_users','item_recent_favorite_users','item_recent_message_users',
]
FEATURES=BASE_FEATURES+EXTRA_FEATURES
FORBIDDEN={'request_id','user_id','item_id','anchor_item_id','microcat_id','region_id','label','label_count','target_item_id'}
assert not (set(FEATURES)&FORBIDDEN)


def schema():
    return {'version':VERSION,'features':FEATURES,'dtype':'float32',
      'missing':'NaN for absent source/age; explicit flags and zero event counts; infinities rejected',
      'raw_ids_are_metadata_only':True}


def matrix(frame, expected_version=VERSION):
    if expected_version!=VERSION:
        raise ValueError('Incompatible feature schema version; retrain and evaluate the model')
    missing=set(FEATURES)-set(frame.columns)
    if missing:
        raise ValueError(f'Missing ranker feature columns: {sorted(missing)}')
    values=frame[FEATURES].to_numpy(dtype=np.float32,na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError('Infinite feature values')
    return values


def fit_item_features(ctx,root,recorder,memory='1800MB',threads=2):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=ctx.artifact_key({'stage':'ranker-item-observations','version':VERSION,'code':file_hash(__file__)})
    marker=root/'manifest.json';output=root/'item_observations.parquet'
    if marker.exists() and output.exists() and json.loads(marker.read_text())['key']==key:
        return output
    with ctx.open(memory=memory,threads=threads) as con:
        t=ctx.cutoff_us
        sql=f'''SELECT item_id,min(event_time_offset_us) first_seen_us,max(event_time_offset_us) last_seen_us,
          count(DISTINCT user_id) FILTER(WHERE event_type='view' AND event_time_offset_us>{t-DAY_US}) recent_view_users,
          count(DISTINCT user_id) FILTER(WHERE event_type='favorite' AND event_time_offset_us>{t-DAY_US}) recent_favorite_users,
          count(DISTINCT user_id) FILTER(WHERE event_type='first_text_message' AND event_time_offset_us>{t-DAY_US}) recent_message_users
          FROM history GROUP BY item_id'''
        recorder.step(f'{ctx.fold}/item_observations',lambda:copy_parquet(con,sql,output))
    write_json(marker,{'key':key,'cutoff_us':ctx.cutoff_us,'label_free':True,'observed_age_is_not_listing_creation_age':True})
    return output


def transform_sql(con,ctx,source_features,item_observations,ui_bucket):
    """base contains the existing candidate export, possibly complete scoped groups."""
    view(con,'ui',ui_bucket)
    view(con,'global_item',Path(source_features)/'item_support.parquet')
    view(con,'item_extra',item_observations)
    con.execute('CREATE OR REPLACE TEMP TABLE candidate_ids AS SELECT DISTINCT item_id FROM base')
    con.execute('CREATE OR REPLACE TEMP TABLE item_metadata AS SELECT c.* FROM catalog c SEMI JOIN candidate_ids i USING(item_id)')
    con.execute('CREATE OR REPLACE TEMP TABLE item_support_small AS SELECT g.* FROM global_item g SEMI JOIN candidate_ids i USING(item_id)')
    con.execute('CREATE OR REPLACE TEMP TABLE item_extra_small AS SELECT e.* FROM item_extra e SEMI JOIN candidate_ids i USING(item_id)')
    con.execute('''CREATE OR REPLACE TEMP TABLE user_context AS SELECT user_id,microcat_id,region_id,
      count(*) context_items,sum(views) context_views,sum(favorite) context_favorites,
      count(*) FILTER(WHERE view_us>''' + str(ctx.cutoff_us-DAY_US) + ''') context_recent_view_items
      FROM ui GROUP BY 1,2,3''')
    con.execute('''CREATE OR REPLACE TEMP TABLE user_location AS SELECT user_id,microcat_id,region_id,location_id,
      sum(views) location_views,count(*) FILTER(WHERE view_us>''' + str(ctx.cutoff_us-DAY_US) + ''') location_recent_view_items
      FROM ui GROUP BY 1,2,3,4''')
    t=ctx.cutoff_us
    return f'''SELECT b.*,
      (b.personal_rank IS NOT NULL)::INT has_personal,(b.directional_rank IS NOT NULL)::INT has_directional,
      (b.popularity_rank IS NOT NULL)::INT has_popularity,
      (b.personal_rank IS NOT NULL)::INT+(b.directional_rank IS NOT NULL)::INT+(b.popularity_rank IS NOT NULL)::INT source_count,
      (b.personal_rank IS NULL AND b.directional_rank IS NULL)::INT only_popularity,
      coalesce(g.view_users,0) global_view_users,coalesce(g.favorite_users,0) global_favorite_users,
      coalesce(g.message_users,0) global_message_users,coalesce(g.weighted_support,0) global_weighted_support,
      (g.item_id IS NULL)::INT globally_cold,
      (coalesce(g.message_users,0)+1.0)/(coalesce(g.view_users,0)+10.0) message_view_ratio,
      (coalesce(g.favorite_users,0)+1.0)/(coalesce(g.view_users,0)+10.0) favorite_view_ratio,
      coalesce(cm.location_id=q.catalog_location_id,false)::INT candidate_location_match,
      coalesce(u.views,0) prior_views,coalesce(u.favorite,0) prior_favorite,
      (coalesce(u.views,0)>0 OR coalesce(u.favorite,0)>0)::INT prior_seen,
      ({t}-u.view_us)/3600e6 view_age_hours,({t}-u.favorite_us)/3600e6 favorite_age_hours,
      ({t}-greatest(u.view_us,u.favorite_us))/3600e6 last_intent_age_hours,
      (greatest(u.view_us,u.favorite_us)-q.anchor_view_offset_us)/1e6 intent_relative_to_anchor_seconds,
      coalesce((1+2*u.favorite+0.3*ln(1+least(u.views,10)))
        *exp(-0.6931471805599453*({t}-greatest(u.view_us,u.favorite_us))/(3*{DAY_US}))
        *(1+0.15*coalesce(cm.location_id=q.catalog_location_id,false)::INT),0) history_score_all,
      coalesce(uc.context_items,0) context_items,coalesce(uc.context_views,0) context_views,
      coalesce(uc.context_favorites,0) context_favorites,coalesce(uc.context_recent_view_items,0) context_recent_view_items,
      coalesce(ul.location_views,0)*1.0/greatest(coalesce(uc.context_views,0),1) location_view_share,
      coalesce(ul.location_recent_view_items,0)*1.0/greatest(coalesce(uc.context_recent_view_items,0),1) location_recent_view_share,
      ({t}-ie.first_seen_us)/{DAY_US} item_observed_age_days,
      ({t}-ie.last_seen_us)/3600e6 item_last_event_age_hours,
      coalesce(ie.recent_view_users,0) item_recent_view_users,
      coalesce(ie.recent_favorite_users,0) item_recent_favorite_users,
      coalesce(ie.recent_message_users,0) item_recent_message_users
      FROM base b JOIN queries q USING(request_id)
      LEFT JOIN item_metadata cm ON cm.item_id=b.item_id
      LEFT JOIN item_support_small g ON g.item_id=b.item_id
      LEFT JOIN item_extra_small ie ON ie.item_id=b.item_id
      LEFT JOIN ui u ON u.user_id=b.user_id AND u.item_id=b.item_id
      LEFT JOIN user_context uc ON uc.user_id=b.user_id AND uc.microcat_id=b.microcat_id AND uc.region_id=b.region_id
      LEFT JOIN user_location ul ON ul.user_id=b.user_id AND ul.microcat_id=b.microcat_id AND ul.region_id=b.region_id AND ul.location_id=cm.location_id'''
