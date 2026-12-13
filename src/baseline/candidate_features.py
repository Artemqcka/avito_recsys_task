"""Reusable top-100 candidate features, built without labels, for later ranking."""
from pathlib import Path
import json
from validation.io import copy_parquet, digest, file_hash, view, write_json


def export(ctx,c,natives,hybrid,output,recorder):
    natives=Path(natives);hybrid=Path(hybrid);output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    def stage_key(path):
        p=Path(path)/'complete.json'
        return json.loads(p.read_text())['key'] if p.exists() else None
    key=digest({'context':ctx.fingerprint,'config':c,'code':file_hash(__file__),
      'native_key':stage_key(natives),'hybrid_key':stage_key(hybrid)})
    marker=output/'manifest.json'
    if marker.exists() and json.loads(marker.read_text())['artifact_key']==key and all((output/f'bucket_{b}.parquet').exists() for b in range(c['buckets'])):
        return output
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        for b in range(c['buckets']):
            for name,path in [('cand',hybrid/f'parts/bucket_{b}.parquet'),('p',natives/f'personal/bucket_{b}.parquet'),
                ('d',natives/f'directional/bucket_{b}.parquet'),('pop',natives/f'popularity/bucket_{b}.parquet')]:
                view(con,name,path)
            sql=f'''SELECT x.request_id,x.item_id,x.rank hybrid_rank,q.user_id,q.anchor_item_id,
              q.microcat_id,q.region_id,q.anchor_support,q.user_events,q.user_items,q.eligible_pool_size,
              ({ctx.cutoff_us}-q.anchor_view_offset_us)/1e6 anchor_age_seconds,
              pop.rank popularity_rank,pop.source_score popularity_score,pop.view_users,pop.favorite_users,pop.message_users,
              p.rank personal_rank,p.source_score personal_score,p.repeat_views,p.favorite,p.age_seconds,
              p.event_types,p.location_match personal_location_match,
              d.rank directional_rank,d.source_score directional_score,d.support,d.mean_gap_seconds,d.numerator,
              d.edge_rank,d.anchor_weighted_support,d.target_weighted_support,d.target_message_users,
              d.location_match directional_location_match,
              coalesce({c['rrf_weights']['personal']}/({c['rrf_k']}+p.rank),0)
              +coalesce({c['rrf_weights']['directional']}/({c['rrf_k']}+d.rank),0)
              +coalesce({c['rrf_weights']['popularity']}/({c['rrf_k']}+pop.rank),0) fusion_score
              FROM cand x JOIN query_features q USING(request_id)
              LEFT JOIN pop ON pop.request_id=x.request_id AND pop.item_id=x.item_id
              LEFT JOIN p ON p.request_id=x.request_id AND p.item_id=x.item_id
              LEFT JOIN d ON d.request_id=x.request_id AND d.item_id=x.item_id WHERE x.item_id IS NOT NULL'''
            recorder.step(f'candidate_features_{b}',lambda s=sql,p=output/f'bucket_{b}.parquet':copy_parquet(con,s,p))
    write_json(marker,{'artifact_key':key,'snapshot':ctx.fingerprint,'label_free':True,
      'config':c,'source_code_sha256':file_hash(__file__),'rows':'same nonempty top-100 candidate rows as hybrid'})
    return output
