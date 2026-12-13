"""Bounded, chronological latest-view(A) -> first-message(B) retrieval index."""
from pathlib import Path
from validation.io import copy_parquet, parquet, view, write_json


def build_index(ctx,c,features,root,recorder):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        view(con,'ui',Path(features)/'ui/*.parquet')
        view(con,'support',Path(features)/'item_support.parquet')
        con.execute('CREATE TEMP TABLE needed_anchors AS SELECT DISTINCT anchor_item_id item_id FROM queries')
        a=root/'anchors.parquet';b=root/'messages.parquet'
        recorder.step('directional_anchors',lambda:copy_parquet(con,f"""SELECT u.*,
          count(*) OVER(PARTITION BY user_id,microcat_id,region_id) anchor_degree
          FROM ui u SEMI JOIN needed_anchors n USING(item_id) WHERE views>0
          QUALIFY row_number() OVER(PARTITION BY user_id,microcat_id,region_id
            ORDER BY view_us DESC,item_id)<={c['directional_anchor_cap']}""",a))
        recorder.step('directional_targets',lambda:copy_parquet(con,f"""SELECT * FROM ui WHERE messaged>0
          QUALIFY row_number() OVER(PARTITION BY user_id,microcat_id,region_id
            ORDER BY message_first_us DESC,item_id)<={c['directional_message_cap']}""",b))
        view(con,'a',a);view(con,'b',b)
        estimate=con.execute('''SELECT sum(a.n*b.n) upper_pair_expansion FROM
          (SELECT user_id,microcat_id,region_id,count(*) n FROM a GROUP BY 1,2,3) a
          JOIN (SELECT user_id,microcat_id,region_id,count(*) n FROM b GROUP BY 1,2,3) b
          USING(user_id,microcat_id,region_id)''').fetchdf().to_dict('records')[0]
        estimate.update(con.execute(f'''SELECT count(*) retained_anchor_ui,
          count(*) FILTER(WHERE anchor_degree>{c['directional_anchor_cap']}) ui_in_capped_groups,
          sum(anchor_degree)*1.0/count(*) repeated_degree_mean FROM a''').fetchdf().to_dict('records')[0])
        write_json(root/'pair_estimate.json',estimate)
        edges=root/'edges';edges.mkdir(exist_ok=True)
        for bucket in range(c['buckets']):
            # One row per user/item in each input: count(*) is distinct-user support.
            sql=f"""WITH pairs AS (SELECT a.item_id anchor_item_id,b.item_id,
              count(*) support,sum(sqrt(a.weight*b.weight)/sqrt(a.anchor_degree)
                *exp(-(b.message_first_us-a.view_us)/({c['directional_gap_decay_hours']}*3600e6))) numerator,
              avg((b.message_first_us-a.view_us)/1e6) mean_gap_seconds
              FROM a JOIN b ON a.user_id=b.user_id AND a.microcat_id=b.microcat_id AND a.region_id=b.region_id
                AND a.item_id<>b.item_id AND b.message_first_us>a.view_us
                AND b.message_first_us-a.view_us<={c['directional_window_hours']}*3600e6
              WHERE hash(a.item_id)%{c['buckets']}={bucket} GROUP BY 1,2),
              scored AS(SELECT p.*,p.numerator/sqrt(sa.weighted_support*sb.weighted_support)
                  *p.support/(p.support+{c['support_shrinkage']}) directional_score,
                  sa.weighted_support anchor_weighted_support,sb.weighted_support target_weighted_support,
                  sb.message_users target_message_users,sb.location_id target_location_id
                FROM pairs p JOIN support sa ON sa.item_id=p.anchor_item_id
                JOIN support sb ON sb.item_id=p.item_id)
              SELECT *,row_number() OVER(PARTITION BY anchor_item_id ORDER BY directional_score DESC,item_id) edge_rank
              FROM scored QUALIFY edge_rank<={c['edges_per_anchor']}"""
            recorder.step(f'directional_bucket_{bucket}',lambda s=sql,p=edges/f'bucket_{bucket}.parquet':copy_parquet(con,s,p))
        view(con,'edges',edges/'*.parquet')
        stats=con.execute('''SELECT count(*) retained_edges,count(DISTINCT anchor_item_id) anchors,
          sum(support) independent_user_support,count(*) FILTER(WHERE support=1) singleton_edges,
          max(support) max_support,quantile_cont(mean_gap_seconds,[.5,.9,.99]) mean_gap_seconds FROM edges''').fetchdf().to_dict('records')[0]
        write_json(root/'statistics.json',stats)
    return root
