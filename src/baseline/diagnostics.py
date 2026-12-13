"""Evaluator-side diagnostics only; this module is never imported by retrieval."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.io import copy_parquet, literal, view, write_json
from validation.metrics import IDCG


def paired_bootstrap(con,a,b,seed):
    view(con,'pa',Path(a)/'evaluation/per_query.parquet')
    view(con,'pb',Path(b)/'evaluation/per_query.parquet')
    users=con.execute('''SELECT a.user_id,sum(b.ndcg10-a.ndcg10) total_delta,count(*) n
      FROM pa a JOIN pb b USING(request_id) WHERE a.label_count>0 GROUP BY 1 ORDER BY 1''').fetchdf()
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(users),size=(500,len(users)))
    deltas=users.total_delta.to_numpy()[idx].sum(axis=1)/users.n.to_numpy()[idx].sum(axis=1)
    return dict(query_macro_delta=users.total_delta.sum()/users.n.sum(),
      user_clusters=len(users),positive_queries=int(users.n.sum()),bootstrap_replicates=500,
      interval95=np.quantile(deltas,[.025,.975]).tolist(),seed=seed)


def diagnose_fold(entries,c,out):
    by={x['experiment']:x for x in entries};hybrid=by['E04_hybrid']
    ctx=FoldContext.load(hybrid['context']);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    native=Path(hybrid['natives']);features=Path(hybrid['features']);index=Path(hybrid['index'])
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        view(con,'labels',Path(hybrid['context']).parent.parent/'private/labels.parquet')
        con.execute('CREATE TEMP TABLE lc AS SELECT request_id,count(*) n FROM labels GROUP BY 1')
        nq=con.execute('SELECT count(*) FROM queries').fetchall()[0][0]
        con.execute('CREATE TEMP TABLE hits(request_id VARCHAR,item_id BIGINT,source VARCHAR,native BOOLEAN)')
        coverage=[]
        for source in ['popularity','personal','directional']:
            view(con,'s',native/source/'*.parquet')
            native_condition='s.native' if source=='popularity' else 'true'
            con.execute(f'''INSERT INTO hits SELECT s.request_id,s.item_id,{literal(source)},{native_condition}
              FROM s JOIN labels l ON l.request_id=s.request_id AND l.target_item_id=s.item_id''')
            stats=con.execute(f'''SELECT count(*) items,count(DISTINCT request_id) requests FROM s WHERE {native_condition}''').fetchdf().to_dict('records')[0]
            counts=con.execute(f'''WITH cnt AS(SELECT request_id,count(*) n FROM s WHERE {native_condition} GROUP BY 1)
              SELECT count(*) FILTER(WHERE coalesce(cnt.n,0)<least(100,q.eligible_pool_size)) fallback_requests,
                sum(coalesce(cnt.n,0)) native_slots FROM query_features q LEFT JOIN cnt USING(request_id)''').fetchdf().to_dict('records')[0]
            coverage.append(dict(source=source,query_coverage=stats['requests']/nq,mean_native_items=stats['items']/nq,
              fallback_request_fraction=counts['fallback_requests']/nq,**stats,**counts))
        con.execute('CREATE TEMP TABLE hit_union AS SELECT request_id,item_id,count(*) sources FROM hits GROUP BY 1,2')
        rows=[]
        for source in ['popularity','personal','directional']:
            row=con.execute(f'''WITH own AS(SELECT request_id,count(*) n,count(*) FILTER(WHERE native) native_n FROM hits WHERE source={literal(source)} GROUP BY 1),
              marginal AS(SELECT h.request_id,count(*) n FROM hits h JOIN hit_union u USING(request_id,item_id)
                WHERE h.source={literal(source)} AND u.sources=1 GROUP BY 1),
              new_vs_pop AS(SELECT h.* FROM hits h WHERE source={literal(source)} AND NOT EXISTS(
                SELECT 1 FROM hits p WHERE p.source='popularity' AND p.request_id=h.request_id AND p.item_id=h.item_id))
              SELECT avg(coalesce(o.n,0)*1.0/lc.n) recall100_positive_macro,
                avg(coalesce(o.native_n,0)*1.0/lc.n) native_recall_positive_macro,
                avg(list_extract({str(IDCG)},least(10,coalesce(o.n,0))+1)/list_extract({str(IDCG)},least(10,lc.n)+1)) oracle_ndcg10_positive_macro,
                sum(coalesce(o.n,0)) target_query_hits,sum(coalesce(m.n,0)) leave_one_out_lost_target_pairs,
                avg(coalesce(m.n,0)*1.0/lc.n) leave_one_out_recall_loss,
                (SELECT count(*) FROM new_vs_pop) new_target_pairs_vs_popularity
              FROM lc LEFT JOIN own o USING(request_id) LEFT JOIN marginal m USING(request_id)''').fetchdf().to_dict('records')[0]
            row['source']=source;rows.append(row)
        union=con.execute(f'''WITH h AS(SELECT request_id,count(*) n FROM hit_union GROUP BY 1)
          SELECT sum(coalesce(h.n,0)) target_query_pairs,
            avg(coalesce(h.n,0)*1.0/lc.n) unbounded_union_target_fraction_positive_macro,
            avg(list_extract({str(IDCG)},least(10,coalesce(h.n,0))+1)/list_extract({str(IDCG)},least(10,lc.n)+1)) unbounded_union_oracle_ndcg10_positive_macro
          FROM lc LEFT JOIN h USING(request_id)''').fetchdf().to_dict('records')[0]
        overlap=con.execute('SELECT sources,count(*) target_query_pairs FROM hit_union GROUP BY 1 ORDER BY 1').fetchdf().to_dict('records')
        view(con,'hc',Path(hybrid['output'])/'candidates.parquet')
        membership=con.execute('SELECT source,count(*) candidates FROM hc WHERE item_id IS NOT NULL GROUP BY 1 ORDER BY 1').fetchdf().to_dict('records')
        con.execute('CREATE TEMP TABLE hybrid_hits AS SELECT h.request_id,h.item_id,h.rank FROM hc h JOIN labels l ON l.request_id=h.request_id AND l.target_item_id=h.item_id')
        lost=con.execute('''SELECT (SELECT count(*) FROM hit_union) union_target_pairs,
          count(*) retained_top100,count(*) FILTER(WHERE rank<=10) retained_top10 FROM hybrid_hits''').fetchdf().to_dict('records')[0]
        view(con,'ui',features/'ui/*.parquet');view(con,'item_support',features/'item_support.parquet')
        view(con,'edges',index/'edges/*.parquet')
        view(con,'capped_anchors',index/'anchors.parquet')
        caps=con.execute(f'''SELECT sum(degree) uncapped_needed_anchor_ui,sum(kept) retained_needed_anchor_ui,
          count(*) groups,count(*) FILTER(WHERE degree>{c['directional_anchor_cap']}) capped_groups
          FROM (SELECT user_id,microcat_id,region_id,max(anchor_degree) degree,count(*) kept
            FROM capped_anchors GROUP BY 1,2,3)''').fetchdf().to_dict('records')[0]
        caps.update(con.execute(f'''SELECT sum(n) uncapped_message_ui,sum(least(n,{c['directional_message_cap']})) retained_message_ui,
          count(*) FILTER(WHERE n>{c['directional_message_cap']}) capped_message_groups
          FROM (SELECT user_id,microcat_id,region_id,count(*) n FROM ui WHERE messaged>0 GROUP BY 1,2,3)''').fetchdf().to_dict('records')[0])
        con.execute('''CREATE TEMP TABLE label_keys AS SELECT l.request_id,l.target_item_id item_id,q.user_id,q.anchor_item_id
          FROM labels l JOIN queries q USING(request_id)''')
        con.execute('''CREATE TEMP TABLE own_target_history AS SELECT k.request_id,k.item_id,u.views,u.favorite FROM ui u
          JOIN label_keys k ON k.user_id=u.user_id AND k.item_id=u.item_id''')
        # A missing retained edge can reflect caps/latest-view approximation/top-L;
        # it must never be called proof that a collaborative relationship is absent.
        con.execute('''CREATE TEMP TABLE label_diagnostics AS SELECT k.*,
          coalesce(own.views,0) own_views,coalesce(own.favorite,0) own_favorite,
          coalesce(i.view_users,0) target_view_users,i.item_id IS NULL cold_global,
          e.support retained_edge_support,h.rank hybrid_rank,
          EXISTS(SELECT 1 FROM hit_union u WHERE u.request_id=k.request_id AND u.item_id=k.item_id) union_hit
          FROM label_keys k LEFT JOIN own_target_history own ON own.request_id=k.request_id AND own.item_id=k.item_id
          LEFT JOIN item_support i ON i.item_id=k.item_id
          LEFT JOIN edges e ON e.anchor_item_id=k.anchor_item_id AND e.item_id=k.item_id
          LEFT JOIN hybrid_hits h ON h.request_id=k.request_id AND h.item_id=k.item_id''')
        taxonomy=con.execute('''SELECT count(*) target_query_pairs,count(*) FILTER(WHERE own_views>0 OR own_favorite>0) seen_by_buyer,
          count(*) FILTER(WHERE own_views=0 AND own_favorite=0) unseen_by_buyer,
          count(*) FILTER(WHERE cold_global) cold_global,
          count(*) FILTER(WHERE target_view_users<=5) target_le5_view_users,
          count(*) FILTER(WHERE retained_edge_support IS NOT NULL) retained_directed_edge,
          count(*) FILTER(WHERE retained_edge_support IS NULL) no_retained_directed_edge,
          count(*) FILTER(WHERE union_hit AND hybrid_rank IS NULL) lost_in_fusion,
          count(*) FILTER(WHERE hybrid_rank>10) lost_in_ranking,
          count(*) FILTER(WHERE hybrid_rank IS NULL AND (own_views>0 OR own_favorite>0)) missed_previously_seen
          FROM label_diagnostics''').fetchdf().to_dict('records')[0]
        expected=con.execute('SELECT count(*) FROM labels').fetchall()[0][0]
        assert taxonomy['target_query_pairs']==expected,(taxonomy,expected)
        assert taxonomy['lost_in_fusion']==lost['union_target_pairs']-lost['retained_top100']
        assert taxonomy['lost_in_ranking']==lost['retained_top100']-lost['retained_top10']
        copy_parquet(con,'SELECT * FROM label_diagnostics',out/'label_diagnostics.parquet')
        comparisons={}
        for experiment in ['E01_target','E02_history']:
            comparisons[f'E04_minus_{experiment}']=paired_bootstrap(con,by[experiment]['output'],hybrid['output'],c['seed'])
        write_json(out/'sources.json',dict(native_coverage=coverage,source_metrics=rows,overlap=overlap,
          candidate_membership_after_top100=membership,union=union,caps=caps,
          truncation=lost,missed_targets=taxonomy,paired_user_bootstrap=comparisons,
          graph_limitations='Latest anchor view and first historical message; capped histories and top-L; no edge is not proof of no relationship'))
        segment_rows=[]
        a=pd.read_csv(Path(by['E01_target']['output'])/'evaluation/segments.csv')
        for experiment in ['E02_history','E03_directional','E04_hybrid']:
            b=pd.read_csv(Path(by[experiment]['output'])/'evaluation/segments.csv')
            merged=a.merge(b,on=['dimension','segment'],suffixes=('_pop','_model'))
            for r in merged.itertuples(index=False):
                segment_rows.append(dict(experiment=experiment,dimension=r.dimension,segment=r.segment,
                  queries=r.queries_model,positive_queries=r.positive_queries_model,
                  ndcg_pop=r.ndcg10_positive_macro_pop,ndcg_model=r.ndcg10_positive_macro_model,
                  delta=r.ndcg10_positive_macro_model-r.ndcg10_positive_macro_pop,
                  recall100=r.recall100_positive_macro_model,oracle=r.candidate_oracle_ndcg10_positive_macro_model))
        pd.DataFrame(segment_rows).to_csv(out/'segment_comparison.csv',index=False)


def run(root):
    root=Path(root);base=root/'reports/baseline'
    entries=json.loads((base/'results.json').read_text())
    table=[]
    for fold in sorted({x['fold'] for x in entries}):
        values=[x for x in entries if x['fold']==fold]
        if not any(x['experiment']=='E04_hybrid' for x in values):
            continue
        reference=next(x for x in values if x['experiment']=='E04_hybrid')
        c=json.loads((Path(reference['output'])/'evaluation/experiment.json').read_text())['model_config']['baseline_config']
        diagnose_fold(values,c,base/fold)
        pop=next(x for x in values if x['experiment']=='E01_target')['metrics']['ndcg10_positive_macro']
        best=max(x['metrics']['ndcg10_positive_macro'] for x in values if x['experiment'] in ['E01_target','E02_history','E03_directional'])
        for x in values:
            row=dict(fold=fold,experiment=x['experiment'],**x['metrics'])
            ndcg=x['metrics']['ndcg10_positive_macro'];oracle=x['metrics']['candidate_oracle_ndcg10_positive_macro']
            row.update(gain_abs_vs_pop=ndcg-pop,gain_relative_vs_pop=ndcg/pop-1,
              gain_abs_vs_best_standalone=ndcg-best,retrieval_headroom=1-oracle,
              ranking_headroom=oracle-ndcg,evaluation_seconds=x['evaluation_seconds'],output=x['output'])
            metadata=json.loads((Path(x['output'])/'evaluation/experiment.json').read_text())
            row['process_peak_ram_bytes']=metadata['process_peak_ram_bytes']
            table.append(row)
    pd.DataFrame(table).to_csv(base/'experiments.csv',index=False)
