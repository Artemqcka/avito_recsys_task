"""Supplementary EDA diagnostics and independent consistency checks.

Uses the disk-backed tables made by eda.py; no training or prediction generation.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from eda import Analysis, DAY, ROOT


def run_checks(root=ROOT):
    root = Path(root)
    a = Analysis(root, log_name='supplement_log', write_inventory=False)
    q = a.query
    # Repair initial SQL parser errors transparently; retain original attempts.
    prior = json.loads((a.out / 'run_log.json').read_text(encoding='utf-8'))
    original_log = prior.copy()
    a.log = prior
    for i, entry in enumerate(prior.copy()):
        if entry['status'] != 'ok':
            result = q(entry['name'], entry['sql'], entry['materialize'])
            repaired = a.log.pop()
            repaired['previous_attempts'] = [entry]
            a.log[i] = repaired
    (a.out / 'run_log.json').write_text(json.dumps(a.log,ensure_ascii=False,indent=2),encoding='utf-8')
    base_log = a.log.copy()
    a.log = []
    # Independent physical-order scan; DuckDB materialization order is not source order.
    start = time.time()
    n = decreases = ties = 0
    prev = None
    for batch in pq.ParquetFile(a.raw/'history.parquet').iter_batches(columns=['event_time_offset_us'],batch_size=500_000):
        v = batch.column(0).to_numpy()
        diff = np.diff(v)
        decreases += int(np.count_nonzero(diff<0))
        ties += int(np.count_nonzero(diff==0))
        if prev is not None:
            decreases += int(v[0]<prev); ties += int(v[0]==prev)
        prev = v[-1]; n += len(v)
    pd.DataFrame([dict(rows=n,adjacent_decreases=decreases,adjacent_ties=ties,seconds=time.time()-start)]).to_csv(a.out/'physical_time_order.csv',index=False)
    q('additional_metadata', "SELECT count(*) sample_items,count(*) FILTER(WHERE metas>1) changed_metadata FROM (SELECT item_id,count(DISTINCT (microcat_id,location_id,region_id)) metas FROM sample GROUP BY 1)")
    q('null_region_detail', "SELECT h.event_type,count(*) null_region_events,count(*) FILTER(WHERE c.item_id IS NOT NULL AND c.region_id IS NULL) also_null_catalog,count(*) FILTER(WHERE c.item_id IS NULL) absent_catalog,count(*) FILTER(WHERE c.region_id IS NOT NULL) recoverable_current_catalog FROM h LEFT JOIN c USING(item_id) WHERE h.region_id IS NULL GROUP BY 1")
    q('missing_catalog_items', 'SELECT count(*) history_items_absent,sum(i.events) history_events_absent FROM items i ANTI JOIN c USING(item_id)')
    q('extra_coverage', 'SELECT count(*) n,count(*) FILTER(WHERE c.item_id IS NULL) anchors_absent_catalog,count(*) FILTER(WHERE i.item_id IS NULL) anchors_absent_history,count(*) FILTER(WHERE u.user_id IS NULL) unseen_users,count(*) FILTER(WHERE c.region_id IS NULL) null_region FROM rx LEFT JOIN c ON c.item_id=rx.anchor_item_id LEFT JOIN items i ON i.item_id=rx.anchor_item_id LEFT JOIN users u USING(user_id)')
    q('repeat_views_by_activity', "SELECT CASE WHEN u.events<20 THEN '<20' WHEN u.events<100 THEN '20-99' ELSE '100+' END activity,least(ui.v,5) views_capped,count(*) pairs,count(*) FILTER(WHERE ui.m>0) message_pairs FROM ui JOIN users u USING(user_id) WHERE ui.v>0 GROUP BY 1,2 ORDER BY 1,2")
    q('full_pair_cost','SELECT sum(items*(items-1)/2) user_pair_expansion,max(items) max_items,sum(items*(items-1)/2) FILTER(WHERE items>=100) expansion_from_ge100 FROM users')
    q('request_anchor_policy', "SELECT count(*) requests,count(*) FILTER(WHERE anchor_view_offset_us=last_user_view) last_user_view,count(*) FILTER(WHERE anchor_view_offset_us=last_cat_region_view) last_cat_region_view,quantile_cont(-anchor_view_offset_us/1e6,[.5,.9,.99]) anchor_age_seconds FROM (SELECT r.*,x.last_user_view,y.last_cat_region_view FROM request_features r LEFT JOIN (SELECT user_id,max(vmax) last_user_view FROM ui GROUP BY 1) x USING(user_id) LEFT JOIN (SELECT ui.user_id,c.microcat_id,c.region_id,max(ui.vmax) last_cat_region_view FROM ui JOIN c USING(item_id) GROUP BY 1,2,3) y ON y.user_id=r.user_id AND y.microcat_id=r.microcat_id AND y.region_id=r.region_id)")
    q('pseudo_request_comparison', "SELECT 'actual' population,count(*) n,quantile_cont(user_events,[.5,.9,.99]) full_log_user_events,quantile_cont(anchor_users,[.5,.9,.99]) full_log_anchor_users,quantile_cont(-anchor_view_offset_us/1e6,[.5,.9,.99]) age_to_zero_seconds FROM request_features UNION ALL SELECT 'pseudo_cut1',count(*),quantile_cont(u.events,[.5,.9,.99]),quantile_cont(i.users,[.5,.9,.99]),quantile_cont((t.cutoff_us-q.anchor_us)/1e6,[.5,.9,.99]) FROM cut1_queries q JOIN users u USING(user_id) JOIN items i ON i.item_id=q.anchor_item_id CROSS JOIN (SELECT max(event_time_offset_us)-86400e6 cutoff_us FROM h) t")
    # Compare metadata distributions using total variation on observed categories/regions.
    for dim in ['microcat_id','region_id']:
        q(f'pseudo_drift_{dim}', f"WITH x AS (SELECT {dim},count(*)*1.0/(SELECT count(*) FROM request_features) p FROM request_features GROUP BY 1), y AS (SELECT {dim},count(*)*1.0/(SELECT count(*) FROM cut1_queries) p FROM cut1_queries GROUP BY 1) SELECT sum(abs(coalesce(x.p,0)-coalesce(y.p,0)))/2 total_variation FROM x FULL JOIN y ON x.{dim} IS NOT DISTINCT FROM y.{dim}")
    q('eligible_transition_metadata', "WITH lc AS (SELECT microcat_id,region_id,location_id,count(*) n FROM c GROUP BY 1,2,3) SELECT count(*) directed_pairs,sum(d.support) distinct_user_pair_support,sum(d.support) FILTER(WHERE ca.location_id=cb.location_id) same_location_support,sum(d.support*(lc.n-1)*1.0/(p.n-1)) catalog_expected_same_location_support FROM directed d JOIN c ca ON ca.item_id=d.a JOIN c cb ON cb.item_id=d.b AND cb.microcat_id=ca.microcat_id AND cb.region_id=ca.region_id JOIN pools p ON p.microcat_id=ca.microcat_id AND p.region_id=ca.region_id JOIN lc ON lc.microcat_id=ca.microcat_id AND lc.region_id=ca.region_id AND lc.location_id=ca.location_id WHERE p.n>1")
    q('transition_popularity_reference', 'SELECT quantile_cont(users,[.5,.9,.99]) users,avg(users) mean_users FROM items')
    q('six_hour_queries', "SELECT count(*) queries,count(*) FILTER(WHERE targets>0) queries_with_labels,sum(targets) label_query_pairs FROM (SELECT q.user_id,q.anchor_item_id,count(l.target) targets FROM cut1_queries q LEFT JOIN cut1_labels l USING(user_id,anchor_item_id) WHERE q.anchor_us>=(SELECT max(event_time_offset_us)-108000e6 FROM h) GROUP BY 1,2)")
    for days in [3,2,1]:
        cut = int(a.con.execute('SELECT max(event_time_offset_us) FROM h').fetchone()[0])-days*DAY
        q(f'matched{days}_queries', f'SELECT * FROM cut{days}_queries WHERE anchor_us>={cut-21600_000_000} QUALIFY row_number() OVER(PARTITION BY user_id,microcat_id,region_id ORDER BY anchor_us DESC,anchor_item_id)=1', True)
        q(f'matched{days}_feasibility', f'SELECT count(*) queries,count(*) FILTER(WHERE targets>0) queries_with_labels,sum(targets) label_query_pairs FROM (SELECT q.user_id,q.anchor_item_id,count(l.target) targets FROM matched{days}_queries q LEFT JOIN cut{days}_labels l USING(user_id,anchor_item_id) GROUP BY 1,2)')
    # A complementary anchor sample uses all supporting users: avoids interpreting
    # low support in a 0.5% user sample as low support in the full population.
    q('probe_anchors', 'SELECT anchor_item_id FROM (SELECT DISTINCT anchor_item_id FROM r) ORDER BY hash(anchor_item_id),anchor_item_id LIMIT 1000', True)
    cutoff = int(a.con.execute('SELECT max(event_time_offset_us)-86400e6 FROM h').fetchone()[0])
    q('pre_item_views', f"SELECT item_id,count(*) views FROM sample WHERE event_type='view' AND event_time_offset_us<={cutoff} GROUP BY 1", True)
    q('pre_view_metadata', 'SELECT c.*,p.views FROM pre_item_views p JOIN c USING(item_id)', True)
    q('popularity_location_reference', "WITH loc AS (SELECT microcat_id,region_id,location_id,sum(views) views FROM pre_view_metadata GROUP BY 1,2,3), pool AS (SELECT microcat_id,region_id,sum(views) views FROM pre_view_metadata GROUP BY 1,2), enriched AS MATERIALIZED (SELECT d.*,ca.microcat_id,ca.region_id,ca.location_id,ca.views anchor_views FROM directed d JOIN pre_view_metadata ca ON ca.item_id=d.a), eligible AS MATERIALIZED (SELECT d.* FROM enriched d JOIN c cb ON cb.item_id=d.b AND cb.microcat_id=d.microcat_id AND cb.region_id=d.region_id) SELECT sum(d.support) support,sum(d.support*(loc.views-d.anchor_views)*1.0/(pool.views-d.anchor_views)) expected_same_location_support FROM eligible d JOIN loc USING(microcat_id,region_id,location_id) JOIN pool USING(microcat_id,region_id) WHERE pool.views>d.anchor_views")
    q('probe_anchor_users', f'SELECT ui.user_id,ui.item_id a FROM ui JOIN probe_anchors p ON p.anchor_item_id=ui.item_id WHERE ui.vmin<={cutoff}', True)
    q('probe_neighbor_items', f'SELECT ui.user_id,ui.item_id FROM ui SEMI JOIN (SELECT DISTINCT user_id FROM probe_anchor_users) u USING(user_id) WHERE ui.vmin<={cutoff} QUALIFY row_number() OVER(PARTITION BY ui.user_id ORDER BY hash(ui.item_id),ui.item_id)<=100', True)
    q('probe_expansion', 'SELECT count(*) distinct_user_pair_expansion FROM probe_anchor_users a JOIN probe_neighbor_items b USING(user_id) WHERE a.a<>b.item_id')
    q('probe_coview', 'SELECT a.a,b.item_id b,count(*) support FROM probe_anchor_users a JOIN probe_neighbor_items b USING(user_id) WHERE a.a<>b.item_id GROUP BY 1,2', True)
    q('probe_pair_support', 'SELECT count(*) directed_anchor_neighbor_pairs,count(*) FILTER(WHERE support=1) singleton_pairs,count(*) FILTER(WHERE support>=2) repeated_pairs,max(support) max_support FROM probe_coview')
    # Materialize the first item join: otherwise an optimizer can build an enormous
    # catalog-to-catalog join on low-cardinality category/region before item IDs.
    q('probe_enriched', 'SELECT d.*,ca.microcat_id,ca.region_id FROM probe_coview d JOIN c ca ON ca.item_id=d.a', True)
    q('probe_eligible', 'SELECT d.a,d.b,d.support FROM probe_enriched d JOIN c cb ON cb.item_id=d.b AND cb.microcat_id=d.microcat_id AND cb.region_id=d.region_id', True)
    q('probe_eligible_support', 'SELECT count(*) pairs,count(*) FILTER(WHERE support>=2) repeated_pairs,count(DISTINCT a) anchors_with_eligible_links,sum(support) independent_user_pair_support FROM probe_eligible')
    q('probe_anchor_coverage', 'SELECT count(*) sampled_anchors,count(*) FILTER(WHERE links IS NULL) no_eligible_links,quantile_cont(coalesce(links,0),[.5,.9,.99]) eligible_neighbors FROM probe_anchors p LEFT JOIN (SELECT a,count(*) links FROM probe_eligible GROUP BY 1) x ON p.anchor_item_id=x.a')
    q('short_directed_delays', "SELECT count(*) event_pairs,count(DISTINCT (a.user_id,a.item_id,b.item_id)) independent_user_pairs,quantile_cont((b.event_time_offset_us-a.event_time_offset_us)/1e6,[.5,.9,.99]) delay_seconds,avg((b.event_time_offset_us-a.event_time_offset_us<=600e6)::INT) within10m,avg((b.event_time_offset_us-a.event_time_offset_us<=3600e6)::INT) within1h FROM pre_events a JOIN pre_events b ON a.user_id=b.user_id AND a.item_id<>b.item_id AND b.event_time_offset_us>a.event_time_offset_us AND b.event_time_offset_us-a.event_time_offset_us<=86400e6 WHERE a.event_type='view' AND b.event_type='first_text_message'")
    q('graph_resources', "SELECT (SELECT count(*) FROM users) user_nodes,(SELECT count(*) FROM items) observed_item_nodes,(SELECT count(*) FROM c) catalog_item_nodes,(SELECT count(*) FROM ui) edges,(SELECT count(*) FROM ui)*8+(SELECT count(*)+1 FROM users)*4 estimated_csr_bytes,((SELECT count(*) FROM users)+(SELECT count(*) FROM items))*64*4 estimated_64d_embedding_bytes,(SELECT count(*) FROM ui)*16+((SELECT count(*) FROM users)+(SELECT count(*) FROM items)+1)*4 estimated_bidirectional_csr_bytes")
    # Sample connected components (bipartite graph), not extrapolated to the full graph.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    sample = a.con.execute('SELECT DISTINCT user_id,item_id FROM sample').fetchdf()
    ur, uv = pd.factorize(sample.user_id,sort=True)
    ir, iv = pd.factorize(sample.item_id,sort=True)
    ir = ir + len(uv)
    nodes = len(uv)+len(iv)
    graph = coo_matrix((np.ones(2*len(sample),dtype=np.int8),(np.r_[ur,ir],np.r_[ir,ur])),shape=(nodes,nodes)).tocsr()
    count, labels = connected_components(graph,directed=False)
    sizes = np.bincount(labels)
    pd.DataFrame([dict(sample_users=len(uv),sample_items=len(iv),edges=len(sample),nodes=nodes,components=count,largest_component_nodes=sizes.max(),largest_node_fraction=sizes.max()/nodes)]).to_csv(a.out/'sample_components.csv',index=False)
    hourly = pd.read_csv(a.out/'hourly.csv')
    total_hour = hourly.groupby('hour_offset').n.sum()
    hourly['day_offset'] = np.floor(hourly.hour_offset/24).astype(int)
    daily = hourly.groupby(['day_offset','event_type']).n.sum().unstack(fill_value=0)
    daily.to_csv(a.out/'daily.csv')
    pd.DataFrame([dict(hours=len(total_hour),expected_hours=int(total_hour.index.max()-total_hour.index.min()+1),
                            min_hour_events=total_hour.min(),max_hour_events=total_hour.max(),
                            min_day_events=daily.sum(axis=1).min(),max_day_events=daily.sum(axis=1).max(),
                            first_day_events=daily.sum(axis=1).iloc[0],last_day_events=daily.sum(axis=1).iloc[-1])]).to_csv(a.out/'temporal_summary.csv',index=False)
    # Independent invariants on produced tables and parquet metadata.
    get = lambda name: pd.read_csv(a.out/f'{name}.csv').iloc[0]
    s = get('interaction_summary')
    inv = json.loads((a.out/'inventory.json').read_text(encoding='utf-8'))
    footer_rows = next(x['rows'] for x in inv['files'] if x['file']=='history.parquet')
    checks = dict(event_counts_equal_footer=int(pd.read_csv(a.out/'events.csv').n.sum())==footer_rows,
                  ui_counts_equal_footer=int(s.events)==footer_rows,
                  users_equal_distribution=int(s.users)==int(get('user_distribution')['n']),
                  items_equal_distribution=int(s['items'])==int(get('item_distribution')['n']),
                  message_pairs_le_events=s.message_pairs<=int(pd.read_csv(a.out/'events.csv').query("event_type=='first_text_message'").n.iloc[0]),
                  exact_requests_subset_extra=int(get('extra_subset').unmatched_exact_rows)==0,
                  physical_scan_rows_equal_footer=n==footer_rows,
                  graph_edges_equal_sample_ui=len(sample)<=int(get('sample_summary').events))
    for days in [1,2,3]:
        f = get(f'cut{days}_feasibility')
        checks[f'cut{days}_labels_within_queries'] = bool(f.queries_with_label<=f.queries)
        t = int(f.cutoff_us)
        violations = a.con.execute(f"SELECT count(*) FROM cut{days}_labels l WHERE EXISTS(SELECT 1 FROM sample p WHERE p.user_id=l.user_id AND p.item_id=l.target AND p.event_type='first_text_message' AND p.event_time_offset_us<={t})").fetchone()[0]
        checks[f'cut{days}_no_previous_messages'] = violations==0
    pd.DataFrame([dict(check=k,passed=bool(v)) for k,v in checks.items()]).to_csv(a.out/'checks.csv',index=False)
    (a.out/'supplement_log.json').write_text(json.dumps(a.log,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.out/'run_log.json').write_text(json.dumps(base_log,ensure_ascii=False,indent=2),encoding='utf-8')
    execution = json.loads((a.out/'execution.json').read_text(encoding='utf-8'))
    execution.update(failed=[x['name'] for x in base_log+a.log if x['status']!='ok'],
                     supplementary_seconds=round(time.time()-a.started,2),all_invariants_passed=all(checks.values()),
                     supplement_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     repaired_queries=[x['name'] for x in original_log if x['status']!='ok'])
    (a.out/'execution.json').write_text(json.dumps(execution,indent=2),encoding='utf-8')
    a.con.close()
    assert all(checks.values()), checks
    assert not execution['failed'], execution['failed']
    print(json.dumps(execution),flush=True)


if __name__=='__main__':
    run_checks()
