"""Task 01 only: reproducible, disk-backed descriptive analysis; no model fitting.

Run from the repository root: python scripts/eda.py
The notebook calls the same run() function. SQL, timings, failures, environment,
and source-file fingerprints are saved alongside the resulting CSV tables.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.vendor').exists():
    sys.path.insert(0, str(ROOT / '.vendor'))
import duckdb
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

DAY = 86_400_000_000


def extract_data(root: Path) -> Path:
    """Extract only known inputs, never overwrite raw files or extract arbitrary paths."""
    raw = root / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    names = ['README.md', 'catalog.parquet', 'history.parquet',
             'requests.parquet', 'requests_extra.parquet']
    if all((raw / n).exists() for n in names):
        return raw
    outer = root / 'data/bootcamp_w1_2027.zip'
    inner = root / 'data/bootcamp_w1_2027/public_dataset.zip'
    if not inner.exists():
        inner.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(outer) as z, z.open('bootcamp_w1_2027/public_dataset.zip') as src, inner.open('wb') as dst:
            import shutil
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    with zipfile.ZipFile(inner) as z:
        for name in names:
            if not (raw / name).exists():
                with z.open(name) as src, (raw / name).open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src, dst)
    return raw


class Analysis:
    def __init__(self, root=ROOT, memory='2GB', threads=4, log_name='run_log', write_inventory=True):
        self.root = Path(root)
        self.raw = extract_data(self.root)
        self.out = self.root / 'reports/eda'
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / f'{log_name}.json'
        work = self.root / 'data/eda_work'
        work.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(work / 'analysis.duckdb'))
        self.con.execute(f"SET memory_limit='{memory}'")
        self.con.execute(f"SET threads={int(threads)}")
        self.con.execute("SET preserve_insertion_order=false")
        self.con.execute(f"SET temp_directory='{(work / 'tmp').as_posix()}'")
        self.con.execute("SET max_temp_directory_size='40GB'")
        self.con.execute('CREATE TABLE IF NOT EXISTS eda_cache(name VARCHAR PRIMARY KEY, fingerprint VARCHAR)')
        self.source_key = json.dumps([(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(self.raw.glob('*.parquet'))]) + duckdb.__version__
        for name, file in [('h', 'history'), ('c', 'catalog'), ('r', 'requests'), ('rx', 'requests_extra')]:
            self.con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{(self.raw / (file + '.parquet')).as_posix()}')")
        self.log = []
        self.started = time.time()
        self.script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if write_inventory:
            self.inventory(memory, threads)

    def inventory(self, memory, threads):
        files = []
        for p in sorted(self.raw.glob('*.parquet')):
            f = pq.ParquetFile(p)
            files.append(dict(file=p.name, bytes=p.stat().st_size, rows=f.metadata.num_rows,
                              row_groups=f.metadata.num_row_groups, schema=str(f.schema_arrow),
                              uncompressed_bytes=sum(f.metadata.row_group(i).total_byte_size for i in range(f.metadata.num_row_groups)),
                              nulls_from_footer={col: sum(f.metadata.row_group(i).column(j).statistics.null_count
                                  if f.metadata.row_group(i).column(j).statistics and f.metadata.row_group(i).column(j).statistics.has_null_count else 0
                                  for i in range(f.metadata.num_row_groups)) for j, col in enumerate(f.schema_arrow.names)}))
        env = dict(python=sys.version, platform=platform.platform(), cpu=platform.processor(),
                   logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
                   ram=psutil.virtual_memory()._asdict(), disk=psutil.disk_usage(str(self.root))._asdict(),
                   memory_limit=memory, threads=threads,
                   versions={m: importlib.metadata.version(m) for m in ['duckdb', 'numpy', 'pandas', 'pyarrow', 'psutil']}, files=files,
                   sample_rule='DuckDB hash(user_id) % 200 = 0; deterministic with pinned DuckDB version',
                   source_fingerprint='file size + footer schema + row counts; not full content SHA256')
        try:
            env['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'], text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError) as e:
            env['gpu'] = str(e)
        (self.out / 'inventory.json').write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding='utf-8')

    def query(self, name, sql, materialize=False):
        """Persist every statement and its status. Resume expensive materializations safely."""
        start = time.time()
        print(name, flush=True)
        # SECONDS is a reserved interval keyword in DuckDB.
        sql = sql.replace(' seconds FROM', ' delay_seconds FROM').replace(' seconds,count', ' delay_seconds,count')
        entry = dict(name=name, sql=sql, materialize=materialize)
        try:
            if materialize:
                exists = self.con.execute('SELECT count(*) FROM information_schema.tables WHERE table_name=?', [name]).fetchone()[0]
                fingerprint = hashlib.sha256((sql+self.source_key).encode()).hexdigest()
                cached = self.con.execute('SELECT fingerprint FROM eda_cache WHERE name=?',[name]).fetchone()
                if exists and cached and cached[0] == fingerprint:
                    entry['cached'] = True
                else:
                    self.con.execute(f'DROP TABLE IF EXISTS {name}')
                    self.con.execute(f'CREATE TABLE {name} AS {sql}')
                    self.con.execute('INSERT OR REPLACE INTO eda_cache VALUES (?,?)',[name,fingerprint])
                result = None
            else:
                result = self.con.execute(sql).fetchdf()
                result.to_csv(self.out / f'{name}.csv', index=False)
                entry['rows'] = len(result)
            entry['status'] = 'ok'
            return result
        except Exception as e:
            entry.update(status='failed', error=str(e))
            print(f'FAILED {name}: {e}', flush=True)
            return None
        finally:
            entry['seconds'] = round(time.time() - start, 3)
            entry['process_rss_bytes'] = psutil.Process().memory_info().rss
            self.log.append(entry)
            self.log_path.write_text(json.dumps(self.log, ensure_ascii=False, indent=2), encoding='utf-8')

    def describe(self, name, table, columns):
        sql = ' UNION ALL '.join(f"SELECT '{col}' AS measure, count(*) n, min({col}) minimum, quantile_cont({col},[.5,.9,.95,.99]) quantiles, max({col}) maximum, avg({col}) mean FROM {table}" for col in columns)
        return self.query(name, sql)

    def run(self):
        q = self.query
        q('events', "SELECT event_type,count(*) n,count(DISTINCT user_id) users,count(DISTINCT item_id) items,min(event_time_offset_us) min_us,max(event_time_offset_us) max_us,count(*) FILTER(WHERE event_time_offset_us>0) after_zero,count(*) FILTER(WHERE event_time_offset_us%1000000<>0) subsecond FROM h GROUP BY 1")
        q('hourly', f"SELECT floor(event_time_offset_us/{DAY / 24})::BIGINT hour_offset,event_type,count(*) n FROM h GROUP BY 1,2 ORDER BY 1,2")
        q('history_nulls', "SELECT " + ','.join(f'count(*) FILTER(WHERE {x} IS NULL) AS {x}' for x in ['user_id','item_id','event_type','event_time_offset_us','microcat_id','location_id','region_id']) + ' FROM h')
        q('catalog_integrity', "SELECT count(*) rows,count(DISTINCT item_id) items,count(DISTINCT microcat_id) microcats,count(DISTINCT location_id) locations,count(DISTINCT region_id) regions FROM c")
        q('catalog_conflicts', "SELECT count(*) repeated_ids,sum(n-1) extra_rows,count(*) FILTER(WHERE metas>1) conflicting_ids FROM (SELECT item_id,count(*) n,count(DISTINCT (microcat_id,location_id,region_id)) metas FROM c GROUP BY item_id HAVING count(*)>1)")
        q('ui', "SELECT user_id,item_id,count(*) n,count(*) FILTER(WHERE event_type='view') v,count(*) FILTER(WHERE event_type='favorite') f,count(*) FILTER(WHERE event_type='first_text_message') m,min(event_time_offset_us) first_us,max(event_time_offset_us) last_us,min(event_time_offset_us) FILTER(WHERE event_type='view') vmin,max(event_time_offset_us) FILTER(WHERE event_type='view') vmax,min(event_time_offset_us) FILTER(WHERE event_type='favorite') fmin,min(event_time_offset_us) FILTER(WHERE event_type='first_text_message') mmin FROM h GROUP BY user_id,item_id", True)
        q('users', 'SELECT user_id,sum(n) events,count(*) items,sum(v) views,sum(f) favorites,sum(m) messages FROM ui GROUP BY user_id', True)
        q('items', 'SELECT item_id,sum(n) events,count(*) users,sum(v) views,sum(f) favorites,sum(m) messages FROM ui GROUP BY item_id', True)
        q('interaction_summary', "SELECT count(*) pairs,count(DISTINCT user_id) users,count(DISTINCT item_id) items,sum(n) events,count(*) FILTER(WHERE v>0) view_pairs,count(*) FILTER(WHERE f>0) favorite_pairs,count(*) FILTER(WHERE m>0) message_pairs,count(*) FILTER(WHERE v>0 AND f>0) view_favorite,count(*) FILTER(WHERE v>0 AND m>0) view_message,count(*) FILTER(WHERE f>0 AND m>0) favorite_message,count(*) FILTER(WHERE v>1) repeated_view_pairs,sum(v-1) FILTER(WHERE v>1) extra_views,sum(greatest(v-1,0)+greatest(f-1,0)+greatest(m-1,0)) repeated_ui_event_extras FROM ui")
        self.describe('user_distribution','users',['events','items','views','favorites','messages'])
        self.describe('item_distribution','items',['events','users','views','favorites','messages'])
        for entity in ['users','items']:
            q(f'{entity}_segments', f"SELECT count(*) n,count(*) FILTER(WHERE favorites=0 AND messages=0) views_only,count(*) FILTER(WHERE favorites>0) with_favorites,count(*) FILTER(WHERE messages>0) with_messages,count(*) FILTER(WHERE events=1) single_event,count(*) FILTER(WHERE events>=100) events_ge100,sum(events) FILTER(WHERE events>=100) events_from_ge100 FROM {entity}")
            q(f'{entity}_concentration', f"SELECT frac,sum(events) mass,sum(events) FILTER(WHERE rank_fraction<=frac) head_mass FROM (SELECT events,row_number() OVER(ORDER BY events DESC)*1.0/count(*) OVER() rank_fraction FROM {entity}), (VALUES (.001),(.01),(.1)) x(frac) GROUP BY frac ORDER BY frac")
        q('item_singletons', 'SELECT count(*) n,count(*) FILTER(WHERE users=1) one_user_items,sum(events) FILTER(WHERE users=1) one_user_events FROM items')
        q('funnel', "SELECT count(*) pairs,sum(v) view_events,count(*) FILTER(WHERE v>0) view_pairs,count(*) FILTER(WHERE f>0) favorite_pairs,count(*) FILTER(WHERE m>0) message_pairs,count(*) FILTER(WHERE vmin<=fmin) view_before_favorite,count(*) FILTER(WHERE vmin<=mmin) view_before_message,count(*) FILTER(WHERE fmin<=mmin) favorite_before_message,count(*) FILTER(WHERE f>0 AND (v=0 OR vmin>fmin)) favorite_without_preceding_view,count(*) FILTER(WHERE m>0 AND (v=0 OR vmin>mmin)) message_without_preceding_view,count(*) FILTER(WHERE m>1) repeated_message_pairs FROM ui")
        q('funnel_delays', "SELECT 'view_favorite' transition,count(*) n,quantile_cont((fmin-vmin)/1e6,[.5,.9,.95,.99]) seconds FROM ui WHERE vmin<=fmin UNION ALL SELECT 'view_message',count(*),quantile_cont((mmin-vmin)/1e6,[.5,.9,.95,.99]) FROM ui WHERE vmin<=mmin UNION ALL SELECT 'favorite_message',count(*),quantile_cont((mmin-fmin)/1e6,[.5,.9,.95,.99]) FROM ui WHERE fmin<=mmin")
        q('metadata_join', "SELECT count(*) events,count(*) FILTER(WHERE c.item_id IS NULL) absent_catalog,count(*) FILTER(WHERE h.microcat_id IS DISTINCT FROM c.microcat_id AND c.item_id IS NOT NULL) microcat_mismatch,count(*) FILTER(WHERE h.location_id IS DISTINCT FROM c.location_id AND c.item_id IS NOT NULL) location_mismatch,count(*) FILTER(WHERE h.region_id IS DISTINCT FROM c.region_id AND c.item_id IS NOT NULL) region_mismatch FROM h LEFT JOIN c USING(item_id)")
        q('catalog_cold', "SELECT count(*) catalog_items,count(*) FILTER(WHERE i.item_id IS NULL) unseen_items FROM c LEFT JOIN items i USING(item_id)")
        q('pools', 'SELECT microcat_id,region_id,count(*) n FROM c GROUP BY 1,2', True)
        self.describe('pool_distribution','pools',['n'])
        q('metadata_cardinality', 'SELECT count(DISTINCT microcat_id) microcats,count(DISTINCT location_id) locations,count(DISTINCT region_id) regions,count(DISTINCT (microcat_id,region_id)) cat_region FROM c')
        for dim in ['microcat_id','location_id','region_id']:
            q(f'catalog_{dim}', f'SELECT {dim},count(*) n FROM c GROUP BY 1 ORDER BY n DESC')
        q('location_regions','SELECT count(*) locations,count(*) FILTER(WHERE regions>1) multi_region_locations FROM (SELECT location_id,count(DISTINCT region_id) regions FROM c GROUP BY 1)')
        for name in ['r','rx']:
            q(f'{name}_integrity',f"SELECT count(*) n,count(DISTINCT request_id) request_ids,count(DISTINCT user_id) users,count(DISTINCT anchor_item_id) anchors,min(anchor_view_offset_us) min_us,max(anchor_view_offset_us) max_us,count(*) FILTER(WHERE request_id IS NULL OR user_id IS NULL OR anchor_item_id IS NULL OR anchor_view_offset_us IS NULL) null_rows FROM {name}")
        q('extra_subset', 'SELECT count(*) unmatched_exact_rows FROM r ANTI JOIN rx USING(request_id,user_id,anchor_item_id,anchor_view_offset_us)')
        q('request_features', "SELECT r.*,c.microcat_id,c.location_id,c.region_id,i.events anchor_events,i.users anchor_users,u.events user_events,u.items user_items,p.n pool_items,ui.vmin,ui.vmax,ui.mmin FROM r LEFT JOIN c ON c.item_id=r.anchor_item_id LEFT JOIN items i ON i.item_id=r.anchor_item_id LEFT JOIN users u USING(user_id) LEFT JOIN pools p ON p.microcat_id=c.microcat_id AND p.region_id=c.region_id LEFT JOIN ui ON ui.user_id=r.user_id AND ui.item_id=r.anchor_item_id", True)
        q('request_coverage', "SELECT count(*) n,count(*) FILTER(WHERE microcat_id IS NULL) anchor_not_catalog,count(*) FILTER(WHERE anchor_events IS NULL) anchor_not_history,count(*) FILTER(WHERE user_events IS NULL) unseen_user,count(*) FILTER(WHERE anchor_users<=1) singleton_anchors,count(*) FILTER(WHERE anchor_users<=5) anchors_le5_users,count(*) FILTER(WHERE vmin IS NULL) no_user_anchor_view,count(*) FILTER(WHERE anchor_view_offset_us=vmax) anchor_is_last_pair_view,count(*) FILTER(WHERE pool_items-1<10) pool_below10,count(*) FILTER(WHERE mmin IS NOT NULL) already_messaged_anchor FROM request_features")
        self.describe('request_distributions','request_features',['anchor_events','anchor_users','user_events','user_items','pool_items'])
        q('request_anchor_matches', "SELECT count(*) requests,sum(matches) matched_events,count(*) FILTER(WHERE matches=0) unmatched_requests FROM (SELECT r.request_id,count(h.user_id) matches FROM r LEFT JOIN h ON h.user_id=r.user_id AND h.item_id=r.anchor_item_id AND h.event_time_offset_us=r.anchor_view_offset_us AND h.event_type='view' GROUP BY r.request_id)")
        q('request_after_anchor', 'SELECT count(*) events_after_anchor,count(DISTINCT r.request_id) requests_with_later_events,count(*) FILTER(WHERE h.event_type=\'first_text_message\') later_messages FROM r JOIN h ON h.user_id=r.user_id AND h.event_time_offset_us>r.anchor_view_offset_us')
        q('request_pool_coverage', "WITH blocked AS (SELECT ui.user_id,ui.item_id,c.microcat_id,c.region_id FROM ui JOIN c USING(item_id) WHERE ui.mmin IS NOT NULL) SELECT count(*) requests,min(eligible_proxy) min_pool,count(*) FILTER(WHERE eligible_proxy<10) insufficient FROM (SELECT r.request_id,max(r.pool_items)-1-count(b.item_id) eligible_proxy FROM request_features r LEFT JOIN blocked b ON b.user_id=r.user_id AND b.microcat_id=r.microcat_id AND b.region_id=r.region_id AND b.item_id<>r.anchor_item_id GROUP BY r.request_id)")
        q('sample', 'SELECT * FROM h WHERE hash(user_id)%200=0', True)
        q('sample_summary', 'SELECT count(*) events,count(DISTINCT user_id) users,count(DISTINCT item_id) items,min(event_time_offset_us) min_us,max(event_time_offset_us) max_us FROM sample')
        q('sample_metadata_changes', 'SELECT count(*) items,count(*) FILTER(WHERE metas>1) multiple_metadata FROM (SELECT item_id,count(DISTINCT (microcat_id,location_id,region_id)) metas FROM sample GROUP BY item_id)')
        q('seq', 'SELECT *,lag(event_time_offset_us) OVER w prev_us,lag(item_id) OVER w prev_item,lead(event_type) OVER w next_type,lead(event_time_offset_us) OVER w next_us,lead(item_id) OVER w next_item FROM sample WINDOW w AS (PARTITION BY user_id ORDER BY event_time_offset_us,item_id,event_type)', True)
        q('sequence_gaps', "SELECT 'all' segment,count(*) n,quantile_cont((event_time_offset_us-prev_us)/1e6,[.5,.9,.95,.99]) seconds,count(*) FILTER(WHERE event_time_offset_us=prev_us) ties,avg((event_time_offset_us-prev_us<=600e6)::INT) within10m,avg((event_time_offset_us-prev_us<=3600e6)::INT) within1h,avg((event_time_offset_us-prev_us<=21600e6)::INT) within6h,avg((event_time_offset_us-prev_us<=86400e6)::INT) within24h FROM seq WHERE prev_us IS NOT NULL UNION ALL SELECT 'distinct_items',count(*),quantile_cont((event_time_offset_us-prev_us)/1e6,[.5,.9,.95,.99]),count(*) FILTER(WHERE event_time_offset_us=prev_us),avg((event_time_offset_us-prev_us<=600e6)::INT),avg((event_time_offset_us-prev_us<=3600e6)::INT),avg((event_time_offset_us-prev_us<=21600e6)::INT),avg((event_time_offset_us-prev_us<=86400e6)::INT) FROM seq WHERE prev_us IS NOT NULL AND item_id<>prev_item")
        q('next_event', "SELECT event_type,next_type,count(*) n,count(*) FILTER(WHERE item_id<>next_item) cross_item,count(*) FILTER(WHERE next_us=event_time_offset_us) ties,quantile_cont((next_us-event_time_offset_us)/1e6,[.5,.9,.99]) seconds FROM seq WHERE next_type IS NOT NULL GROUP BY 1,2")
        q('cross_transition_repeats', 'SELECT count(*) distinct_user_directed_pairs,sum(n) transitions,count(*) FILTER(WHERE n>1) repeated_pairs FROM (SELECT user_id,prev_item,item_id,count(*) n FROM seq WHERE prev_item<>item_id GROUP BY 1,2,3)')
        q('repeat_view_signal', 'SELECT least(v,5) views_capped,count(*) pairs,count(*) FILTER(WHERE m>0) with_message,count(*) FILTER(WHERE f>0) with_favorite FROM ui WHERE v>0 GROUP BY 1 ORDER BY 1')
        bounds = self.con.execute('SELECT min(event_time_offset_us),max(event_time_offset_us) FROM h').fetchone()
        self.cutoffs(bounds)
        # Full-row equality includes metadata and time; repeated views are counted separately above.
        q('exact_duplicates', 'SELECT coalesce(sum(n-1),0) extra_rows,count(*) groups FROM (SELECT count(*) n FROM h GROUP BY user_id,item_id,event_type,event_time_offset_us,microcat_id,location_id,region_id HAVING count(*)>1)')
        self.finish()

    def cutoffs(self, bounds):
        q = self.query
        lo, hi = bounds
        (self.out / 'time_bounds.json').write_text(json.dumps(dict(min_us=lo,max_us=hi,days=(hi-lo)/DAY)), encoding='utf-8')
        for days in [3,2,1]:
            t = hi - days*DAY
            prefix = f'cut{days}'
            # Latest view per user/item in the preceding 24h is a diagnostic policy,
            # not an inferred official anchor-selection policy. Uses sampled users.
            q(prefix+'_queries', f"SELECT user_id,item_id anchor_item_id,microcat_id,location_id,region_id,max(event_time_offset_us) anchor_us FROM sample WHERE event_type='view' AND event_time_offset_us BETWEEN {t-DAY} AND {t} GROUP BY 1,2,3,4,5", True)
            q(prefix+'_labels', f"SELECT DISTINCT a.user_id,a.anchor_item_id,b.item_id target FROM {prefix}_queries a JOIN sample b ON a.user_id=b.user_id AND a.microcat_id=b.microcat_id AND a.region_id=b.region_id AND a.anchor_item_id<>b.item_id JOIN c ON c.item_id=b.item_id WHERE b.event_type='first_text_message' AND b.event_time_offset_us>{t} AND b.event_time_offset_us<={t+DAY} AND NOT EXISTS(SELECT 1 FROM sample prev WHERE prev.user_id=b.user_id AND prev.item_id=b.item_id AND prev.event_type='first_text_message' AND prev.event_time_offset_us<={t})", True)
            q(prefix+'_feasibility', f"SELECT {t} cutoff_us,{(t-lo)/DAY} history_days,(SELECT count(*) FROM {prefix}_queries) queries,(SELECT count(DISTINCT user_id) FROM {prefix}_queries) query_users,(SELECT count(*) FROM {prefix}_labels) target_query_pairs,(SELECT count(*) FROM (SELECT DISTINCT user_id,anchor_item_id FROM {prefix}_labels)) queries_with_label,(SELECT count(*) FROM sample WHERE event_type='first_text_message' AND event_time_offset_us>{t} AND event_time_offset_us<={t+DAY}) future_message_events")
            q(prefix+'_anchor_age', f'SELECT quantile_cont(({t}-anchor_us)/1e6,[.5,.9,.99]) seconds FROM {prefix}_queries')
            if days != 1:
                continue
            q('pre_items', f'SELECT user_id,item_id,min(event_time_offset_us) first_us,max(event_time_offset_us) last_us FROM sample WHERE event_type=\'view\' AND event_time_offset_us<={t} GROUP BY 1,2 QUALIFY row_number() OVER(PARTITION BY user_id ORDER BY hash(item_id),item_id)<=100', True)
            q('pair_cost', 'SELECT count(*) users,sum(n*(n-1)/2) unordered_pair_expansion,max(n) max_items FROM (SELECT user_id,count(*) n FROM pre_items GROUP BY 1)')
            q('unbounded_pair_cost', f'SELECT count(*) users,sum(n*(n-1)/2) unordered_pair_expansion,max(n) max_items FROM (SELECT user_id,count(DISTINCT item_id) n FROM sample WHERE event_type=\'view\' AND event_time_offset_us<={t} GROUP BY 1)')
            # Pair keys symmetric and support counts independent users (one row per user/item).
            q('coview', 'SELECT a.item_id a,b.item_id b,count(*) support,count(*) FILTER(WHERE abs(a.last_us-b.last_us)<=3600e6) last_views_within1h,count(*) FILTER(WHERE abs(a.last_us-b.last_us)<=86400e6) last_views_within24h FROM pre_items a JOIN pre_items b ON a.user_id=b.user_id AND a.item_id<b.item_id GROUP BY 1,2', True)
            q('pair_support', 'SELECT count(*) pairs,count(*) FILTER(WHERE support=1) singleton_pairs,count(*) FILTER(WHERE support>=2) repeated_pairs,max(support) max_support,count(*) FILTER(WHERE last_views_within1h>0) last_view_1h_pairs,count(*) FILTER(WHERE last_views_within24h>0) last_view_24h_pairs FROM coview')
            # Restrict event histories too, so pathological users cannot create quadratic blowups.
            q('pre_events', f"SELECT * FROM sample WHERE event_time_offset_us<={t} QUALIFY row_number() OVER(PARTITION BY user_id ORDER BY event_time_offset_us DESC,item_id,event_type)<=200", True)
            q('directed', "SELECT a.item_id a,b.item_id b,count(DISTINCT a.user_id) support,count(*) event_pairs,min(b.event_time_offset_us-a.event_time_offset_us)/1e6 min_delay_seconds FROM pre_events a JOIN pre_events b ON a.user_id=b.user_id AND a.item_id<>b.item_id AND b.event_time_offset_us>a.event_time_offset_us AND b.event_time_offset_us-a.event_time_offset_us<=86400e6 WHERE a.event_type='view' AND b.event_type='first_text_message' GROUP BY 1,2", True)
            q('directed_support', 'SELECT count(*) pairs,count(*) FILTER(WHERE support=1) singleton_pairs,count(*) FILTER(WHERE support>=2) repeated_pairs,sum(event_pairs) event_pairs,sum(support) independent_users_support,quantile_cont(min_delay_seconds,[.5,.9,.99]) min_delay_seconds FROM directed')
            # Avoid using the query user's own pre-cutoff interactions as a shared-user shortcut
            # in the user-history diagnostic: this is explicitly repeat-interest coverage.
            q('historical_reach', f"SELECT count(*) label_query_pairs,count(*) FILTER(WHERE co.a IS NOT NULL) coview_reachable,count(*) FILTER(WHERE d.a IS NOT NULL) directed_reachable,count(*) FILTER(WHERE ui.vmin<={t} OR ui.fmin<={t}) target_seen_before FROM {prefix}_labels l LEFT JOIN coview co ON co.a=least(l.anchor_item_id,l.target) AND co.b=greatest(l.anchor_item_id,l.target) LEFT JOIN directed d ON d.a=l.anchor_item_id AND d.b=l.target LEFT JOIN ui ON ui.user_id=l.user_id AND ui.item_id=l.target")
            q('anchor_graph_coverage', "SELECT count(*) requests,count(*) FILTER(WHERE co.item_id IS NULL) no_coview_link,count(*) FILTER(WHERE d.a IS NULL) no_directed_link FROM r LEFT JOIN (SELECT a item_id FROM coview UNION SELECT b FROM coview) co ON co.item_id=r.anchor_item_id LEFT JOIN (SELECT DISTINCT a FROM directed) d ON d.a=r.anchor_item_id")
            q('transition_metadata', 'SELECT count(*) pairs,sum(d.support) user_support,sum(d.support) FILTER(WHERE a.microcat_id=b.microcat_id) same_cat,sum(d.support) FILTER(WHERE a.location_id=b.location_id) same_location,sum(d.support) FILTER(WHERE a.region_id=b.region_id) same_region FROM directed d JOIN c a ON d.a=a.item_id JOIN c b ON d.b=b.item_id')
            q('transition_popularity', 'SELECT quantile_cont(i.users,[.5,.9,.99]) target_users,avg(i.users) mean_target_users FROM directed d JOIN items i ON i.item_id=d.b')
            q('metadata_reference', 'SELECT sum(n*n)*1.0/pow(sum(n),2) same_cat_region_probability FROM pools')
            q('pair_support_by_activity', f"SELECT count(*) users,sum(n*(n-1)/2) potential_pairs,sum(n*(n-1)/2) FILTER(WHERE n>=100) pairs_from_users_ge100 FROM (SELECT user_id,count(DISTINCT item_id) n FROM sample WHERE event_time_offset_us<={t} AND event_type='view' GROUP BY 1)")

    def finish(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        df = pd.read_csv(self.out / 'hourly.csv')
        fig, ax = plt.subplots(figsize=(11,4))
        for event, group in df.groupby('event_type'):
            ax.plot(group.hour_offset/24, group.n, label=event)
        ax.set(yscale='log', xlabel='Days relative to collection time (offset / 86400e6)', ylabel='Events per hour (log scale)')
        ax.legend(); fig.tight_layout(); fig.savefig(self.out / 'events_by_hour.png', dpi=150); plt.close(fig)
        failed = [x['name'] for x in self.log if x['status']!='ok']
        mem = psutil.Process().memory_info()
        summary = dict(elapsed_seconds=round(time.time()-self.started,2),failed=failed,
                       peak_working_set_bytes=getattr(mem,'peak_wset',mem.rss),
                       script_sha256=self.script_hash)
        (self.out / 'execution.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
        self.con.close()
        print(json.dumps(summary), flush=True)


def run(root=ROOT, memory='2GB', threads=4):
    analysis = Analysis(root, memory, threads)
    analysis.run()
    from eda_checks import run_checks
    run_checks(root)
    return analysis.out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory', default='2GB')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run(memory=args.memory, threads=args.threads)
