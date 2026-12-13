from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import time
import duckdb
import psutil
from . import eligibility
from .io import (DAY_US, Recorder, connect, copy_parquet, digest, file_hash,
                 literal, parquet, view, write_json)
from .protocol import manifest as protocol_manifest


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    root = path.parent.parent
    for field in ['history','catalog','requests','requests_extra','output','reports']:
        config[field] = str((root / config[field]).resolve())
    if config['label_window_us'] != DAY_US:
        raise ValueError('The fixed protocol requires a 24-hour label window.')
    if config['anchor_window_us'] != DAY_US//4:
        raise ValueError('Changing query policy requires a new protocol version.')
    return config


def link_file(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()  # a single generated link/file; raw and source are untouched
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def query_sql(cutoff, window):
    return f"""SELECT
      concat('v1_', {int(cutoff)}, '_', user_id, '_', microcat_id, '_', region_id) request_id,
      user_id,item_id anchor_item_id,event_time_offset_us anchor_view_offset_us,
      microcat_id,region_id,location_id event_location_id
    FROM history
    WHERE event_type='view' AND event_time_offset_us>{cutoff-window}
      AND event_time_offset_us<={cutoff} AND user_id IS NOT NULL
      AND item_id IS NOT NULL AND microcat_id IS NOT NULL AND region_id IS NOT NULL
    QUALIFY row_number() OVER(PARTITION BY user_id,microcat_id,region_id
      ORDER BY event_time_offset_us DESC,item_id ASC,location_id ASC NULLS LAST)=1"""


def observed_catalog_sql(source='history'):
    # A struct value preserves NULL attributes from the latest event. Per-column
    # arg_max would silently backfill an earlier non-NULL value, which is forbidden.
    return f"""SELECT item_id, meta.microcat_id microcat_id,
      meta.location_id location_id,meta.region_id region_id FROM (
      SELECT item_id,arg_max(struct_pack(microcat_id:=microcat_id,
        location_id:=location_id,region_id:=region_id),
        (event_time_offset_us,event_type,
         coalesce(microcat_id::BIGINT,-2147483649),
         coalesce(region_id::BIGINT,-2147483649),
         coalesce(location_id::BIGINT,-2147483649))) meta
      FROM {source} WHERE item_id IS NOT NULL GROUP BY item_id)"""


def build_observed_catalog(con, shared):
    """Bound aggregate state by item buckets, not by sampling the universe."""
    import uuid
    parts=shared/('observed_work_'+uuid.uuid4().hex[:8])
    con.execute(f"""COPY (SELECT item_id,event_type,event_time_offset_us,microcat_id,
      location_id,region_id,hash(item_id)%32 item_bucket FROM history)
      TO {literal(parts.resolve().as_posix())}
      (FORMAT PARQUET,COMPRESSION ZSTD,PARTITION_BY(item_bucket))""")
    outputs=parts/'metadata';outputs.mkdir()
    for bucket in sorted(parts.glob('item_bucket=*')):
        con.execute(f'CREATE OR REPLACE TEMP VIEW observed_bucket AS SELECT * FROM {parquet(bucket/"*.parquet")}')
        copy_parquet(con,observed_catalog_sql('observed_bucket'),outputs/f'{bucket.name}.parquet')
    copy_parquet(con,f'SELECT * FROM {parquet(outputs/"*.parquet")}',shared/'observed_catalog.parquet')
    view(con,'observed_catalog',shared/'observed_catalog.parquet')


def attach_catalog_queries(con, raw_queries='raw_queries'):
    con.execute(f"""CREATE OR REPLACE TEMP VIEW anchor_audit AS
      SELECT r.*,c.location_id catalog_location_id, CASE
        WHEN c.item_id IS NULL THEN 'outside_universe'
        WHEN c.microcat_id IS NULL OR c.region_id IS NULL THEN 'unknown_metadata'
        WHEN c.microcat_id<>r.microcat_id OR c.region_id<>r.region_id THEN 'metadata_mismatch'
        ELSE 'eligible' END anchor_reason
      FROM {raw_queries} r LEFT JOIN catalog c ON c.item_id=r.anchor_item_id""")
    con.execute("CREATE OR REPLACE TEMP VIEW queries AS SELECT * EXCLUDE(anchor_reason) FROM anchor_audit WHERE anchor_reason='eligible'")


def build_labels(con, source_history, cutoff, window, destination):
    """Only evaluator/builder code calls this; model contexts never receive future data."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE future_messages AS
      SELECT user_id,item_id,
        arg_min(struct_pack(microcat_id:=microcat_id,region_id:=region_id),
          (event_time_offset_us,coalesce(microcat_id::BIGINT,-2147483649),
           coalesce(region_id::BIGINT,-2147483649))) event_meta,
        list(DISTINCT (microcat_id,region_id)) event_meta_pairs,count(*) records
      FROM {source_history} WHERE event_type='first_text_message'
        AND event_time_offset_us>{cutoff} AND event_time_offset_us<={cutoff+window}
      GROUP BY user_id,item_id""")
    con.execute("""CREATE OR REPLACE TEMP VIEW target_pairs AS
      SELECT q.request_id,m.item_id,m.event_meta,m.event_meta_pairs,m.records
      FROM queries q JOIN future_messages m USING(user_id)""")
    eligibility.classify(con, 'target_pairs', 'label_audit')
    copy_parquet(con, "SELECT request_id,item_id target_item_id FROM label_audit WHERE eligibility_reason='eligible'", destination)
    counts = con.execute('SELECT eligibility_reason,count(*) n FROM label_audit GROUP BY 1 ORDER BY 1').fetchdf().to_dict('records')
    mismatch = con.execute("""SELECT count(*) accepted,
      count(*) FILTER(WHERE NOT list_contains(a.event_meta_pairs,
        (q.microcat_id,q.region_id))) event_rule_drops,
      sum(a.records-1) duplicate_future_records FROM label_audit a JOIN queries q USING(request_id)
      WHERE eligibility_reason='eligible'""").fetchdf().to_dict('records')[0]
    return {'exclusions_by_priority': counts, 'event_metadata_sensitivity': mismatch}


def build_features(con, destination):
    con.execute('CREATE OR REPLACE TEMP VIEW pool_counts AS SELECT microcat_id,region_id,count(*) pool_size FROM catalog WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL GROUP BY 1,2')
    con.execute('CREATE OR REPLACE TEMP TABLE blocked_pools AS SELECT e.user_id,c.microcat_id,c.region_id,count(*) blocked FROM exclusions e JOIN catalog c USING(item_id) WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL GROUP BY 1,2,3')
    sql = """WITH cf AS (SELECT microcat_id,count(*) microcat_frequency FROM catalog GROUP BY 1),
      rf AS (SELECT region_id,count(*) region_frequency FROM catalog GROUP BY 1)
      SELECT q.*,coalesce(u.user_events,0) user_events,coalesce(u.user_items,0) user_items,
        coalesce(i.anchor_support,0) anchor_support,p.pool_size,
        p.pool_size-1-coalesce(b.blocked,0)+(e.item_id IS NOT NULL)::INT eligible_pool_size,
        cf.microcat_frequency,rf.region_frequency
      FROM queries q LEFT JOIN user_stats u USING(user_id)
      LEFT JOIN item_stats i ON i.item_id=q.anchor_item_id
      JOIN pool_counts p USING(microcat_id,region_id)
      LEFT JOIN blocked_pools b ON b.user_id=q.user_id AND b.microcat_id=q.microcat_id AND b.region_id=q.region_id
      LEFT JOIN exclusions e ON e.user_id=q.user_id AND e.item_id=q.anchor_item_id
      JOIN cf ON cf.microcat_id=q.microcat_id JOIN rf ON rf.region_id=q.region_id"""
    copy_parquet(con, sql, destination)


def summarize(con, cutoff):
    counts = con.execute("""SELECT count(*) queries,count(DISTINCT user_id) users,
      count(*) FILTER(WHERE label_count>0) positive_queries,sum(label_count) target_query_pairs,
      count(*) FILTER(WHERE eligible_pool_size<10) pools_below10,
      min(eligible_pool_size) min_eligible_pool,
      count(*) FILTER(WHERE event_location_id IS DISTINCT FROM catalog_location_id) location_mismatch
      FROM (SELECT f.*,coalesce(l.n,0) label_count FROM query_features f
        LEFT JOIN (SELECT request_id,count(*) n FROM labels GROUP BY 1) l USING(request_id))""").fetchdf().to_dict('records')[0]
    counts['distinct_targets'] = con.execute('SELECT count(DISTINCT target_item_id) FROM labels').fetchone()[0]
    counts['label_count_distribution'] = con.execute('SELECT n label_count,count(*) queries FROM (SELECT q.request_id,count(l.target_item_id) n FROM queries q LEFT JOIN labels l USING(request_id) GROUP BY 1) GROUP BY 1 ORDER BY 1').fetchdf().to_dict('records')
    counts['quantiles'] = con.execute(f"""SELECT quantile_cont(user_events,[.5,.9,.99]) user_events,
      quantile_cont(user_items,[.5,.9,.99]) user_items,
      quantile_cont(anchor_support,[.5,.9,.99]) anchor_support,
      quantile_cont(({cutoff}-anchor_view_offset_us)/1e6,[.5,.9,.99]) anchor_age_seconds,
      quantile_cont(eligible_pool_size,[.5,.9,.99]) eligible_pool
      FROM query_features""").fetchdf().iloc[0].apply(lambda x:x.tolist() if hasattr(x,'tolist') else x).to_dict()
    return counts


def build_fold(config, fold, cutoff, root, fingerprint, recorder):
    base = root / fold
    complete = base / 'manifest.json'
    if complete.exists():
        cached = json.loads(complete.read_text(encoding='utf-8'))
        if (cached['cutoff_us']==cutoff and cached['cache_key']==fingerprint
                and all((base / p).exists() for p in cached['required_files'])):
            return cached
    base.mkdir(parents=True, exist_ok=True)
    con = connect(config['memory_limit'], config['threads'], base/'tmp')
    con.execute(f"SET max_temp_directory_size={literal(config['max_spill'])}")
    shared = base/'shared'
    shared.mkdir(exist_ok=True)

    def materialize(name, sql):
        path = shared/f'{name}.parquet'
        recorder.step(f'{fold}/{name}', lambda: copy_parquet(con, sql, path))
        view(con, name, path)
        return path

    source = parquet(config['history'])
    history = materialize('history', f'SELECT * FROM {source} WHERE event_time_offset_us<={cutoff}')
    hcounts = con.execute('SELECT count(*) n,min(event_time_offset_us) min_us,max(event_time_offset_us) max_us FROM history').fetchdf().to_dict('records')[0]
    if hcounts['max_us']>cutoff:
        raise AssertionError('Future event in physical feature artifact')
    materialize('exclusions', "SELECT DISTINCT user_id,item_id FROM history WHERE event_type='first_text_message'")
    materialize('user_stats', 'SELECT user_id,count(*) user_events,count(DISTINCT item_id) user_items FROM history GROUP BY 1')
    materialize('item_stats', 'SELECT item_id,count(DISTINCT user_id) anchor_support FROM history GROUP BY 1')
    materialize('raw_queries', query_sql(cutoff,config['anchor_window_us']))
    nulls = con.execute(f"SELECT count(*) FROM history WHERE event_type='view' AND event_time_offset_us>{cutoff-config['anchor_window_us']} AND (microcat_id IS NULL OR region_id IS NULL OR user_id IS NULL OR item_id IS NULL)").fetchone()[0]
    if 'observed' in config['catalog_policies']:
        recorder.step(f'{fold}/observed_catalog_bucketed',lambda:build_observed_catalog(con,shared))
    results = {}
    required = ['shared/history.parquet','shared/exclusions.parquet','shared/user_stats.parquet','shared/item_stats.parquet','shared/raw_queries.parquet']
    for policy in config['catalog_policies']:
        if policy not in {'current','observed'}:
            raise ValueError(f'Unknown catalog policy {policy}')
        model = base/policy/'model'
        private = base/policy/'private'
        model.mkdir(parents=True,exist_ok=True); private.mkdir(parents=True,exist_ok=True)
        for name in ['history','exclusions']:
            link_file(shared/f'{name}.parquet',model/f'{name}.parquet')
        link_file(Path(config['catalog']) if policy=='current' else shared/'observed_catalog.parquet', model/'catalog.parquet')
        view(con, 'catalog', model/'catalog.parquet')
        attach_catalog_queries(con)
        anchor_losses = con.execute('SELECT anchor_reason,count(*) n FROM anchor_audit GROUP BY 1 ORDER BY 1').fetchdf().to_dict('records')
        copy_parquet(con, 'SELECT * FROM queries ORDER BY request_id',model/'queries.parquet')
        # Replace the view by its frozen artifact before either labels or features.
        view(con,'queries',model/'queries.parquet')
        copy_parquet(con,'SELECT microcat_id,region_id,count(*) pool_size FROM catalog WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL GROUP BY 1,2',model/'pool_counts.parquet')
        recorder.step(f'{fold}/{policy}/features',lambda:build_features(con,model/'query_features.parquet'))
        view(con,'query_features',model/'query_features.parquet')
        label_info = recorder.step(f'{fold}/{policy}/private_labels',lambda:build_labels(con,source,cutoff,config['label_window_us'],private/'labels.parquet'))
        view(con,'labels',private/'labels.parquet')
        stats = summarize(con,cutoff)
        stats.update(anchor_losses=anchor_losses,null_key_view_rows_excluded=nulls,**label_info)
        check = con.execute(f"""SELECT count(*) FROM queries q WHERE NOT EXISTS(
          SELECT 1 FROM history h WHERE h.user_id=q.user_id AND h.item_id=q.anchor_item_id
          AND h.event_type='view' AND h.event_time_offset_us=q.anchor_view_offset_us
          AND h.microcat_id=q.microcat_id AND h.region_id=q.region_id)""").fetchone()[0]
        if check or con.execute('SELECT count(*)-count(DISTINCT request_id) FROM queries').fetchone()[0]:
            raise AssertionError('Anchor matching or query uniqueness failure')
        if stats['min_eligible_pool'] is not None and stats['min_eligible_pool']<0:
            raise AssertionError('Negative pool size')
        snapshot_key=digest({'build_key':fingerprint,'cutoff_us':cutoff,'fold':fold,'policy':policy})
        ctx = dict(cutoff_us=cutoff,fold=fold,catalog_policy=policy,cache_key=snapshot_key,build_key=fingerprint,
                   protocol_version=config['protocol_version'],history_interval='<=cutoff_us',
                   inputs=['history','catalog','queries','exclusions','query_features','pool_counts'])
        write_json(model/'context.json',ctx)
        result = dict(fold=fold,cutoff_us=cutoff,policy=policy,cache_key=fingerprint,
                      context=str((model/'context.json').resolve()),labels=str((private/'labels.parquet').resolve()),
                      statistics=stats)
        write_json(base/policy/'manifest.json',result)
        results[policy]=result
        required += [str((model/f'{n}.parquet').relative_to(base)) for n in ctx['inputs']]
        required += [f'{policy}/private/labels.parquet',f'{policy}/model/context.json',f'{policy}/manifest.json']
    result = dict(fold=fold,cutoff_us=cutoff,feature_bounds=hcounts,label_bounds={'exclusive_start':cutoff,'inclusive_end':cutoff+config['label_window_us']},
                  cache_key=fingerprint,policies=results,required_files=required)
    write_json(complete,result)
    con.close()
    return result


def build(config, folds=None, *, allow_holdout=False):
    folds = folds or ['dev_early','dev_late']
    if set(folds)-set(config['folds']):
        raise ValueError('Unknown fold')
    if 'holdout' in folds and not allow_holdout:
        raise PermissionError('Holdout build requires --allow-holdout')
    if psutil.disk_usage(str(config['output'] if Path(config['output']).exists() else Path(config['output']).parent)).free<8*1024**3:
        raise OSError('Need at least 8 GiB free for fold construction and spill')
    files = {k:{'path':config[k],'bytes':Path(config[k]).stat().st_size,'sha256':file_hash(config[k])}
             for k in ['history','catalog','requests','requests_extra'] if Path(config[k]).exists()}
    source_files = ['splits.py','io.py','eligibility.py','context.py','protocol.py']
    code = {name:file_hash(Path(__file__).parent/name) for name in source_files}
    key = digest({'config':config,'data':files,'code':code,'duckdb':duckdb.__version__})
    root = Path(config['output'])/key[:16]
    root.mkdir(parents=True,exist_ok=True)
    report = Path(config['reports'])/key[:16]
    report.mkdir(parents=True,exist_ok=True)
    recorder = Recorder(report/'build_log.json')
    with connect(config['memory_limit'],config['threads']) as con:
        lo,hi = con.execute(f'SELECT min(event_time_offset_us),max(event_time_offset_us) FROM {parquet(config["history"])}').fetchone()
        conflicts = con.execute(f'SELECT count(*)-count(DISTINCT item_id) FROM {parquet(config["catalog"])}').fetchone()[0]
        if conflicts:
            raise ValueError('Catalog IDs must be unique; do not silently choose metadata')
    schedule = {name:dict(cutoff_us=hi-int(days)*DAY_US,label_end_us=hi-int(days)*DAY_US+config['label_window_us'],locked=name=='holdout') for name,days in config['folds'].items()}
    if any(x['label_end_us']>hi or x['cutoff_us']<=lo for x in schedule.values()):
        raise ValueError('Incomplete historical coverage for the requested fold schedule')
    protocol = protocol_manifest(config)
    write_json(root/'protocol.json',protocol); write_json(report/'protocol.json',protocol)
    write_json(root/'schedule.json',schedule); write_json(report/'schedule.json',schedule)
    write_json(root/'holdout_manifest.json',dict(**schedule['holdout'],fold='holdout',cache_key=key,status='locked_not_evaluated'))
    resources = dict(ram=psutil.virtual_memory()._asdict(),disk=psutil.disk_usage(str(root))._asdict(),logical_cpus=psutil.cpu_count(),duckdb=duckdb.__version__)
    results = {}
    for fold in folds:
        results[fold]=recorder.step(f'{fold}/build',lambda f=fold:build_fold(config,f,schedule[f]['cutoff_us'],root,key,recorder))
        write_json(report/f'{fold}.json',results[fold])
    result = dict(cache_key=key,root=str(root.resolve()),report_dir=str(report.resolve()),
                  data=files,code=code,config=config,resources=resources,folds=results,
                  elapsed_seconds=time.perf_counter()-recorder.started)
    write_json(root/'build.json',result)
    write_json(Path(config['reports'])/'latest.json',result)
    return result
