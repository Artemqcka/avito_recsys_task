"""Descriptive cohort comparisons only. No test labels, models or holdout scores."""
from pathlib import Path
import pandas as pd
from .context import FoldContext
from .io import Recorder, connect, copy_parquet, parquet, view, write_json
from .splits import build_features


def profile(con, features, cutoff):
    con.execute(f'CREATE OR REPLACE TEMP VIEW prof AS SELECT * FROM {parquet(features)}')
    return con.execute(f"""SELECT count(*) queries,count(DISTINCT user_id) users,
      quantile_cont(user_events,[.5,.9,.99]) user_events,
      quantile_cont(user_items,[.5,.9,.99]) user_items,
      quantile_cont(anchor_support,[.5,.9,.99]) anchor_support,
      quantile_cont(({cutoff}-anchor_view_offset_us)/1e6,[.5,.9,.99]) anchor_age_seconds,
      quantile_cont(eligible_pool_size,[.5,.9,.99]) eligible_pool,
      count(*) FILTER(WHERE eligible_pool_size<10) pool_shortfalls,
      (SELECT quantile_cont(n,[.5,.9,.99]) FROM (SELECT user_id,count(*) n FROM prof GROUP BY 1)) queries_per_user
      FROM prof""").fetchdf().iloc[0].apply(lambda x:x.tolist() if hasattr(x,'tolist') else x).to_dict()


def run_diagnostics(build):
    config=build['config']; root=Path(build['root']); out=Path(build['report_dir'])
    recorder=Recorder(out/'diagnostics_log.json')
    refs=root/'reference'; refs.mkdir(exist_ok=True)
    con=connect(config['memory_limit'],config['threads'],refs/'tmp')
    view(con,'history',config['history']); view(con,'catalog',config['catalog'])
    hi=con.execute('SELECT max(event_time_offset_us) FROM history').fetchall()[0][0]
    for name,sql in {
        'user_stats':'SELECT user_id,count(*) user_events,count(DISTINCT item_id) user_items FROM history GROUP BY 1',
        'item_stats':'SELECT item_id,count(DISTINCT user_id) anchor_support FROM history GROUP BY 1',
        'exclusions':"SELECT DISTINCT user_id,item_id FROM history WHERE event_type='first_text_message'",
    }.items():
        path=refs/f'{name}.parquet'
        if not path.exists():
            recorder.step(f'reference/{name}',lambda s=sql,p=path:copy_parquet(con,s,p))
        view(con,name,path)
    profiles=[]; reference_paths={}
    for label,field in [('test_main','requests'),('test_extra','requests_extra')]:
        if not Path(config[field]).exists():
            continue
        view(con,'requests',config[field])
        counts=con.execute('''SELECT count(*) requests,count(*) FILTER(WHERE c.item_id IS NULL) unknown_anchor,
          count(*) FILTER(WHERE c.region_id IS NULL OR c.microcat_id IS NULL) null_metadata
          FROM requests r LEFT JOIN catalog c ON c.item_id=r.anchor_item_id''').fetchdf().to_dict('records')[0]
        con.execute('''CREATE OR REPLACE TEMP VIEW queries AS SELECT r.*,c.microcat_id,c.region_id,
          NULL::INTEGER event_location_id,c.location_id catalog_location_id
          FROM requests r JOIN catalog c ON c.item_id=r.anchor_item_id
          WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL''')
        path=refs/f'{label}_features.parquet'
        recorder.step(label,lambda p=path:build_features(con,p))
        p=profile(con,path,hi); p.update(population=label,**counts)
        profiles.append(p); reference_paths[label]=path
    distances=[]
    sensitivities=[]
    for fold,result in build['folds'].items():
        if fold=='holdout':
            continue
        for policy,info in result['policies'].items():
            context=FoldContext.load(info['context'])
            path=context.model_dir/'query_features.parquet'
            p=profile(con,path,context.cutoff_us);p.update(population=fold,catalog_policy=policy)
            profiles.append(p)
            for ref,refpath in reference_paths.items():
                for column in ['microcat_id','region_id']:
                    dist=con.execute(f"""WITH x AS(SELECT {column} key,count(*)*1.0/sum(count(*)) OVER() p FROM {parquet(path)} GROUP BY 1),
                      y AS(SELECT {column} key,count(*)*1.0/sum(count(*)) OVER() p FROM {parquet(refpath)} GROUP BY 1)
                      SELECT sum(abs(coalesce(x.p,0)-coalesce(y.p,0)))/2 FROM x FULL JOIN y USING(key)""").fetchall()[0][0]
                    distances.append(dict(fold=fold,policy=policy,reference=ref,column=column,total_variation=dist))
        if {'current','observed'}<=result['policies'].keys():
            current=result['policies']['current']; observed=result['policies']['observed']
            for name,path in [('cq',Path(current['context']).parent/'queries.parquet'),('oq',Path(observed['context']).parent/'queries.parquet'),
                              ('cl',current['labels']),('ol',observed['labels'])]:
                view(con,name,path)
            con.execute('CREATE OR REPLACE TEMP TABLE matched_queries AS SELECT request_id FROM cq INTERSECT SELECT request_id FROM oq')
            row=con.execute('''WITH a AS(SELECT l.* FROM cl l JOIN matched_queries USING(request_id)),
              b AS(SELECT l.* FROM ol l JOIN matched_queries USING(request_id))
              SELECT (SELECT count(*) FROM matched_queries) matched_queries,
                (SELECT count(*) FROM a) current_label_pairs,(SELECT count(*) FROM b) observed_label_pairs,
                (SELECT count(*) FROM (SELECT * FROM a INTERSECT SELECT * FROM b)) common_label_pairs,
                (SELECT count(*) FROM (SELECT * FROM a EXCEPT SELECT * FROM b)) current_only_pairs,
                (SELECT count(*) FROM (SELECT * FROM b EXCEPT SELECT * FROM a)) observed_only_pairs''').fetchdf().to_dict('records')[0]
            row['fold']=fold;sensitivities.append(row)
    write_json(out/'cohort_profiles.json',profiles)
    pd.DataFrame(distances).to_csv(out/'distribution_distances.csv',index=False)
    pd.DataFrame(sensitivities).to_csv(out/'catalog_sensitivity.csv',index=False)
    unique_files={}
    for path in root.rglob('*'):
        if path.is_file():
            stat=path.stat()
            unique_files[(stat.st_dev,stat.st_ino)]=stat.st_size
    write_json(out/'diagnostic_notes.json',{
      'reference_cutoff_us':hi,'reference_activity':'all available test history; numeric official cutoff unknown',
      'reference_anchor_metadata':'provided catalog; request files contain no event metadata',
      'primary_cohort_unchanged':True,'holdout_scores_inspected':False,
      'selection':'Main vs extra differences are observed, never used to condition primary queries on future messages.',
      'cache_file_bytes_deduplicated_hardlinks':sum(unique_files.values()),
      'unique_cache_files':len(unique_files),
      'elapsed_seconds':__import__('time').perf_counter()-recorder.started})
    con.close()


if __name__=='__main__':
    import json,sys
    run_diagnostics(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')))
