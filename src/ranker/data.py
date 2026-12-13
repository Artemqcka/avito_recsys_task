"""Supervised training join, isolated from retrieval and feature fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.evaluate import load_predictions
from validation.io import DAY_US, Recorder, copy_parquet, digest, file_hash, parquet, view, write_json
from baseline.candidate_features import export
from .features import FEATURES, VERSION, fit_item_features, matrix, schema, transform_sql
from .prepare import guard_training


def source_signature(baseline_config):
    return digest({'family':'E04_hybrid','configuration':baseline_config,'feature_schema':VERSION})


def guard_source(entry,ctx,bc,root):
    fields=['buckets','event_weights','view_half_life_days','intent_half_life_days','repeat_cap']
    expected=ctx.artifact_key({'stage':'features','config':{k:bc[k] for k in fields},
      'code':file_hash(Path(root)/'src/baseline/features.py')})
    actual=json.loads((Path(entry['features'])/'complete.json').read_text())['key']
    if expected!=actual:
        raise ValueError('Source features do not match this cutoff/policy/configuration')


def build_training_data(root,entry):
    root=Path(root);c=json.loads((root/'configs/ranker.json').read_text())
    bc=json.loads((root/'configs/baseline.json').read_text())
    val=json.loads((root/'reports/validation/latest.json').read_text())
    earliest=val['folds']['dev_early']['cutoff_us']
    ctx=FoldContext.load(entry['context'])
    guard_training(ctx.cutoff_us,entry['label_end_us'],earliest);guard_source(entry,ctx,bc,root)
    candidate_path=Path(entry['output'])/'candidates.parquet'
    key=digest({'snapshot':ctx.fingerprint,'candidates':file_hash(candidate_path),
      'labels':file_hash(entry['labels']),'schema':schema(),'features_code':file_hash(Path(__file__).with_name('features.py')),
      'data_code':file_hash(__file__)})
    out=root/'data/ranker_training'/key[:16]
    manifest=out/'manifest.json'
    if manifest.exists():
        return json.loads(manifest.read_text())
    out.mkdir(parents=True,exist_ok=True);(out/'private').mkdir(exist_ok=True)
    rec=Recorder(root/f'reports/ranker/{ctx.fold}_training_data_log.json')
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        check=rec.step('validate_frozen_training_candidates',lambda:load_predictions(con,candidate_path,'candidates',100))
        if check['missing_requests']:
            raise ValueError('Training retrieval is missing requests')
        view(con,'labels',entry['labels'])
        con.execute('''CREATE TEMP TABLE group_stats AS WITH lc AS(SELECT request_id,count(*) targets FROM labels GROUP BY 1),
          cc AS(SELECT c.request_id,count(c.item_id) candidates,count(l.target_item_id) positives FROM candidates c
            LEFT JOIN labels l ON c.request_id=l.request_id AND c.item_id=l.target_item_id GROUP BY 1)
          SELECT q.request_id,coalesce(cc.candidates,0) candidates,coalesce(cc.positives,0) positives,
            coalesce(lc.targets,0) targets FROM queries q LEFT JOIN lc USING(request_id) LEFT JOIN cc USING(request_id)''')
        stats=con.execute('''SELECT count(*) queries,count(*) FILTER(WHERE targets>0) positive_label_queries,
          count(*) FILTER(WHERE positives>0) retrieved_positive_queries,
          count(*) FILTER(WHERE positives=0) excluded_all_negative_groups,
          count(*) FILTER(WHERE positives>0 AND positives=candidates) excluded_no_negative_groups,
          count(*) FILTER(WHERE positives>0 AND positives<candidates) training_groups,
          sum(candidates) FILTER(WHERE positives>0 AND positives<candidates) training_rows,
          sum(positives) FILTER(WHERE positives>0 AND positives<candidates) training_positive_rows,
          avg(CASE WHEN targets>0 THEN positives*1.0/targets END) candidate_recall100_positive_macro,
          quantile_cont(targets,[.5,.9,.99]) all_query_target_multiplicity
          FROM group_stats''').fetchdf().to_dict('records')[0]
        scope=out/'selected_queries.parquet'
        copy_parquet(con,'SELECT * FROM group_stats WHERE positives>0 AND positives<candidates ORDER BY request_id',scope)
        view(con,'selected',scope)
        scoped=out/'scoped_retrieval';(scoped/'parts').mkdir(parents=True,exist_ok=True)
        for b in range(bc['buckets']):
            view(con,'part',Path(entry['output'])/f'parts/bucket_{b}.parquet')
            copy_parquet(con,'SELECT p.* FROM part p SEMI JOIN selected s USING(request_id)',scoped/f'parts/bucket_{b}.parquet')
        write_json(scoped/'complete.json',{'key':digest({'parent':entry['retrieval_key'],'scope':file_hash(scope)}),
          'purpose':'whole supervised groups only, selected after full label-blind retrieval'})
    base=out/'base_features'
    rec.step('selected_group_base_features',lambda:export(ctx,bc,entry['natives'],scoped,base,rec))
    item=fit_item_features(ctx,root/'data/ranker_features'/ctx.fingerprint[:16]/'items',rec,c['memory'],c['threads'])
    enriched=out/'features';enriched.mkdir(exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        for b in range(bc['buckets']):
            view(con,'base',base/f'bucket_{b}.parquet')
            sql=transform_sql(con,ctx,entry['features'],item,Path(entry['features'])/f'ui/bucket_{b}.parquet')
            rec.step(f'training_features_{b}',lambda s=sql,p=enriched/f'bucket_{b}.parquet':copy_parquet(con,s,p))
        view(con,'features',enriched/'*.parquet');view(con,'labels',entry['labels']);view(con,'selected',out/'selected_queries.parquet')
        columns=','.join(f'f.{x}' for x in FEATURES)
        labelled=f'''SELECT f.request_id,f.item_id,f.user_id,{columns},
          (l.target_item_id IS NOT NULL)::INT label,s.targets full_target_count
          FROM features f JOIN selected s USING(request_id)
          LEFT JOIN labels l ON l.request_id=f.request_id AND l.target_item_id=f.item_id
          ORDER BY f.request_id,f.item_id'''
        rec.step('private_training_join',lambda:copy_parquet(con,labelled,out/'private/training_rows.parquet'))
        actual=con.execute(f'SELECT count(*) FROM {parquet(out/"private/training_rows.parquet")}').fetchall()[0][0]
        if actual!=int(stats['training_rows']):
            raise AssertionError('Training feature join changed group membership')
    result=dict(key=key,root=str(out),rows=str(out/'private/training_rows.parquet'),
      snapshot=ctx.fingerprint,cutoff_us=ctx.cutoff_us,label_end_us=entry['label_end_us'],
      source_signature=source_signature(bc),schema=schema(),statistics=stats,
      feature_code_sha256=file_hash(Path(__file__).with_name('features.py')),
      group_weighting='equal query group weights=1; complete eligible groups with positive and negative rows',
      raw_ids_are_features=False)
    write_json(manifest,result)
    return result


def load_training(manifests):
    """Float32 pools; ordinal groups are unique across snapshots and contiguous."""
    frames=[];groups=[];offset=0;seen_requests=set()
    for m in manifests:
        frame=pd.read_parquet(m['rows'])
        requests=set(frame.request_id)
        if requests & seen_requests:
            raise ValueError('Query identifiers collide across training snapshots')
        seen_requests.update(requests)
        ordinal,_=pd.factorize(frame.request_id,sort=False)
        if np.any(np.diff(ordinal)<0):
            raise ValueError('Noncontiguous query groups')
        frames.append(frame);groups.append(ordinal.astype(np.int64)+offset);offset+=int(ordinal.max())+1
    frame=pd.concat(frames,ignore_index=True)
    if frame[['request_id','item_id']].duplicated().any():
        raise ValueError('Training request/item duplicates or snapshot group collision')
    group=np.concatenate(groups)
    return frame,matrix(frame),frame.label.to_numpy(dtype=np.float32),group
