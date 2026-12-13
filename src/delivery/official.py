import json,time,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.splits import link_file,build_features
from validation.io import connect,parquet,view,copy_parquet,write_json,digest,Recorder,file_hash,literal
from baseline.runner import run_stage
from baseline.features import fit_features
from baseline.directional import build_index
from baseline.sources import generate_pop_history,generate_directional
from baseline.fusion import compose
from baseline.candidate_features import export
from ranker.features import fit_item_features,transform_sql,FEATURES
from ranker.model import MessageRanker
from ranker.predict import ranked_frame


def prepare(root):
    root=Path(root);out=root/'data/final_official';out.mkdir(exist_ok=True);model=out/'model';model.mkdir(exist_ok=True)
    marker=out/'context_complete.json'
    if marker.exists():return json.loads(marker.read_text())
    start=time.perf_counter();raw=root/'data/raw'
    link_file(raw/'history.parquet',model/'history.parquet');link_file(raw/'catalog.parquet',model/'catalog.parquet')
    with connect('1200MB',2,out/'tmp') as con:
        view(con,'history',model/'history.parquet');view(con,'catalog',model/'catalog.parquet')
        cutoff=con.execute('SELECT max(event_time_offset_us) FROM history').fetchone()[0]
        copy_parquet(con,f'SELECT request_id::VARCHAR request_id,user_id,anchor_item_id,anchor_view_offset_us FROM {parquet(raw/"requests_extra.parquet")}',out/'requests.parquet')
        view(con,'requests',out/'requests.parquet')
        n,nu=con.execute('SELECT count(*),count(DISTINCT request_id) FROM requests').fetchone();assert n==nu
        copy_parquet(con,'''SELECT r.*,c.microcat_id,c.region_id,c.location_id event_location_id,c.location_id catalog_location_id FROM requests r JOIN catalog c ON c.item_id=r.anchor_item_id
          WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL''',model/'queries.parquet')
        view(con,'queries',model/'queries.parquet')
        copy_parquet(con,"SELECT DISTINCT user_id,item_id FROM history WHERE event_type='first_text_message'",model/'exclusions.parquet');view(con,'exclusions',model/'exclusions.parquet')
        con.execute('CREATE TEMP VIEW user_stats AS SELECT user_id,count(*) user_events,count(DISTINCT item_id) user_items FROM history GROUP BY 1')
        con.execute('CREATE TEMP VIEW item_stats AS SELECT item_id,count(DISTINCT user_id) anchor_support FROM history GROUP BY 1')
        build_features(con,model/'query_features.parquet')
        copy_parquet(con,'SELECT microcat_id,region_id,count(*) pool_size FROM catalog WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL GROUP BY 1,2',model/'pool_counts.parquet')
        eligible=con.execute('SELECT count(*) FROM queries').fetchone()[0]
    key=digest({'cutoff':cutoff,'requests':file_hash(out/'requests.parquet'),'catalog':file_hash(raw/'catalog.parquet'),'producer':file_hash(__file__)})
    ctx={'fold':'official','cutoff_us':cutoff,'catalog_policy':'current','cache_key':key,'history_interval':'all supplied events <= H; no future events','official_requests':True}
    write_json(model/'context.json',ctx)
    entry={'context':str(model/'context.json'),'cutoff_us':cutoff,'fold':'official','requests':n,'eligible_context_queries':eligible,'seconds':time.perf_counter()-start}
    write_json(marker,entry);write_json(root/'reports/final/official_context.json',entry);print(json.dumps(entry),flush=True);return entry


def retrieval(root):
    root=Path(root);entry=prepare(root);ctx=FoldContext.load(entry['context']);out=root/'data/final_official';c=json.loads((root/'configs/baseline.json').read_text());c.update(memory='1200MB',threads=2)
    rec=Recorder(root/'reports/final/fallback_generation_log.json');features=out/'features';natives=out/'natives';index=out/'index';hybrid=out/'E04'
    bc=json.loads((root/'configs/baseline.json').read_text());fields=['buckets','event_weights','view_half_life_days','intent_half_life_days','repeat_cap']
    fkey=ctx.artifact_key({'stage':'features','config':{k:bc[k] for k in fields},'code':file_hash(root/'src/baseline/features.py')})
    dkey=ctx.artifact_key({'feature_key':fkey,'config':bc,'code':file_hash(root/'src/baseline/directional.py')})
    run_stage(features,fkey,lambda p:fit_features(ctx,c,p,rec));print('OFFICIAL FEATURES READY',flush=True)
    run_stage(natives,ctx.fingerprint+'n',lambda p:generate_pop_history(ctx,c,features,p,rec))
    run_stage(index,dkey,lambda p:build_index(ctx,c,features,p,rec))
    run_stage(natives/'directional',ctx.fingerprint+'nd',lambda _:generate_directional(ctx,c,index,natives,rec))
    run_stage(hybrid,ctx.fingerprint+'e04',lambda p:compose(ctx,c,natives,'E04_hybrid',p,rec))
    result=entry|{'features':str(features),'natives':str(natives),'index':str(index),'output':str(hybrid),'model_key':ctx.fingerprint,'retrieval_key':ctx.fingerprint}
    write_json(out/'retrieval.json',result);return result,c


def fallback(root):
    root=Path(root);start=time.perf_counter();entry,c=retrieval(root);ctx=FoldContext.load(entry['context']);out=root/'data/final_official';rec=Recorder(root/'reports/final/fallback_scoring_log.json')
    base=Path(entry['output']);export(ctx,c,entry['natives'],base,base/'candidate_features',rec)
    item=fit_item_features(ctx,out/'ranker_items',rec,c['memory'],c['threads'])
    model_dir=root/'models/fallback'
    if not (model_dir/'model.cbm').exists():model_dir=Path(json.loads((root/'reports/ranker/model.json').read_text())['model_dir'])
    model=MessageRanker.load(model_dir)
    final=out/'fallback_final';final.mkdir(exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        for b in range(32):
            path=final/f'bucket_{b}.parquet'
            if path.exists():continue
            view(con,'base',base/f'candidate_features/bucket_{b}.parquet')
            sql=transform_sql(con,ctx,entry['features'],item,Path(entry['features'])/f'ui/bucket_{b}.parquet')
            frame=con.execute(sql).fetchdf();scores=model.predict(frame,source_signature=model.metadata['source_signature'],thread_count=4)
            ranked=ranked_frame(frame,scores);ranked[ranked['rank']<=10].to_parquet(path,index=False)
            print('FALLBACK SCORED',b,flush=True)
    result=write_answers(root,final/'*.parquet','E04_E05_fallback');result['seconds']=time.perf_counter()-start
    write_json(root/'reports/final/fallback.json',result);return result


def write_answers(root,predictions,name):
    root=Path(root);out=root/'data/final_official';ctx=FoldContext.load(out/'model/context.json');results={}
    from validation.evaluate import load_predictions
    with ctx.open(memory='1200MB',threads=2) as con:
        view(con,'pred',predictions)
        # Independent shared eligibility validator checks complete query coverage.
        copy_parquet(con,'''SELECT q.request_id,p.item_id,p.rank,p.score FROM queries q LEFT JOIN pred p USING(request_id)''',out/(name+'_validated_long.parquet'))
        check=load_predictions(con,out/(name+'_validated_long.parquet'),'final_check',10)
        assert check['missing_requests']==0
        nbad=con.execute('''SELECT count(*) FROM query_features q LEFT JOIN (SELECT request_id,count(*) n FROM pred GROUP BY 1) p USING(request_id)
          WHERE coalesce(p.n,0)<>least(10,q.eligible_pool_size)''').fetchone()[0]
        assert nbad==0,('Candidate shortfalls beyond truly undersized pools',nbad)
        con.execute("CREATE TEMP TABLE lists AS SELECT request_id,string_agg(item_id::VARCHAR,' ' ORDER BY rank) item_ids FROM pred GROUP BY 1")
        for suffix,request_file in [('',root/'data/raw/requests.parquet'),('_extra',root/'data/raw/requests_extra.parquet')]:
            path=root/f'answer{suffix}.csv';temp=root/f'answer{suffix}.building.csv'
            con.execute(f'''COPY(SELECT r.request_id,coalesce(l.item_ids,'') item_ids FROM {parquet(request_file)} r LEFT JOIN lists l ON r.request_id::VARCHAR=l.request_id ORDER BY r.request_id)
              TO {literal(temp.as_posix())} (HEADER,DELIMITER ',',FORMAT CSV)''')
            temp.replace(path)
            rows=con.execute(f'SELECT count(*) FROM {parquet(request_file)}').fetchone()[0]
            results[path.name]={'path':str(path),'rows':rows,'bytes':path.stat().st_size,'sha256':file_hash(path)}
        assert (root/'answer.csv').stat().st_size<=5_000_000
    result={'model':name,'files':results,'eligibility_validation':check,'model_shortfall_queries':nbad}
    write_json(root/'reports/final/submission_validation.json',result);print(json.dumps(result),flush=True);return result
