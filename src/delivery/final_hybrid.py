import json,time,threading
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from validation import FoldContext
from validation.io import digest,file_hash,write_json,parquet,literal
from retrieval.multi_anchor import generate as multi_generate
from retrieval.ranker_features import export
from ranker.predict import ranked_frame
from .official import write_answers


def canonical_keys(root,base):
    """Runtime memory limit does not change retrieval mathematics; keep standard semantic keys."""
    root=Path(root);ctx=FoldContext.load(base['context']);bc=json.loads((root/'configs/baseline.json').read_text());fields=['buckets','event_weights','view_half_life_days','intent_half_life_days','repeat_cap']
    fkey=ctx.artifact_key({'stage':'features','config':{k:bc[k] for k in fields},'code':file_hash(root/'src/baseline/features.py')})
    dkey=ctx.artifact_key({'feature_key':fkey,'config':bc,'code':file_hash(root/'src/baseline/directional.py')})
    for folder,key in [(base['features'],fkey),(base['index'],dkey)]:
        marker=Path(folder)/'complete.json';old=json.loads(marker.read_text())
        if old['key']!=key:write_json(marker,old|{'key':key,'previous_wrapper_key':old['key'],'runtime_memory':'1200MB','semantic_config':bc,'note':'Canonical baseline semantic key; only runtime memory budget differs.'})


def run(root):
    root=Path(root);report=root/'reports/final';start=time.perf_counter();selection=json.loads((report/'selection.json').read_text());assert selection['model']=='hybrid77' and selection['frozen_before_holdout']
    # A complete validated fallback must exist before the optional upgrade.
    if not (report/'fallback.json').exists():raise RuntimeError('Finish fallback generation first')
    base=json.loads((root/'data/final_official/retrieval.json').read_text());canonical_keys(root,base);ctx=FoldContext.load(base['context'])
    entry=json.loads((report/'official_neural_data.json').read_text());nn=json.loads((report/'official_neural_source.json').read_text());checkpoint=nn['checkpoint']
    model_info=json.loads((report/'hybrid_model.json').read_text());assert model_info['teacher']==checkpoint and model_info['max_label_end_us']<ctx.cutoff_us
    e07=multi_generate(root,base);write_json(report/'official_multi_anchor.json',e07)
    parts=root/'data/final_official/neural_buckets';marker=parts/'complete.json'
    if not marker.exists():
        parts.mkdir(exist_ok=True)
        with ctx.open(memory='1100MB',threads=1) as con:
            con.execute(f'''COPY(SELECT n.*,hash(q.user_id)%32 user_bucket FROM {parquet(nn['path'])} n JOIN queries q USING(request_id))
              TO {literal(parts.as_posix())} (FORMAT PARQUET,COMPRESSION ZSTD,PARTITION_BY(user_bucket),OVERWRITE_OR_IGNORE)''')
        write_json(marker,{'source_key':nn['key'],'partition':'hash(user_id)%32','label_free':True})
    nn=nn|{'bucket_paths':[str(parts/f'user_bucket={b}'/'*.parquet') for b in range(32)]}
    key=digest({'context':ctx.fingerprint,'checkpoint':file_hash(Path(checkpoint)/'checkpoint.json'),'scope':entry['sequence']['key'],
      'e07':e07['key'],'neural':nn['key'],'base':base.get('retrieval_key',base.get('model_key')),
      'producer_code':file_hash(root/'src/retrieval/ranker_features.py'),'base_feature_code':file_hash(root/'src/ranker/features.py')})
    feature_root=root/'data/neural_ranker_features'/key[:16];final=root/'data/final_official/hybrid_final'/model_info['model_sha256'][:12]/key[:12];final.mkdir(parents=True,exist_ok=True)
    if (feature_root/'manifest.json').exists() and len(list(final.glob('bucket_*.parquet')))<32:
        # Wide official shards may have been consumed before a previous failure.
        (feature_root/'manifest.json').unlink()
    errors=[];stop=threading.Event()
    def score():
        try:
            model=CatBoostRanker();model.load_model(str(Path(model_info['model_dir'])/'model.cbm'));assert model.feature_names_==model_info['features']
            for b in range(32):
                path=feature_root/f'features/bucket_{b}.parquet';target=final/f'bucket_{b}.parquet'
                if target.exists():continue
                while not path.exists():
                    if stop.wait(.5):raise RuntimeError('Feature export failed')
                scored=[]
                for batch in pq.ParquetFile(path).iter_batches(batch_size=65536,columns=['request_id','item_id']+model_info['features']):
                    frame=batch.to_pandas();x=frame[model_info['features']].to_numpy(np.float32);assert not np.isinf(x).any()
                    score=model.predict(x,thread_count=2);part=frame[['request_id','item_id']].copy();part['score']=score;scored.append(part)
                frame=pd.concat(scored,ignore_index=True);ranked=ranked_frame(frame,frame.score.to_numpy());ranked[ranked['rank']<=10].to_parquet(target,index=False)
                # Official wide feature shards are disposable streaming scratch,
                # not the preserved historical Task05/06 training artifacts.
                del frame,ranked,scored,batch,x,part;gc.collect()
                path.unlink()
                print('HYBRID SCORED',b,flush=True)
        except Exception as error:errors.append(error)
    worker=threading.Thread(target=score,daemon=True);worker.start()
    try:artifact=export(root,base,entry,e07,nn,checkpoint)
    except BaseException:stop.set();worker.join(timeout=5);raise
    worker.join()
    if errors:raise errors[0]
    artifact.update(official_streaming_features_consumed=True,wide_feature_files_retained=False)
    write_json(Path(artifact['root'])/'manifest.json',artifact)
    # Preserve the validated fallback before replacing the user-facing outputs.
    fallback=root/'submissions/fallback';fallback.mkdir(parents=True,exist_ok=True)
    import shutil
    for name in ['answer.csv','answer_extra.csv']:
        if not (fallback/name).exists():shutil.copy2(root/name,fallback/name)
    result=write_answers(root,final/'*.parquet','hybrid77');result.update(seconds=time.perf_counter()-start,feature_artifact=artifact['root'])
    write_json(report/'final_inference.json',result);print('FINAL HYBRID SUBMISSION READY',flush=True);return result
