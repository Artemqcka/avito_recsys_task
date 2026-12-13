"""Supervised labels/negative sampling separated from label-free feature fitting."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.io import digest,file_hash,write_json,view
from .common import config
from .catalog import Catalog,build as build_catalog
from .statistics import build as build_statistics
from .sequences import build as build_sequences


def pools(catalog,stats,observed=True):
    valid=(catalog.meta[:,0]>=3)&(catalog.meta[:,1]>=3)
    valid[:3]=False
    if observed:valid &= stats[:,5]>0
    rows=np.flatnonzero(valid).astype(np.int32)
    keys=catalog.meta[rows,0].astype(np.int64)*catalog.manifest['metadata_sizes'][1]+catalog.meta[rows,1]
    order=np.argsort(keys,kind='stable');rows=rows[order];keys=keys[order]
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1];ends=np.r_[starts[1:],len(rows)]
    return rows,{int(keys[start]):(int(start),int(end)) for start,end in zip(starts,ends)}


def sample_negatives(pool,hard,excluded,count,rng):
    """Unique observed same-context samples; bounded attempts, zero is padding."""
    excluded=set(int(v) for v in excluded);chosen=[];used=set(excluded)
    if not len(pool):return np.zeros(count,np.int32)
    # 50% uniformly observed, 50% high cutoff-safe popularity, without correction.
    for available,requested in [(pool,(count+1)//2),(hard,count//2),(pool,count)]:
        if len(chosen)>=count:break
        draw=rng.choice(available,size=min(len(available),max(8*requested,count)),replace=False)
        added=0
        for item in draw:
            item=int(item)
            if item in used:continue
            chosen.append(item);used.add(item);added+=1
            if len(chosen)==count or added>=requested:break
    result=np.zeros(count,np.int32);result[:len(chosen)]=chosen
    return result


def prepare_one(root,entry,catalog):
    root=Path(root);c=config(root);ctx=FoldContext.load(entry['context'])
    available_before=entry.get('available_before_us',-604_801_000_000)
    if ctx.cutoff_us+86_400_000_000>available_before:raise ValueError('Training/selection labels end after intended checkpoint use')
    labels=pd.read_parquet(entry['labels']);scope=labels.request_id.unique().tolist()
    stats_info=build_statistics(ctx,root,catalog,c)
    sequences=build_sequences(ctx,root,catalog,c,scope)
    key=digest({'sequences':sequences['key'],'statistics':stats_info['key'],'labels':file_hash(entry['labels']),
      'config':c,'code':file_hash(__file__),'validation_role':entry['validation'],'available_before_us':available_before})
    out=root/'data/neural_training'/key[:16];out.mkdir(parents=True,exist_ok=True)
    marker=out/'manifest.json'
    if marker.exists():return json.loads(marker.read_text())
    start=time.perf_counter();queries=pd.read_parquet(Path(sequences['root'])/'queries.parquet')
    stats=np.load(Path(stats_info['root'])/'features.npy',mmap_mode='r')
    pool_rows,pool_slices=pools(catalog,stats)
    label_lists=labels.groupby('request_id',sort=False).target_item_id.agg(list).to_dict()
    positive_count=max(map(len,label_lists.values()))
    positives=np.zeros((len(queries),positive_count),np.int32);negatives=np.zeros((len(queries),c['negative_count']),np.int32)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.register('scope_users',pd.DataFrame({'user_id':queries.user_id.unique()}))
        excluded=con.execute('SELECT e.* FROM exclusions e SEMI JOIN scope_users s USING(user_id)').fetchdf()
        ex={u:set(catalog.rows(g.item_id.to_numpy()).tolist()) for u,g in excluded.groupby('user_id',sort=False)}
        # Prior target interaction is diagnostic, measured on full prefixes.
        diagnostic=labels.merge(queries[['request_id','user_id']],on='request_id').rename(columns={'target_item_id':'item_id'})
        con.register('target_keys',diagnostic)
        own=con.execute('''SELECT DISTINCT k.request_id,k.item_id FROM history h JOIN target_keys k USING(user_id,item_id)
          WHERE h.event_type IN ('view','favorite')''').fetchdf()
    hard_cache={};no_negative=0
    for i,q in enumerate(queries.itertuples(index=False)):
        pos=catalog.rows(label_lists[q.request_id]);positives[i,:len(pos)]=pos
        if (pos<3).any():raise AssertionError('Supervised target outside current catalog')
        key_context=int(catalog.codes(0,[q.microcat_id])[0])*catalog.manifest['metadata_sizes'][1]+int(catalog.codes(1,[q.region_id])[0])
        lo,hi=pool_slices.get(key_context,(0,0));pool=pool_rows[lo:hi]
        if key_context not in hard_cache:
            score=stats[pool,0].astype(np.float32)+3*stats[pool,1].astype(np.float32)+6*stats[pool,2].astype(np.float32)
            order=np.lexsort((pool,-score))[:1024];hard_cache[key_context]=pool[order]
        banned=set(pos.tolist())|ex.get(q.user_id,set())|set(catalog.rows([q.anchor_item_id]).tolist())
        rng=np.random.default_rng(c['seed']^int.from_bytes(hashlib.blake2b(q.request_id.encode(),digest_size=8).digest(),'little'))
        negatives[i]=sample_negatives(pool,hard_cache[key_context],banned,c['negative_count'],rng)
        if not (negatives[i]>0).any():no_negative+=1
        valid=negatives[i]>0
        if any(int(v) in banned for v in negatives[i,valid]):raise AssertionError('Positive/excluded negative')
        if valid.any() and not np.all(stats[negatives[i,valid],5]>0):raise AssertionError('Unavailable negative')
    np.save(out/'positives.npy',positives);np.save(out/'negatives.npy',negatives)
    target_rows=catalog.rows(labels.target_item_id.to_numpy())
    result={'key':key,'root':str(out),'context':entry['context'],'name':entry['name'],'cutoff_us':ctx.cutoff_us,
      'label_end_us':entry['label_end_us'],'validation':entry['validation'],'queries':len(queries),'positive_pairs':len(labels),
      'sequence':sequences,'statistics':stats_info,'maximum_targets':positive_count,'groups_no_sampled_negative':no_negative,
      'target_previously_unseen_fraction':1-len(own)/len(labels),
      'target_globally_cold_at_query_fraction':float((stats[target_rows,5]==0).mean()),
      'targets_lost_to_catalog_dictionary':int((target_rows==1).sum()),
      'negative_policy':'up to 32 uniform observed + 32 high log-event popularity; unique; same current catalog context; anchor/prior messages/all positives excluded; sampled classification, no correction',
      'seconds':time.perf_counter()-start,'queries_are_official_like_positive_groups':True,
      'available_before_us':available_before}
    write_json(marker,result)
    return result


def prepare(root,dev=False):
    root=Path(root);c=config(root);catalog=Catalog(build_catalog(root))
    if dev:
        from .common import development
        entries=development(root)
    else:entries=json.loads((root/'reports/neural_retrieval/snapshots.json').read_text())
    results=[]
    for entry in entries:
        if dev:
            ctx=FoldContext.load(entry['context']);stats=build_statistics(ctx,root,catalog,c)
            seq=build_sequences(ctx,root,catalog,c)
            results.append({'fold':ctx.fold,'context':entry['context'],'sequence':seq,'statistics':stats})
        else:results.append(prepare_one(root,entry,catalog))
        write_json(root/('reports/neural_retrieval/'+('development_data.json' if dev else 'training_data.json')),results)
    return results
