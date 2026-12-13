"""Measured local retrieval path; explicitly not a deployed-service SLA."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
from torch.nn import functional as F
from validation import FoldContext
from validation.io import parquet,write_json
from ranker.model import MessageRanker
from .ann import IndexStore,ContextSearch
from .catalog import Catalog
from .checkpoint import load
from .common import checkpoint_guard,development
from .online import BaselineStore,unique_pool
from .search import exclusions
from .torch_data import SequenceData
from .train import torch_statistics


def percentiles(values):
    a=np.asarray(values,float)
    return {'n':len(a),'p50':float(np.quantile(a,.5)),'p95':float(np.quantile(a,.95)),
      'p99':float(np.quantile(a,.99)),'mean':float(a.mean())}


def run(root,source,index_manifest,requests=1000):
    root=Path(root);ctx=FoldContext.load(source['context']);start=time.perf_counter()
    if index_manifest['source_key'] != source['key'] or index_manifest['checkpoint'] != source['checkpoint']:
        raise ValueError('ANN index belongs to a different source/checkpoint')
    meta=json.loads((Path(source['checkpoint'])/'checkpoint.json').read_text());checkpoint_guard(meta,ctx.cutoff_us)
    data_entry=next(e for e in json.loads((root/'reports/neural_retrieval/development_data.json').read_text()) if e['fold']==ctx.fold)
    data=SequenceData(data_entry);queries=pd.read_parquet(Path(data.sequence['root'])/'queries.parquet');catalog=Catalog(meta['catalog'])
    context=data.arrays['query_context'];keys=context[:,0].astype(np.int64)*catalog.manifest['metadata_sizes'][1]+context[:,1]
    sizes={e['context']:e['items'] for e in index_manifest['contexts']};pool=np.array([sizes.get(int(k),0) for k in keys])
    length=(data.arrays['items']>0).sum(1);pool_bin=np.searchsorted([2048,10000,50000],pool,side='right')
    hist_bin=np.searchsorted([10,25],length,side='right');stratum=pool_bin*3+hist_bin
    hashes=np.array([int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little') for s in queries.request_id],np.uint64)
    selected=[]
    for value in np.unique(stratum):
        members=np.flatnonzero(stratum==value);selected.extend(members[np.argsort(hashes[members])[:(requests//len(np.unique(stratum))+1)]].tolist())
    selected=np.array(sorted(set(selected),key=lambda i:int(hashes[i])))
    if len(selected)<requests:
        remaining=np.setdiff1d(np.argsort(hashes),selected,assume_unique=False);selected=np.r_[selected,remaining[:requests-len(selected)]]
    selected=selected[:requests];sample=queries.iloc[selected].copy();sample['q_index']=selected
    baseline=next(r for r in development(root) if r['fold']==ctx.fold)
    history=BaselineStore(baseline,sample);banned=exclusions(ctx,sample,catalog);store=IndexStore(index_manifest,serving=index_manifest.get('serving_config'))
    model,_=load(source['checkpoint']);model.eval();known=np.load(meta['known_path'])
    model.item.bind(torch.as_tensor(np.array(catalog.meta,copy=True),device='cuda'),torch.as_tensor(known,device='cuda'))
    stats=torch_statistics(data_entry['statistics']);torch.set_num_threads(4);torch.cuda.synchronize()
    startup=time.perf_counter()-start
    begin=time.perf_counter()
    with torch.no_grad():model.encode(data.batch([int(selected[0])]),stats)
    torch.cuda.synchronize();cold_encode_ms=1000*(time.perf_counter()-begin)
    # Read exact reference outputs only for ANN auditing, never query encoding.
    with ctx.open(memory='1200MB',threads=2) as con:
        con.register('sample_requests',sample[['request_id']])
        exact=con.execute(f'''SELECT s.request_id,s.item_id,s.rank FROM {parquet(source['path'])} s
          SEMI JOIN sample_requests q USING(request_id) WHERE s.item_id IS NOT NULL ORDER BY s.request_id,s.rank''').fetchdf()
        originals=con.execute(f'''SELECT s.request_id,s.item_id,s.rank FROM {parquet(Path(baseline['output'])/'candidates.parquet')} s
          SEMI JOIN sample_requests q USING(request_id) WHERE s.item_id IS NOT NULL ORDER BY s.request_id,s.rank''').fetchdf()
    reference={k:catalog.rows(g.item_id.to_numpy()) for k,g in exact.groupby('request_id',sort=False)}
    original={k:g.item_id.tolist() for k,g in originals.groupby('request_id',sort=False)}
    timing=[];overlap=[];ann_predictions=[];original_overlap=[];same_query_exact=[]
    with torch.no_grad():
        for i in selected:
            q=queries.iloc[i];key=int(keys[i]);torch.cuda.synchronize();t0=time.perf_counter()
            batch=data.batch([int(i)]);prior=banned.get(int(q.user_id),np.empty(0,np.int32));anchor=int(data.arrays['anchor_rows'][i])
            ban=np.r_[prior,anchor];raw_banned=catalog.ids[prior[prior>=3]-3]
            base,multi=history.retrieve(q,raw_banned);torch.cuda.synchronize();t1=time.perf_counter()
            vector=model.encode(batch,stats);cpu=vector.cpu().numpy();torch.cuda.synchronize();t2=time.perf_counter()
            index,cache_hit,index_seconds=store.get(key);t3=time.perf_counter()
            rows,scores,details=index.search(cpu[0],300,ban);t4=time.perf_counter()
            neural=catalog.ids[rows-3].tolist();combined=unique_pool(base,multi,neural);t5=time.perf_counter()
            # Score any new-pool item before ranking; no development labels.
            item_rows=catalog.rows(combined);r=torch.as_tensor(item_rows,device='cuda',dtype=torch.long)
            candidate_vectors=F.normalize(model.item(r,stats).half().float(),dim=-1)
            similarity=(candidate_vectors*vector[0]).sum(1).cpu().numpy();torch.cuda.synchronize();t6=time.perf_counter()
            ref=reference.get(q.request_id,np.empty(0,np.int32))
            for k in [100,300]:overlap.append({'request_id':q.request_id,'k':k,'recall':len(set(rows[:k])&set(ref[:k]))/max(1,len(ref[:k]))})
            expected=original.get(q.request_id,[]);original_overlap.append(len(set(base)&set(expected))/max(1,len(expected)))
            timing.append({'request_id':q.request_id,'search_pool':int(pool[i]),'history_length':int(length[i]),
              'lookup_baseline_ms':1000*(t1-t0),'encode_ms':1000*(t2-t1),'index_lookup_load_ms':1000*(t3-t2),
              'search_filter_ms':1000*(t4-t3),'fusion_ms':1000*(t5-t4),'candidate_similarity_ms':1000*(t6-t5),
              'candidate_path_ms':1000*(t6-t0),'cache_hit':cache_hit,'backend':details['backend'],
              'refill_attempts':details['attempts'],'new_pool_items':len(combined),'ann_items':len(rows)})
            if len(same_query_exact)<32:
                lo,hi=store.slices[key]
                flat=ContextSearch(store.rows[lo:hi],store.vectors[lo:hi],store.c)
                reference_rows,_,_=flat.search(cpu[0],300,ban)
                same_query_exact.append(len(set(rows)&set(reference_rows))/max(1,len(reference_rows)))
            ann_predictions.extend((q.request_id,int(item),rank) for rank,item in enumerate(neural,1))
        subset=selected[:32];batched=model.encode(data.batch(subset),stats)
        single=torch.cat([model.encode(data.batch([int(i)]),stats) for i in subset])
        score_error=float((batched-single).abs().max())
    out=root/'reports/neural_retrieval/benchmarks'/source['key'][:16]/f'ef{store.c["ann_ef_search"]}_n{len(selected)}';out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(timing);frame.to_csv(out/'requests.csv',index=False);pd.DataFrame(ann_predictions,columns=['request_id','item_id','rank']).to_parquet(out/'ann_predictions.parquet',index=False)
    approximate=pd.DataFrame(overlap)
    result={'source_key':source['key'],'fold':ctx.fold,'requests':len(selected),'concurrency':1,'startup_seconds':startup,
      'cold_first_encoding_ms':cold_encode_ms,'component_ms':{k:percentiles(frame[k]) for k in frame if k.endswith('_ms')},
      'warm_index_hit_candidate_path_ms':percentiles(frame.loc[frame.cache_hit,'candidate_path_ms']) if frame.cache_hit.any() else None,
      'index_cache_hit_fraction':float(frame.cache_hit.mean()),'index_cache_budget_bytes':store.budget,'index_cache_resident_bytes':store.bytes,
      'ann_recall':{str(k):float(g.recall.mean()) for k,g in approximate.groupby('k')},
      'ann_same_query_cpu_exact_recall300':float(np.mean(same_query_exact)),
      'ann_same_query_cpu_exact_audit_requests':len(same_query_exact),'ef_search':store.c['ann_ef_search'],
      'baseline_E04_membership_overlap':float(np.mean(original_overlap)),
      'batch_single_query_vector_max_abs_error':score_error,'batch_single_tolerance':1e-4,
      'process_ram_bytes':psutil.Process().memory_info().rss,'gpu_allocated_bytes':torch.cuda.memory_allocated(),
      'new_pool_ranker_included':False,'missing_end_to_end_stages':['Task06 fitted ranker on changed distribution; its complete production feature provider'],
      'cache_assumptions':'Cutoff-safe per-user/context prefix+UI store, graph and popularity pools preloaded offline; real neural encoding/search/filter/fusion/similarity per request. Index cache misses included; no predictions cache.',
      'sample_policy':'Deterministic hash sample stratified by observed context pool size and prefix length; no labels',
      'scope':'local in-memory component benchmark, not deployed service SLA','output':str(out)}
    if score_error>1e-4:result['batch_single_warning']='Observed error exceeded intended tolerance; inspect before production'
    write_json(out/'summary.json',result)
    return result
