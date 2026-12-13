"""Bounded context exact search and common deterministic score ordering."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from validation import FoldContext
from validation.io import digest,file_hash,write_json


def catalog_groups(catalog,availability=None):
    root=(Path(availability['root']) if availability else catalog.root)/'context_groups';root.mkdir(exist_ok=True)
    marker=root/'groups.json'
    if marker.exists():
        m=json.loads(marker.read_text());return np.load(root/'rows.npy',mmap_mode='r'),{int(k):tuple(v) for k,v in m['slices'].items()}
    valid=(catalog.meta[:,0]>=3)&(catalog.meta[:,1]>=3);valid[:3]=False
    if availability:
        observed=np.load(Path(availability['root'])/'features.npy',mmap_mode='r')
        valid &= observed[:,5]>0
    rows=np.flatnonzero(valid).astype(np.int32)
    keys=catalog.meta[rows,0].astype(np.int64)*catalog.manifest['metadata_sizes'][1]+catalog.meta[rows,1]
    order=np.argsort(keys,kind='stable');rows=rows[order];keys=keys[order]
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1];ends=np.r_[starts[1:],len(rows)]
    slices={int(keys[s]):(int(s),int(e)) for s,e in zip(starts,ends)}
    np.save(root/'rows.npy',rows);write_json(marker,{'catalog_key':catalog.manifest['key'],'slices':slices,'within_context_order':'signed item ID ascending'})
    return np.load(root/'rows.npy',mmap_mode='r'),slices


def exclusions(ctx,queries,catalog,memory='1600MB'):
    with ctx.open(memory=memory,threads=2) as con:
        con.register('users',pd.DataFrame({'user_id':queries.user_id.unique()}))
        frame=con.execute('SELECT e.* FROM exclusions e SEMI JOIN users u USING(user_id)').fetchdf()
    return {int(u):catalog.rows(g.item_id.to_numpy()) for u,g in frame.groupby('user_id',sort=False)}


def score_keys(similarity,rows,vocabulary,decimals=6):
    return torch.round(similarity*(10**decimals)).long()*(vocabulary+1)-rows.long()[None,:]


@torch.no_grad()
def item_vectors(model,rows,statistics,chunk=65536):
    output=[]
    for start in range(0,len(rows),chunk):
        ids=torch.as_tensor(np.array(rows[start:start+chunk],copy=True),device='cuda',dtype=torch.long)
        # Persisted fp16 vectors define both exact and ANN search, promoted and
        # renormalized consistently. Quantization is separately documented.
        output.append(F.normalize(model.item(ids,statistics).half().float(),dim=-1))
    return torch.cat(output) if output else torch.empty((0,model.c['dimension']),device='cuda')


@torch.no_grad()
def exact_context(q,rows,vectors,banned,k,vocabulary,c):
    n=len(q);take=min(k,len(rows))
    if take==0:return np.empty((n,0),np.int32),np.empty((n,0),np.float32)
    best_key=torch.full((n,take),torch.iinfo(torch.int64).min,device=q.device,dtype=torch.long)
    best_rows=torch.zeros((n,take),device=q.device,dtype=torch.long)
    best_scores=torch.zeros((n,take),device=q.device,dtype=torch.float32)
    # Each batch is query-complete; no query x whole-catalog matrix.
    banned_positions=[]
    for i,values in enumerate(banned):
        p=np.searchsorted(rows,np.asarray(values,np.int32));p=p[p<len(rows)]
        if len(p):
            values_set=set(int(v) for v in values)
            p=np.array([j for j in p if int(rows[j]) in values_set],np.int64)
        banned_positions.append(np.unique(p))
    for start in range(0,len(rows),c['search_item_chunk']):
        end=min(start+c['search_item_chunk'],len(rows));r=torch.as_tensor(np.array(rows[start:end],copy=True),device=q.device,dtype=torch.long)
        scores=q.float()@vectors[start:end].float().T
        key=score_keys(scores,r,vocabulary,c['score_decimals'])
        bi=[];bj=[]
        for i,p in enumerate(banned_positions):
            indices=p[(p>=start)&(p<end)]-start
            if len(indices):bi.extend([i]*len(indices));bj.extend(indices.tolist())
        if bi:key[torch.tensor(bi,device=q.device),torch.tensor(bj,device=q.device)]=torch.iinfo(torch.int64).min
        count=min(take,end-start);values,index=torch.topk(key,count,dim=1)
        candidate_rows=r[index];candidate_scores=scores.gather(1,index)
        merged=torch.cat([best_key,values],1);keep,index=torch.topk(merged,take,dim=1)
        best_rows=torch.cat([best_rows,candidate_rows],1).gather(1,index)
        best_scores=torch.cat([best_scores,candidate_scores],1).gather(1,index);best_key=keep
    invalid=best_key==torch.iinfo(torch.int64).min
    best_rows[invalid]=0;best_scores[invalid]=float('nan')
    return best_rows.cpu().numpy().astype(np.int32),best_scores.cpu().numpy()


@torch.no_grad()
def encode_queries(model,data,statistics,indices=None,batch_size=512):
    indices=np.arange(data.size) if indices is None else np.asarray(indices)
    vectors=np.zeros((len(indices),model.c['dimension']),np.float32)
    for start in range(0,len(indices),batch_size):
        batch=data.batch(indices[start:start+batch_size]);vectors[start:start+batch_size]=model.encode(batch,statistics).cpu().numpy()
    return vectors


@torch.no_grad()
def retrieve_queries(model,data,queries,catalog,statistics,c,indices=None,vector_artifact=None,k=300):
    indices=np.arange(data.size) if indices is None else np.asarray(indices)
    qvectors=encode_queries(model,data,statistics,indices)
    availability=data.manifest.get('statistics') if c.get('observed_only',False) else None
    group_rows,slices=catalog_groups(catalog,availability);context=data.arrays['query_context'][indices,:2]
    keys=context[:,0].astype(np.int64)*catalog.manifest['metadata_sizes'][1]+context[:,1]
    order=np.argsort(keys,kind='stable');starts=np.r_[0,np.flatnonzero(keys[order][1:]!=keys[order][:-1])+1];ends=np.r_[starts[1:],len(order)]
    banned=exclusions(FoldContext.load(data.sequence['context']),queries.iloc[indices],catalog,c['memory'])
    for lo,hi in zip(starts,ends):
        local=order[lo:hi];global_indices=indices[local];key=int(keys[local[0]])
        begin,end=slices.get(key,(0,0));rows=group_rows[begin:end]
        if vector_artifact is None:vectors=item_vectors(model,rows,statistics)
        else:
            block=np.array(vector_artifact[begin:end],dtype=np.float32)
            vectors=F.normalize(torch.as_tensor(block,device='cuda'),dim=-1)
        for first in range(0,len(local),c['search_query_batch']):
            selected=local[first:first+c['search_query_batch']];qi=indices[selected]
            exclude=[]
            for j in qi:
                query=queries.iloc[j]
                exclude.append(np.r_[banned.get(int(query.user_id),np.empty(0,np.int32)),data.arrays['anchor_rows'][j]])
            q=torch.as_tensor(qvectors[selected],device='cuda')
            items,scores=exact_context(q,rows,vectors,exclude,k,catalog.manifest['vocabulary_size'],c)
            yield qi,items,scores
        del vectors


@torch.no_grad()
def build_vectors(model,statistics,catalog,out,metadata,availability=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);marker=out/'manifest.json'
    if marker.exists() and json.loads(marker.read_text())['provenance']==metadata:
        return np.load(out/'vectors.npy',mmap_mode='r')
    rows,slices=catalog_groups(catalog,availability);start=time.perf_counter()
    vectors=np.lib.format.open_memmap(out/'vectors.npy',mode='w+',dtype=np.float16,shape=(len(rows),model.c['dimension']))
    for begin in range(0,len(rows),65536):
        r=torch.as_tensor(np.array(rows[begin:begin+65536],copy=True),device='cuda',dtype=torch.long)
        vectors[begin:begin+len(r)]=model.item(r,statistics).half().cpu().numpy()
    vectors.flush();torch.cuda.synchronize()
    write_json(marker,{'provenance':metadata,'rows':len(rows),'dimension':model.c['dimension'],'dtype':'float16',
      'context_group_catalog':catalog.manifest['key'],'seconds':time.perf_counter()-start,'bytes':(out/'vectors.npy').stat().st_size})
    return np.load(out/'vectors.npy',mmap_mode='r')
