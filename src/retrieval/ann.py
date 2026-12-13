"""Production-oriented context shards: exact small pools, HNSW large pools."""
from collections import OrderedDict
import json
from pathlib import Path
import time
import faiss
import numpy as np
from validation.io import digest,file_hash,write_json
from .catalog import Catalog
from .search import catalog_groups


def normalize(values):
    values=np.ascontiguousarray(values,dtype=np.float32)
    norm=np.linalg.norm(values,axis=1,keepdims=True).clip(1e-12)
    return values/norm


class ContextSearch:
    def __init__(self,rows,vectors,c,index=None):
        self.rows=np.asarray(rows,np.int32);self.c=c
        self.vectors=normalize(vectors) if index is None else None
        self.index=index

    def search(self,query,k,banned=()):
        q=np.ascontiguousarray(query,dtype=np.float32).reshape(1,-1)
        n=len(self.rows);fetch=min(n,max(2*k,k+len(banned)+1));attempts=0
        while True:
            attempts+=1
            if self.index is None:
                scores=(self.vectors@q[0]).astype(np.float32);local=np.arange(n)
            else:
                values,locations=self.index.search(q,fetch);valid=locations[0]>=0
                local=locations[0,valid];scores=values[0,valid]
            rows=self.rows[local];valid=~np.isin(rows,np.asarray(banned,np.int32))
            rows=rows[valid];scores=scores[valid]
            rounded=np.rint(scores*10**self.c['score_decimals'])
            order=np.lexsort((rows,-rounded));rows=rows[order][:k];scores=scores[order][:k]
            if len(rows)>=min(k,max(0,n-len(set(banned)))) or self.index is None or fetch>=min(n,4096):break
            fetch=min(n,4096,2*fetch)
        return rows,scores,{'attempts':attempts,'fetch':fetch,'backend':'exact' if self.index is None else 'hnsw'}


def build(root,source):
    root=Path(root);catalog=Catalog(json.loads((Path(source['checkpoint'])/'checkpoint.json').read_text())['catalog'])
    vector_root=Path(source['vector_root']);vm=json.loads((vector_root/'manifest.json').read_text())
    c=json.loads((Path(source['checkpoint'])/'checkpoint.json').read_text())['config']
    # Resolve the identical cutoff-safe corpus used to write the vectors.
    data=json.loads((root/'reports/neural_retrieval/development_data.json').read_text())
    info=next(e for e in data if e['fold']==source['fold'])
    rows,slices=catalog_groups(catalog,info['statistics'] if c.get('observed_only') else None)
    vectors=np.load(vector_root/'vectors.npy',mmap_mode='r')
    key=digest({'vectors':file_hash(vector_root/'manifest.json'),'M':c['ann_M'],'efConstruction':c['ann_ef_construction'],
      'threshold':c['ann_exact_threshold'],'code':file_hash(__file__)})
    out=root/'data/neural_indexes'/key[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return json.loads((out/'manifest.json').read_text())
    faiss.omp_set_num_threads(4);start=time.perf_counter();entries=[]
    for key_context,(lo,hi) in sorted(slices.items(),key=lambda kv:-(kv[1][1]-kv[1][0])):
        n=hi-lo;path=out/f'{key_context}.faiss';begin=time.perf_counter()
        if n<=c['ann_exact_threshold']:
            entries.append({'context':key_context,'start':lo,'end':hi,'items':n,'backend':'exact','seconds':0,'bytes':0});continue
        if not path.exists():
            values=normalize(vectors[lo:hi]);index=faiss.IndexHNSWFlat(c['dimension'],c['ann_M'],faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction=c['ann_ef_construction'];index.hnsw.efSearch=c['ann_ef_search']
            index.add(values);faiss.write_index(index,str(path));del index,values
        entry={'context':key_context,'start':lo,'end':hi,'items':n,'backend':'hnsw','seconds':time.perf_counter()-begin,'bytes':path.stat().st_size}
        entries.append(entry)
        write_json(out/'build_progress.json',{'completed_contexts':len(entries),'seconds':time.perf_counter()-start,'last':entry})
    result={'key':key,'root':str(out),'source_key':source['key'],'checkpoint':source['checkpoint'],'vector_root':str(vector_root),
      'catalog':catalog.manifest,'statistics':info['statistics'],'config':c,'contexts':entries,'seconds':time.perf_counter()-start,
      'bytes':sum(e['bytes'] for e in entries),'faiss_version':faiss.__version__,'threads':4,
      'parallel_index_build_bitwise_determinism':'not guaranteed; saved shard search and explicit score/ID ordering are reused'}
    write_json(out/'manifest.json',result)
    return result


class IndexStore:
    def __init__(self,manifest,budget_bytes=1024**3,serving=None):
        self.manifest=manifest;self.root=Path(manifest['root']);self.c=dict(manifest['config']);self.catalog=Catalog(manifest['catalog'])
        if serving:
            self.c['ann_ef_search']=serving['ann_ef_search'];budget_bytes=serving.get('index_cache_budget_bytes',budget_bytes)
        self.rows,self.slices=catalog_groups(self.catalog,manifest['statistics'] if self.c.get('observed_only') else None)
        self.vectors=np.load(Path(manifest['vector_root'])/'vectors.npy',mmap_mode='r')
        self.entries={e['context']:e for e in manifest['contexts']};self.cache=OrderedDict();self.bytes=0;self.budget=budget_bytes
        faiss.omp_set_num_threads(1)

    def get(self,key):
        start=time.perf_counter()
        if key in self.cache:
            value,size=self.cache.pop(key);self.cache[key]=(value,size)
            return value,True,time.perf_counter()-start
        entry=self.entries[key];lo,hi=entry['start'],entry['end']
        if entry['backend']=='exact':
            value=ContextSearch(self.rows[lo:hi],self.vectors[lo:hi],self.c);size=(hi-lo)*self.c['dimension']*4
        else:
            index=faiss.read_index(str(self.root/f'{key}.faiss'));index.hnsw.efSearch=self.c['ann_ef_search']
            value=ContextSearch(self.rows[lo:hi],None,self.c,index);size=entry['bytes']
        while self.cache and self.bytes+size>self.budget:
            _,(_,old_size)=self.cache.popitem(last=False);self.bytes-=old_size
        self.cache[key]=(value,size);self.bytes+=size
        return value,False,time.perf_counter()-start
