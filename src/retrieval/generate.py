"""Shared label-free source generation for pooling/causal/bidirectional encoders."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
import torch
from validation import FoldContext
from validation.io import digest,file_hash,write_json
from .common import checkpoint_guard
from .catalog import Catalog
from .checkpoint import load
from .torch_data import SequenceData
from .train import torch_statistics
from .search import build_vectors,retrieve_queries

NAMES={'pooling':'E08_two_tower','causal':'E09_causal','bidirectional':'E10_message_BERT4Rec'}


def generate(root,checkpoint,entry,sample_mod=1):
    root=Path(root);checkpoint=Path(checkpoint)
    metadata=json.loads((checkpoint/'checkpoint.json').read_text());ctx=FoldContext.load(entry['context'])
    checkpoint_guard(metadata,ctx.cutoff_us)
    c=metadata['config'];catalog=Catalog(metadata['catalog'])
    if file_hash(metadata['known_path'])!=metadata['known_sha256']:raise ValueError('Learned-ID availability mask changed')
    content=file_hash(checkpoint/'checkpoint.json')
    base_key=digest({'checkpoint_content':content,'snapshot':ctx.fingerprint,'statistics':entry['statistics']['key'],
      'catalog':catalog.manifest['key'],'observed_only':c.get('observed_only',False)})
    key=digest({'base':base_key,'sequence':entry['sequence']['key'],'sample_mod':sample_mod,
      'generator_code':file_hash(__file__),'search_code':file_hash(Path(__file__).with_name('search.py'))})
    out=root/'data/neural_sources'/NAMES[metadata['encoder']]/ctx.fold/key[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return json.loads((out/'manifest.json').read_text())
    model,_=load(checkpoint);model.eval();torch.set_num_threads(4)
    known=np.load(metadata['known_path'])
    model.item.bind(torch.as_tensor(np.array(catalog.meta,copy=True),device='cuda'),torch.as_tensor(known,device='cuda'))
    statistics=torch_statistics(entry['statistics']);data=SequenceData(entry)
    queries=pd.read_parquet(Path(data.sequence['root'])/'queries.parquet')
    if sample_mod>1:
        with ctx.open(memory='800MB',threads=2) as con:
            selected=con.execute(f'SELECT request_id FROM queries WHERE hash(user_id)%{int(sample_mod)}=0').fetchnumpy()['request_id']
        indices=np.flatnonzero(queries.request_id.isin(selected).to_numpy())
    else:indices=np.arange(len(queries))
    vector_root=root/'data/neural_vectors'/base_key[:16]
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    vectors=build_vectors(model,statistics,catalog,vector_root,{'checkpoint_content':content,
      'snapshot':ctx.fingerprint,'statistics':entry['statistics']['key'],'observed_only':c.get('observed_only',False)},
      availability=entry['statistics'] if c.get('observed_only',False) else None)
    torch.cuda.synchronize();vector_seconds=time.perf_counter()-start
    schema=pa.schema([('request_id',pa.string()),('item_id',pa.int64()),('rank',pa.int32()),('score',pa.float32()),
      ('raw_similarity',pa.float32()),('item_id_oov',pa.uint8())])
    target=out/'candidates.parquet';temporary=out/'candidates.building.parquet';rows_written=0
    seen_queries=np.zeros(len(queries),bool);count_queries=0;search_start=time.perf_counter()
    with pq.ParquetWriter(temporary,schema,compression='zstd') as writer:
        for qi,rows,scores in retrieve_queries(model,data,queries,catalog,statistics,c,indices,vectors,k=c['search_k']):
            request=[];ids=[];ranks=[];rounded=[];raw=[];oov=[]
            for index,items,similarity in zip(qi,rows,scores):
                valid=items>=3;items=items[valid];similarity=similarity[valid];n=len(items)
                if not n:
                    request.append(queries.iloc[index].request_id);ids.append(None);ranks.append(None);rounded.append(None);raw.append(None);oov.append(None)
                else:
                    request.extend([queries.iloc[index].request_id]*n);ids.extend(catalog.ids[items-3].tolist())
                    ranks.extend(range(1,n+1));rounded.extend(np.round(similarity,c['score_decimals']).tolist())
                    raw.extend(similarity.tolist());oov.extend((~known[items]).astype(np.uint8).tolist())
                seen_queries[index]=True;count_queries+=1;rows_written+=n
            table=pa.Table.from_arrays([pa.array(v,type=schema.field(i).type) for i,v in enumerate([request,ids,ranks,rounded,raw,oov])],schema=schema)
            writer.write_table(table)
    torch.cuda.synchronize();search_seconds=time.perf_counter()-search_start
    if seen_queries.sum()!=len(indices):raise AssertionError('Source query membership changed')
    temporary.replace(target)
    # Query features are cutoff-safe and stored once, rather than copied 300x.
    features=queries.iloc[indices][['request_id']].copy()
    items=data.arrays['items'][indices];valid=items>0
    features['neural_history_length']=valid.sum(1)
    features['neural_history_oov_fraction']=(((items==1)|(~known[items]))&valid).sum(1)/valid.sum(1).clip(1)
    features.to_parquet(out/'query_features.parquet',index=False)
    mem=psutil.Process().memory_info()
    result={'key':key,'experiment':NAMES[metadata['encoder']],'encoder':metadata['encoder'],'fold':ctx.fold,
      'context':entry['context'],'cutoff_us':ctx.cutoff_us,'checkpoint':str(checkpoint),'checkpoint_content_sha256':content,
      'checkpoint_available_after_us':max(metadata['max_training_label_end_us'],metadata['selection_label_end_us']),
      'path':str(target),'root':str(out),'vector_root':str(vector_root),'sample_mod':sample_mod,
      'cohort':'FULL' if sample_mod==1 else f'LABEL-INDEPENDENT hash(user_id)%{sample_mod}=0',
      'queries':len(indices),'candidate_rows':rows_written,'label_free':True,'target_injection':False,'query_feature_schema':2,
      'search_corpus':'observed-as-of cutoff within fixed current catalog' if c.get('observed_only') else 'full current catalog',
      'vector_build_or_cache_seconds':vector_seconds,'encoding_search_write_seconds':search_seconds,
      'batch_queries_per_second_including_encode_filter_write':len(indices)/search_seconds,
      'gpu_allocated_peak_bytes':torch.cuda.max_memory_allocated(),'gpu_reserved_peak_bytes':torch.cuda.max_memory_reserved(),
      'process_peak_ram_bytes':getattr(mem,'peak_wset',mem.rss),'bytes':target.stat().st_size,
      'similarity':'cosine after float16 item-vector storage and float32 renormalization; scores rounded to 6 decimals, ties signed ID ascending'}
    write_json(out/'manifest.json',result)
    return result
