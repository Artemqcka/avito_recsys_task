"""Earlier-window neural fitting with full-context chronological validation."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import psutil
import torch
from torch.nn import functional as F
from validation.io import digest,file_hash,write_json
from .catalog import Catalog,build as build_catalog
from .common import config,checkpoint_guard
from .models import MessageRetriever,contrastive_loss,mask_history
from .torch_data import SequenceData
from .checkpoint import save
from .search import retrieve_queries


def torch_statistics(manifest):
    values=np.load(Path(manifest['root'])/'features.npy',mmap_mode='r')
    return torch.as_tensor(np.array(values,copy=True),device='cuda')


def learned_ids(datasets,vocabulary):
    known=np.zeros(vocabulary,bool);known[:3]=True
    for data in datasets:
        for name in ['items','anchor_rows','positives','negatives']:
            values=data.arrays[name]
            for start in range(0,len(values),4096):known[np.asarray(values[start:start+4096]).ravel()]=True
    return known


def warm_start(model,path):
    path=Path(path);metadata=json.loads((path/'checkpoint.json').read_text())
    dense=torch.load(path/'dense.pt',map_location='cuda',weights_only=True)
    current=model.state_dict();compatible={k:v for k,v in dense.items() if k in current and current[k].shape==v.shape and not k.startswith('output.')}
    model.load_state_dict(compatible,strict=False)
    with torch.no_grad():
        for shard in metadata['embedding_shards']:
            values=torch.load(path/shard['path'],map_location='cpu',weights_only=True)
            model.item.id.weight[shard['start']:shard['start']+shard['rows']].copy_(values)


def validate(model,data,queries,catalog,statistics,c,indices):
    model.eval();start=time.perf_counter();recall=[];pairs=0;hit_pairs=0
    with torch.no_grad():
        for qi,items,scores in retrieve_queries(model,data,queries,catalog,statistics,c,indices,k=100):
            for i,rows in zip(qi,items):
                target=data.arrays['positives'][i];target=target[target>0]
                hits=np.isin(target,rows).sum();recall.append(float(hits/len(target)));pairs+=len(target);hit_pairs+=hits
    torch.cuda.synchronize()
    return {'recall100_positive_macro':float(np.mean(recall)),'queries':len(recall),'target_pairs':pairs,
      'hit_pairs':int(hit_pairs),'seconds':time.perf_counter()-start,'full_context_catalog_search':True,
      'target_injection':False}


def fit(root,encoder='pooling',epochs=None,warm=None,datasets_path=None):
    root=Path(root);c=config(root);epochs=epochs or c['epochs']
    manifests=json.loads(Path(datasets_path or root/'reports/neural_retrieval/training_data.json').read_text())
    training=[m for m in manifests if not m['validation']];validation=next(m for m in manifests if m['validation'])
    if any(m['label_end_us']>validation['cutoff_us'] for m in training):raise ValueError('Training overlaps chronological validation labels')
    catalog=Catalog(build_catalog(root))
    key=digest({'data':[m['key'] for m in manifests],'catalog':catalog.manifest['key'],'config':c,'encoder':encoder,
      'epochs':epochs,'warm':file_hash(Path(warm)/'checkpoint.json') if warm else None,
      'model_code':file_hash(Path(__file__).with_name('models.py')),'trainer_code':file_hash(__file__),
      'search_code':file_hash(Path(__file__).with_name('search.py'))})
    out=root/'data/neural_models'/key[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'training.json').exists():
        write_json(root/f'reports/neural_retrieval/{encoder}_training.json',json.loads((out/'training.json').read_text()))
        return out
    torch.manual_seed(c['seed']);np.random.seed(c['seed']);torch.set_num_threads(4)
    train_data=[SequenceData(m,True) for m in training];val_data=SequenceData(validation,True)
    known=learned_ids(train_data,catalog.manifest['vocabulary_size']);np.save(out/'known.npy',known)
    weight_bytes=catalog.manifest['vocabulary_size']*c['item_id_dimension']*4
    expected=3*weight_bytes+len(manifests)*catalog.manifest['vocabulary_size']*6*2+1_000_000_000
    # Release the previous teacher's unused allocator cache before budgeting a
    # sequential fit. Reserved-but-unallocated CUDA memory is reusable, not OOM.
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info()
    if expected>free:raise MemoryError(f'Explicit dense SparseAdam state budget {expected} exceeds available {free}')
    model=MessageRetriever(catalog.manifest['vocabulary_size'],catalog.manifest['metadata_sizes'],c,encoder,device='cuda').cuda()
    if warm:warm_start(model,warm)
    model.item.bind(torch.as_tensor(np.array(catalog.meta,copy=True),device='cuda'),torch.as_tensor(known,device='cuda'))
    stats=[torch_statistics(m['statistics']) for m in training];val_stats=torch_statistics(validation['statistics'])
    sparse=torch.optim.SparseAdam([model.item.id.weight],lr=c['embedding_learning_rate'])
    dense=torch.optim.AdamW([p for name,p in model.named_parameters() if name!='item.id.weight'],lr=c['dense_learning_rate'])
    val_queries=pd.read_parquet(Path(validation['sequence']['root'])/'queries.parquet')
    hashes=np.array([int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little') for s in val_queries.request_id],np.uint64)
    indices=np.argsort(hashes,kind='stable')[:512]
    metadata={'key':key,'encoder':encoder,'config':c,'catalog':catalog.manifest,'training_snapshots':training,
      'validation_snapshot':validation,'known_path':str(out/'known.npy'),'known_sha256':file_hash(out/'known.npy'),
      'effective_learned_id_count':int(known[3:].sum()),'max_training_label_end_us':max(m['label_end_us'] for m in training),
      'selection_label_end_us':validation['label_end_us'],'vocabulary_behavior_cutoff_us':max(m['label_end_us'] for m in training),
      'used_development_labels':False,'warm_start':str(warm) if warm else None,'epochs_requested':epochs,
      'embedding_optimizer_state_bytes_expected':2*weight_bytes,'gpu_total_bytes':total,'gpu_free_before_fit_bytes':free,
      'loss':'multi-positive sampled contrastive classification; no full-softmax sampling correction; no in-batch negatives',
      'item_vocabulary':'universal current-catalog ID mapping; learned route only for IDs in earlier training inputs/targets/negatives; all other IDs use trained OOV/metadata path'}
    intended_use=validation.get('available_before_us',-604_801_000_000)
    metadata['intended_earliest_use_us']=intended_use
    checkpoint_guard(metadata,intended_use)
    write_json(out/'provenance.json',metadata)
    rng=np.random.default_rng(c['seed']);best=-1;trace=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,epochs+1):
        model.train();epoch_start=time.perf_counter();losses=[];seen=0;aux_masks=[]
        for data,statistics in zip(train_data,stats):
            order=rng.permutation(data.size)
            for begin in range(0,len(order),c['batch_size']):
                batch=data.batch(order[begin:begin+c['batch_size']]);sparse.zero_grad(set_to_none=True);dense.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if encoder=='bidirectional':
                        masked,target,position,mask=mask_history(batch,c['mask_rate']);q,h=model.encode(masked,statistics,True)
                        loss=contrastive_loss(q,batch['positives'],batch['negatives'],model,statistics,c['temperature'])
                        aux=F.normalize(h[torch.arange(len(q),device='cuda'),position].float(),dim=-1)
                        loss+=c['auxiliary_weight']*contrastive_loss(aux,target[:,None],batch['negatives'],model,statistics,c['temperature'])
                        aux_masks.append(float(mask.float().mean()))
                    else:
                        q=model.encode(batch,statistics)
                        loss=contrastive_loss(q,batch['positives'],batch['negatives'],model,statistics,c['temperature'])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite contrastive loss')
                loss.backward();sparse.step();dense.step();losses.append(float(loss.detach()));seen+=len(q)
        torch.cuda.synchronize();training_seconds=time.perf_counter()-epoch_start
        score=validate(model,val_data,val_queries,catalog,val_stats,c,indices)
        row={'epoch':epoch,'loss':float(np.mean(losses)),'training_seconds':training_seconds,'queries_per_second':seen/training_seconds,
          'validation':score,'auxiliary_effective_mask_fraction':float(np.mean(aux_masks)) if aux_masks else None}
        trace.append(row);print(json.dumps({'encoder':encoder,**row}),flush=True)
        if score['recall100_positive_macro']>best:
            best=score['recall100_positive_macro'];metadata.update(selected_epoch=epoch,selection_metric=score)
            save(model,out/'checkpoint',metadata)
        write_json(out/'trace.json',trace)
    mem=psutil.Process().memory_info()
    result={'model_dir':str(out),'checkpoint':str(out/'checkpoint'),'key':key,'encoder':encoder,'trace':trace,
      'best_validation_recall100':best,'seconds':time.perf_counter()-start,'gpu_allocated_peak_bytes':torch.cuda.max_memory_allocated(),
      'gpu_reserved_peak_bytes':torch.cuda.max_memory_reserved(),'process_peak_ram_bytes':getattr(mem,'peak_wset',mem.rss),
      'learned_ids':int(known.sum()),'weight_bytes':weight_bytes,'optimizer_dense_state_bytes':2*weight_bytes}
    write_json(out/'training.json',result);write_json(root/f'reports/neural_retrieval/{encoder}_training.json',result)
    return out
