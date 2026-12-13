import json
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from validation.io import write_json
from .common import config
from .models import MessageRetriever,contrastive_loss,mask_history
from .checkpoint import save,load


def run(root):
    root=Path(root);c=config(root);torch.manual_seed(c['seed']);torch.set_num_threads(4)
    device='cuda';vocab=10000;sizes=[30,88,3946];b=c['batch_size'];l=c['sequence_length']
    results=[]
    for encoder in c['encoders']:
        model=MessageRetriever(vocab,sizes,c,encoder).to(device)
        meta=torch.stack([torch.randint(3,n,(vocab,),device=device) for n in sizes],1).int();known=torch.ones(vocab,dtype=torch.bool,device=device)
        model.item.bind(meta,known);stats=torch.rand((vocab,6),device=device,dtype=torch.float16);stats[:3]=0
        batch={'items':torch.randint(3,vocab,(b,l),device=device),'types':torch.randint(1,4,(b,l),device=device),
          'age':torch.randint(1,64,(b,l),device=device),'recency':torch.rand((b,l),device=device),
          'anchor':torch.zeros((b,l),device=device,dtype=torch.long),'context':torch.ones((b,l),device=device,dtype=torch.long),
          'location':torch.randint(3,sizes[2],(b,l),device=device),'query_context':meta[3:3+b].long(),
          'anchor_rows':torch.randint(3,vocab,(b,),device=device),
          'positives':torch.randint(3,vocab,(b,2),device=device),'negatives':torch.randint(3,vocab,(b,c['negative_count']),device=device)}
        sparse=torch.optim.SparseAdam([model.item.id.weight],lr=c['embedding_learning_rate'])
        dense=torch.optim.AdamW([p for name,p in model.named_parameters() if name!='item.id.weight'],lr=c['dense_learning_rate'])
        def step():
            sparse.zero_grad(set_to_none=True);dense.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if encoder=='bidirectional':
                    masked,target,position,_=mask_history(batch,c['mask_rate']);q,h=model.encode(masked,stats,True)
                    loss=contrastive_loss(q,batch['positives'],batch['negatives'],model,stats,c['temperature'])
                    aux=h[torch.arange(b,device=device),position]
                    loss+=c['auxiliary_weight']*contrastive_loss(torch.nn.functional.normalize(aux.float(),dim=-1),target[:,None],batch['negatives'],model,stats,c['temperature'])
                else:
                    q=model.encode(batch,stats);loss=contrastive_loss(q,batch['positives'],batch['negatives'],model,stats,c['temperature'])
            loss.backward();sparse.step();dense.step()
            return float(loss.detach())
        step();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        losses=[step() for _ in range(20)];torch.cuda.synchronize();seconds=time.perf_counter()-start
        model.eval()
        with torch.no_grad():before=model.encode(batch,stats)
        metadata={'encoder':encoder,'catalog':{'vocabulary_size':vocab,'metadata_sizes':sizes},'config':c}
        path=root/'data/neural_probe'/encoder;save(model,path,metadata)
        loaded,_=load(path,verify=True);loaded.item.bind(meta,known);loaded.eval()
        with torch.no_grad():after=loaded.encode(batch,stats)
        error=float((before-after).abs().max());assert error<1e-6
        results.append({'encoder':encoder,'batch_size':b,'steps':20,'seconds':seconds,'queries_per_second':20*b/seconds,
          'loss_first':losses[0],'loss_last':losses[-1],'reload_max_error':error,
          'gpu_allocated_peak_bytes':torch.cuda.max_memory_allocated(),'gpu_reserved_peak_bytes':torch.cuda.max_memory_reserved()})
        del model,loaded,sparse,dense;torch.cuda.empty_cache()
    write_json(root/'reports/neural_retrieval/gpu_probe.json',{'cuda':torch.cuda.is_available(),'torch':torch.__version__,
      'device':torch.cuda.get_device_name(0),'results':results,'process_ram_bytes':psutil.Process().memory_info().rss})
    return results
