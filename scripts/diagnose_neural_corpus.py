import hashlib,json,time
import numpy as np
import pandas as pd
import torch
from _validation_bootstrap import ROOT
from retrieval.catalog import Catalog
from retrieval.checkpoint import load
from retrieval.torch_data import SequenceData
from retrieval.train import torch_statistics
from retrieval.search import retrieve_queries
from validation.io import write_json

if __name__=='__main__':
    info=json.loads((ROOT/'reports/neural_retrieval/pooling_training.json').read_text())
    model,m=load(info['checkpoint']);model.eval();catalog=Catalog(m['catalog'])
    known=np.load(m['known_path']);model.item.bind(torch.as_tensor(np.array(catalog.meta,copy=True),device='cuda'),torch.as_tensor(known,device='cuda'))
    entry=m['validation_snapshot'];data=SequenceData(entry,True);stats=torch_statistics(entry['statistics'])
    queries=pd.read_parquet(data.sequence['root']+'/queries.parquet')
    hashes=np.array([int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little') for s in queries.request_id],np.uint64)
    idx=np.argsort(hashes)[:512];results=[]
    for observed in [False,True]:
        start=time.perf_counter();recall=[];cold=0;count=0
        for qi,rows,scores in retrieve_queries(model,data,queries,catalog,stats,dict(m['config'],observed_only=observed),idx,k=100):
            for j,items in zip(qi,rows):
                positives=data.arrays['positives'][j];positives=positives[positives>0]
                valid=items[items>=3];recall.append(np.isin(positives,valid).mean())
                cold+=int((stats[torch.as_tensor(valid,device='cuda'),5]==0).sum());count+=len(valid)
        results.append({'observed_only':observed,'validation_recall100':float(np.mean(recall)),
          'predicted_globally_cold_fraction':cold/count,'queries':len(idx),'seconds':time.perf_counter()-start})
    write_json(ROOT/'reports/neural_retrieval/corpus_diagnostic.json',{'checkpoint':info['checkpoint'],'internal_validation_only':True,'results':results})
    print(results)
