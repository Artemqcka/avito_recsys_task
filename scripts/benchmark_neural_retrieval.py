import argparse,json
from _validation_bootstrap import ROOT
from retrieval.benchmark import run
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--encoder',default='pooling');p.add_argument('--fold',default='dev_early');p.add_argument('--requests',type=int,default=1000);p.add_argument('--ef-search',type=int);a=p.parse_args()
    source=next(s for s in json.loads((ROOT/f'reports/neural_retrieval/{a.encoder}_sources_mod1.json').read_text()) if s['fold']==a.fold)
    index=json.loads((ROOT/f'reports/neural_retrieval/{a.encoder}_{a.fold}_index.json').read_text())
    index['serving_config']=json.loads((ROOT/'configs/neural_serving.json').read_text())
    if a.ef_search:index['serving_config']['ann_ef_search']=a.ef_search
    result=run(ROOT,source,index,a.requests);write_json(ROOT/f'reports/neural_retrieval/{a.encoder}_{a.fold}_benchmark.json',result)
    print(json.dumps({'component_ms':result['component_ms'],'ann_recall':result['ann_recall'],'baseline_overlap':result['baseline_E04_membership_overlap']}))
