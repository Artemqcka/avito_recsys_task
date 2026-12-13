import argparse,json
from _validation_bootstrap import ROOT
from retrieval.ann import build
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--encoder',default='pooling');p.add_argument('--fold',default='dev_early');a=p.parse_args()
    sources=json.loads((ROOT/f'reports/neural_retrieval/{a.encoder}_sources_mod1.json').read_text())
    source=next(s for s in sources if s['fold']==a.fold)
    result=build(ROOT,source);write_json(ROOT/f'reports/neural_retrieval/{a.encoder}_{a.fold}_index.json',result)
    print(json.dumps({k:result[k] for k in ['root','seconds','bytes']}))
