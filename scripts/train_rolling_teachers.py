import argparse,json
from _validation_bootstrap import ROOT
from retrieval.rolling import prepare
from retrieval.train import fit
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--encoder',default='causal',choices=['pooling','causal','bidirectional']);p.add_argument('--family',choices=['B','C','both'],default='both');a=p.parse_args()
    path=ROOT/'reports/neural_retrieval/teacher_registry.json'
    registry=json.loads(path.read_text()) if path.exists() else {}
    if 'A' not in registry:
        info=json.loads((ROOT/f'reports/neural_retrieval/{a.encoder}_training.json').read_text())
        registry['A']=info;write_json(path,registry)
    for family in (['B','C'] if a.family=='both' else [a.family]):
        prepare(ROOT,family)
        model=fit(ROOT,a.encoder,12,datasets_path=ROOT/f'reports/neural_retrieval/rolling_{family}_data.json')
        registry[family]=json.loads((model/'training.json').read_text());write_json(path,registry)
