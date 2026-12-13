import argparse
import json
from _validation_bootstrap import ROOT
from ranker.predict import predict_fold
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Score complete fixed development candidate sets, preserving membership.')
    p.add_argument('--fold',action='append',choices=['dev_early','dev_late'])
    a=p.parse_args()
    model=json.loads((ROOT/'reports/ranker/model.json').read_text())
    baseline=json.loads((ROOT/'reports/baseline/results.json').read_text())
    results=[]
    for r in baseline:
        if r['experiment']=='E04_hybrid' and (not a.fold or r['fold'] in a.fold):
            results.append(predict_fold(ROOT,model['model_dir'],r))
            write_json(ROOT/'reports/ranker/results.json',results)
            print(json.dumps({'fold':r['fold'],'ndcg10':results[-1]['metrics']['ndcg10_positive_macro']}),flush=True)
