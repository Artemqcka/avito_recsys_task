import argparse,json
from _validation_bootstrap import ROOT
from retrieval.common import development
from retrieval.evaluation import evaluate_source
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sources',default='reports/neural_retrieval/multi_anchor.json');a=p.parse_args()
    sources=json.loads((ROOT/a.sources).read_text());refs={r['fold']:r for r in development(ROOT)}
    results=[]
    for source in sources:
        results.append(evaluate_source(ROOT,source,refs[source['fold']]))
        write_json(ROOT/('reports/neural_retrieval/'+sources[0]['experiment']+'_results.json'),results)
