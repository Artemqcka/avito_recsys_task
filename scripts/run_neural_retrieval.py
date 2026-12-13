"""Shared, resumable Task 05 stages; no holdout/submission/publication actions."""
import argparse,json,time
from _validation_bootstrap import ROOT
from validation.io import write_json


def train(encoders,epochs):
    from retrieval.train import fit
    for encoder in encoders:fit(ROOT,encoder,epochs)


def sources(encoders,sample_mod):
    from retrieval.generate import generate
    data=json.loads((ROOT/'reports/neural_retrieval/development_data.json').read_text())
    for encoder in encoders:
        model=json.loads((ROOT/f'reports/neural_retrieval/{encoder}_training.json').read_text())
        values=[]
        for entry in data:
            source=generate(ROOT,model['checkpoint'],entry,sample_mod);values.append(source)
            write_json(ROOT/f'reports/neural_retrieval/{encoder}_sources_mod{sample_mod}.json',values)
            registry=ROOT/'reports/neural_retrieval/source_registry.json'
            old=json.loads(registry.read_text()) if registry.exists() else []
            write_json(registry,[s for s in old if s['key']!=source['key']]+[source])
            print(json.dumps({k:source[k] for k in ['experiment','fold','queries','encoding_search_write_seconds']}),flush=True)


def evaluate(encoders,sample_mod):
    from retrieval.common import development
    from retrieval.evaluation import evaluate_source
    baseline={r['fold']:r for r in development(ROOT)}
    for encoder in encoders:
        entries=json.loads((ROOT/f'reports/neural_retrieval/{encoder}_sources_mod{sample_mod}.json').read_text());results=[]
        for entry in entries:
            result=evaluate_source(ROOT,entry,baseline[entry['fold']]);results.append(result)
            write_json(ROOT/f'reports/neural_retrieval/{entry["experiment"]}_results.json',results)
            registry=ROOT/'reports/neural_retrieval/evaluation_registry.json'
            old=json.loads(registry.read_text()) if registry.exists() else []
            write_json(registry,[r for r in old if r['output']!=result['output']]+[result])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','prepare','train','sources','evaluate'],default='all')
    p.add_argument('--encoders',nargs='+',choices=['pooling','causal','bidirectional'],default=['pooling','causal','bidirectional'])
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--sample-mod',type=int,default=1);a=p.parse_args()
    if a.stage in ['all','prepare']:
        from retrieval.snapshots import prepare as snapshots
        from retrieval.training_data import prepare
        snapshots(ROOT);prepare(ROOT);prepare(ROOT,True)
    if a.stage in ['all','train']:train(a.encoders,a.epochs)
    if a.stage in ['all','sources']:sources(a.encoders,a.sample_mod)
    if a.stage in ['all','evaluate']:evaluate(a.encoders,a.sample_mod)
