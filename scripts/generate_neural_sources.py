import argparse,json
from _validation_bootstrap import ROOT
from retrieval.generate import generate
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--encoder',choices=['pooling','causal','bidirectional'],default='pooling')
    p.add_argument('--checkpoint');p.add_argument('--sample-mod',type=int,default=1);p.add_argument('--fold',choices=['dev_early','dev_late'])
    a=p.parse_args();training=json.loads((ROOT/f'reports/neural_retrieval/{a.encoder}_training.json').read_text())
    checkpoint=a.checkpoint or training['checkpoint'];data=json.loads((ROOT/'reports/neural_retrieval/development_data.json').read_text())
    sources=[]
    for entry in data:
        if a.fold and a.fold!=entry['fold']:continue
        source=generate(ROOT,checkpoint,entry,a.sample_mod);sources.append(source)
        path=ROOT/f'reports/neural_retrieval/{a.encoder}_sources_mod{a.sample_mod}.json';write_json(path,sources)
        registry=ROOT/'reports/neural_retrieval/source_registry.json'
        old=json.loads(registry.read_text()) if registry.exists() else []
        old=[r for r in old if r['key']!=source['key']]+[source];write_json(registry,old)
        print(json.dumps({k:source[k] for k in ['experiment','fold','cohort','queries','encoding_search_write_seconds','batch_queries_per_second_including_encode_filter_write']}),flush=True)
