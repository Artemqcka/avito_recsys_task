import json
from _validation_bootstrap import ROOT
from retrieval.multi_anchor import generate
from validation.io import write_json

if __name__=='__main__':
    entries=json.loads((ROOT/'reports/ranker/training_snapshots.json').read_text());sources=[]
    for entry in entries:
        sources.append(generate(ROOT,entry));write_json(ROOT/'reports/neural_retrieval/ranker_E07_sources.json',sources)
