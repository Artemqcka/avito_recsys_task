import json
from _validation_bootstrap import ROOT
from ranker.data import build_training_data
from validation.io import write_json

if __name__=='__main__':
    entries=json.loads((ROOT/'reports/ranker/training_snapshots.json').read_text())
    datasets=[]
    for entry in entries:
        datasets.append(build_training_data(ROOT,entry))
        write_json(ROOT/'reports/ranker/training_datasets.json',datasets)
