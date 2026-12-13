import json
from _validation_bootstrap import ROOT
from ranker.model import train

if __name__=='__main__':
    datasets=json.loads((ROOT/'reports/ranker/training_datasets.json').read_text())
    print(train(ROOT,datasets))
