from _validation_bootstrap import ROOT
from retrieval.common import development
from retrieval.multi_anchor import generate
from validation.io import write_json

if __name__=='__main__':
    results=[]
    for entry in development(ROOT):
        results.append(generate(ROOT,entry))
        write_json(ROOT/'reports/neural_retrieval/multi_anchor.json',results)
