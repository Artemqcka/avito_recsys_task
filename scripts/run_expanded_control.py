from _validation_bootstrap import ROOT
from retrieval.common import development
from retrieval.control import generate
from validation.io import write_json

if __name__=='__main__':
    result=[]
    for entry in development(ROOT):
        result.append(generate(ROOT,entry));write_json(ROOT/'reports/neural_retrieval/expanded_control_sources.json',result)
