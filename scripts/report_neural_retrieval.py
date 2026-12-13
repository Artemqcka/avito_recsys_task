from _validation_bootstrap import ROOT
from retrieval.report import build

if __name__=='__main__':
    result=build(ROOT);print('reports/neural_retrieval_report.md; same-budget comparisons and summary.json rebuilt')
