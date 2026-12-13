"""Export label-free hybrid features for the next ranking stage."""
import json
from pathlib import Path
from _validation_bootstrap import ROOT
from validation import FoldContext
from validation.io import Recorder
from baseline.candidate_features import export

if __name__=='__main__':
    results=json.loads((ROOT/'reports/baseline/results.json').read_text())
    for r in results:
        if r['experiment']=='E04_hybrid':
            c=json.loads((Path(r['output'])/'evaluation/experiment.json').read_text())['model_config']['baseline_config']
            export(FoldContext.load(r['context']),c,r['natives'],r['output'],Path(r['output'])/'candidate_features',
              Recorder(ROOT/f'reports/baseline/{r["fold"]}_feature_export_log.json'))
