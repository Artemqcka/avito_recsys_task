import argparse
from _validation_bootstrap import ROOT
from baseline.runner import run
from pathlib import Path
import json

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Task 03 baseline; locked validation, no submissions.')
    p.add_argument('--config',default=str(ROOT/'configs/baseline.json'))
    p.add_argument('--fold',action='append',choices=['dev_early','dev_late'])
    p.add_argument('--skip-diagnostics',action='store_true')
    p.add_argument('--skip-feature-export',action='store_true')
    a=p.parse_args();results=run(ROOT,a.config,a.fold)
    if not a.skip_feature_export:
        from baseline.candidate_features import export
        from validation import FoldContext
        from validation.io import Recorder
        for r in results:
            if r['experiment']=='E04_hybrid':
                c=json.loads((Path(r['output'])/'evaluation/experiment.json').read_text())['model_config']['baseline_config']
                export(FoldContext.load(r['context']),c,r['natives'],r['output'],Path(r['output'])/'candidate_features',
                  Recorder(ROOT/f'reports/baseline/{r["fold"]}_feature_export_log.json'))
    if not a.skip_diagnostics:
        from baseline.diagnostics import run as diagnose
        diagnose(ROOT)
