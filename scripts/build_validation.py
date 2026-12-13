import argparse
import json
from _validation_bootstrap import ROOT
from validation.splits import build, load_config

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Build frozen temporal folds; no model fitting.')
    p.add_argument('--config',default=str(ROOT/'configs/validation.json'))
    p.add_argument('--fold',action='append',choices=['dev_early','dev_late','holdout'])
    p.add_argument('--allow-holdout',action='store_true')
    p.add_argument('--skip-diagnostics',action='store_true')
    args=p.parse_args()
    result=build(load_config(args.config),args.fold,allow_holdout=args.allow_holdout)
    if not args.skip_diagnostics:
        from validation.diagnostics import run_diagnostics
        run_diagnostics(result)
    print(json.dumps({'root':result['root'],'report_dir':result['report_dir'],'seconds':result['elapsed_seconds']}))
