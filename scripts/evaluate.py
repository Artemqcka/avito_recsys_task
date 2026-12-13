import argparse
import json
from _validation_bootstrap import ROOT
from validation.evaluate import evaluate

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Evaluate ranked candidate/final parquet or long CSV predictions.')
    p.add_argument('--context',required=True)
    p.add_argument('--candidates')
    p.add_argument('--final')
    p.add_argument('--sources')
    p.add_argument('--output',required=True)
    p.add_argument('--experiment-id',required=True)
    p.add_argument('--model-config',help='JSON file with model settings')
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--notes',default='')
    p.add_argument('--diagnostic-missing',action='store_true')
    p.add_argument('--allow-holdout',action='store_true')
    a=p.parse_args()
    result=evaluate(a.context,candidates=a.candidates,final=a.final,sources=a.sources,output=a.output,
      experiment_id=a.experiment_id,model_config=json.loads(open(a.model_config,encoding='utf-8').read()) if a.model_config else None,
      seed=a.seed,notes=a.notes,diagnostic_missing=a.diagnostic_missing,allow_holdout=a.allow_holdout)
    print(json.dumps(result['summary']))
