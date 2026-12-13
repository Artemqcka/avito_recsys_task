import argparse
import json
from _validation_bootstrap import ROOT
from validation.smoke import smoke

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Synthetic real-data smoke only; no baseline/model fitting.')
    p.add_argument('--context',required=True);p.add_argument('--output',required=True)
    p.add_argument('--max-candidates',type=int,default=3)
    a=p.parse_args()
    result=smoke(a.context,a.output,max_candidates=a.max_candidates)
    print(json.dumps(result['summary']))
