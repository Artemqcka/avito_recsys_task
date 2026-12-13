import json
from _validation_bootstrap import ROOT
from retrieval.audit import run

if __name__=='__main__':
    result=run(ROOT);print(json.dumps({'success':result['success'],'checks':len(result['checks']),'features':result['training_features']}))
