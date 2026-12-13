import json
from _validation_bootstrap import ROOT
from validation import FoldContext
from validation.io import Recorder
from ranker.features import fit_item_features

if __name__=='__main__':
    entries=json.loads((ROOT/'reports/baseline/results.json').read_text())
    for e in entries:
        if e['experiment']=='E04_hybrid':
            ctx=FoldContext.load(e['context'])
            fit_item_features(ctx,ROOT/'data/ranker_features'/ctx.fingerprint[:16]/'items',
              Recorder(ROOT/f'reports/ranker/{ctx.fold}_item_feature_log.json'))
