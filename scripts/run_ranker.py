"""Reproducible, resumable Task 04 pipeline; no holdout or submission stage."""
import json
import subprocess
import sys
import time
from _validation_bootstrap import ROOT
from ranker.prepare import prepare
from ranker.data import build_training_data
from ranker.probe import probe
from ranker.model import train
from ranker.predict import predict_fold
from ranker.diagnostics import run
from ranker.audit import audit
from ranker.report import render
from ranker.blend import run as compare_fixed_blend
from validation.io import write_json

if __name__=='__main__':
    start=time.perf_counter();probe(ROOT)
    entries=prepare(ROOT)
    datasets=[]
    for entry in entries:
        datasets.append(build_training_data(ROOT,entry))
        write_json(ROOT/'reports/ranker/training_datasets.json',datasets)
    model=train(ROOT,datasets)
    baseline=json.loads((ROOT/'reports/baseline/results.json').read_text())
    results=[]
    for entry in baseline:
        if entry['experiment']=='E04_hybrid':
            results.append(predict_fold(ROOT,model,entry))
            write_json(ROOT/'reports/ranker/results.json',results)
    run(ROOT)
    if (ROOT/'configs/ranker_blend.json').exists():
        compare_fixed_blend(ROOT)
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/test_ranker.py')],check=True)
    audit(ROOT)
    render(ROOT)
    write_json(ROOT/'reports/ranker/execution.json',{'complete':True,'elapsed_seconds':time.perf_counter()-start,
      'model_dir':str(model),'folds':[r['fold'] for r in results],'holdout_opened':False,'submission_generated':False})
