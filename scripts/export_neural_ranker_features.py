import json,argparse
from pathlib import Path
from _validation_bootstrap import ROOT
from retrieval.generate import generate
from retrieval.ranker_features import export
from validation.io import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--frozen',action='store_true');args=p.parse_args()
    teachers=json.loads((ROOT/'reports/neural_retrieval/teacher_registry.json').read_text())
    bdata=json.loads((ROOT/'reports/neural_retrieval/rolling_B_data.json').read_text())
    cdata=json.loads((ROOT/'reports/neural_retrieval/rolling_C_data.json').read_text())
    scopes=[next(d for d in bdata if d['validation']),next(d for d in cdata if d['validation'])]
    bases=json.loads((ROOT/'reports/ranker/training_snapshots.json').read_text())
    multi=json.loads((ROOT/'reports/neural_retrieval/ranker_E07_sources.json').read_text())
    artifacts=[]
    for entry,teacher in zip(scopes,['A','A'] if args.frozen else ['A','B']):
        base=next(b for b in bases if b['cutoff_us']==entry['cutoff_us'])
        e07=next(s for s in multi if s['cutoff_us']==entry['cutoff_us'])
        checkpoint=teachers[teacher]['checkpoint']
        neural=generate(ROOT,checkpoint,entry)
        neural['cohort']='ALL POSITIVE RANKER-TRAINING QUERY GROUPS; supervised scope, label-free scores'
        neural['scope_selected_using_training_labels']=True
        write_json(Path(neural['root'])/'manifest.json',neural)
        artifacts.append(export(ROOT,base,entry,e07,neural,checkpoint))
        write_json(ROOT/'reports/neural_retrieval/task06_feature_artifacts.json',artifacts)
