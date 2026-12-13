"""Resumable final stages. Reuses neural checkpoints; never publishes/opens holdout."""
import argparse,json,subprocess,sys
from _validation_bootstrap import ROOT

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','fallback','train','dev','neural-inference','final','report'],default='all');a=p.parse_args()
    stages={'fallback':['generate_fallback_submission.py'],'train':['train_final_hybrid.py'],
      'dev':['prepare_final_development.py','evaluate_final_hybrid.py'],'neural-inference':['prepare_official_neural.py'],
      'final':['generate_final_hybrid.py'],'report':['audit_final_submissions.py','report_final_delivery.py']}
    for stage in (list(stages) if a.stage=='all' else [a.stage]):
        if stage in ['neural-inference','final']:
            selected=json.loads((ROOT/'reports/final/selection.json').read_text())
            if selected['model']!='hybrid77':continue
        for script in stages[stage]:
            command=[sys.executable,'-X','utf8',str(ROOT/'scripts'/script)]
            if script=='report_final_delivery.py':command+=['--package']
            subprocess.run(command,check=True,cwd=ROOT)
