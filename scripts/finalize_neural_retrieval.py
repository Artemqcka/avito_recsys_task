"""Read-only results closure: tests must already have passed; no fitting/inference."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from _validation_bootstrap import ROOT
from retrieval.audit import run
from retrieval.report import build
from validation.io import write_json

if __name__=='__main__':
    report=ROOT/'reports/neural_retrieval'
    tests=json.loads((report/'tests.json').read_text())
    if not tests['success']:raise RuntimeError('Automated tests must pass first')
    run(ROOT);result=build(ROOT)
    plan=json.loads((report/'plan.json').read_text())
    plan.update(revised_user_deadline_assumption='2026-12-13T23:49:00+03:00; approximately one hour from user message at22:49 Moscow',
      completed_at_moscow=datetime.now(ZoneInfo('Europe/Moscow')).isoformat(),
      closure_policy='No new research; preserve E04+E05, export frozen-A training features, stop after Task05. No holdout or final submissions.')
    write_json(report/'plan.json',plan)
    print('Task05 artifacts audited and report rebuilt; holdout remains closed.')
