"""Run the unittest suite and save a UTF-8 log plus machine-readable status."""
import contextlib
import io
import json
import time
import unittest
from _validation_bootstrap import ROOT
from validation.io import code_hash, write_json

if __name__=='__main__':
    started=time.perf_counter()
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_validation.py')
    with contextlib.redirect_stdout(stream):
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report=ROOT/'reports/validation'
    report.mkdir(parents=True,exist_ok=True)
    (report/'tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    summary=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                 skipped=len(result.skipped),success=result.wasSuccessful(),
                 seconds=time.perf_counter()-started,code_sha256=code_hash())
    write_json(report/'tests.json',summary)
    print(json.dumps(summary))
    raise SystemExit(0 if result.wasSuccessful() else 1)
