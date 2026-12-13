import contextlib
import io
import json
import time
import unittest
from _validation_bootstrap import ROOT
from validation.io import digest,file_hash,write_json

if __name__=='__main__':
    start=time.perf_counter();stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    with contextlib.redirect_stdout(stream):
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    out=ROOT/'reports/ranker';out.mkdir(exist_ok=True)
    (out/'tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    summary={'tests':result.testsRun,'success':result.wasSuccessful(),'errors':len(result.errors),
      'failures':len(result.failures),'seconds':time.perf_counter()-start,
      'ranker_code_sha256':digest({p.name:file_hash(p) for p in sorted((ROOT/'src/ranker').glob('*.py'))})}
    write_json(out/'tests.json',summary);print(json.dumps(summary))
    raise SystemExit(not result.wasSuccessful())
