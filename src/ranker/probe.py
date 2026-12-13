"""Small bounded GPU compatibility probe, cached separately from real fitting."""
import json
import time
import numpy as np
from catboost import CatBoostRanker,Pool
from validation.io import write_json


def probe(root):
    path=root/'reports/ranker/gpu_probe.json'
    if path.exists():
        return json.loads(path.read_text())
    start=time.perf_counter();rng=np.random.default_rng(2027)
    x=rng.normal(size=(2048,12)).astype(np.float32)
    y=np.tile(np.r_[1,np.zeros(31,dtype=int)],64)
    groups=np.repeat(np.arange(64),32)
    result={'loss':'YetiRank','iterations':10}
    try:
        model=CatBoostRanker(iterations=10,depth=6,loss_function='YetiRank',task_type='GPU',
          devices='0',random_seed=2027,verbose=False,allow_writing_files=False)
        model.fit(Pool(x,y,group_id=groups))
        result['gpu_compatible']=True
    except Exception as e:
        result.update(gpu_compatible=False,error=repr(e),fallback='CPU; no environment repair')
    result['seconds']=time.perf_counter()-start
    write_json(path,result)
    return result
