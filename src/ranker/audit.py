"""Verify raw inputs, frozen retrieval provenance and unchanged evaluator code."""
import json
from pathlib import Path
import platform
import time
import psutil
import catboost
import numpy as np
import pandas as pd
from validation import FoldContext
from validation.io import code_hash,digest,file_hash,write_json
from .data import guard_source


def audit(root):
    root=Path(root);start=time.perf_counter()
    val=json.loads((root/'reports/validation/latest.json').read_text())
    baseline=json.loads((root/'reports/baseline/results.json').read_text())
    inputs={name:{'expected':meta['sha256'],'actual':file_hash(meta['path'])} for name,meta in val['data'].items()}
    if any(v['expected']!=v['actual'] for v in inputs.values()):
        raise AssertionError('Raw source input changed')
    validation={name:file_hash(root/'src/validation'/name)==expected for name,expected in val['code'].items()}
    if not all(validation.values()):raise AssertionError('Validation construction code changed')
    frozen=[]
    for entry in baseline:
        if entry['experiment']!='E04_hybrid':continue
        out=Path(entry['output']);ctx=FoldContext.load(entry['context'])
        meta=json.loads((out/'evaluation/experiment.json').read_text())
        if code_hash()!=meta['code_sha256']:raise AssertionError('Evaluator code changed')
        c=meta['model_config']['baseline_config'];guard_source(entry,ctx,c,root)
        fkey=json.loads((Path(entry['features'])/'complete.json').read_text())['key']
        nkey=ctx.artifact_key({'feature_key':fkey,'stage':'pop_history','config':c,
          'code':file_hash(root/'src/baseline/sources.py')})
        dkey=ctx.artifact_key({'feature_key':fkey,'config':c,'code':file_hash(root/'src/baseline/directional.py')})
        ekey=ctx.artifact_key({'native_key':nkey,'directional_key':dkey,'experiment':'E04_hybrid','config':c,
          'fusion_code':file_hash(root/'src/baseline/fusion.py')})
        if ekey!=entry['model_key']:raise AssertionError('Baseline retrieval implementation changed')
        fm=json.loads((out/'candidate_features/manifest.json').read_text())
        if fm['source_code_sha256']!=file_hash(root/'src/baseline/candidate_features.py'):
            raise AssertionError('Baseline candidate feature implementation changed')
        actual=file_hash(out/'candidates.parquet');expected=meta['inputs']['candidates']['sha256']
        if actual!=expected:raise AssertionError('Frozen E04 candidate file changed')
        frozen.append({'fold':ctx.fold,'candidates_sha256':actual,'retrieval_code_key_matches':True,
          'evaluator_code_matches':True,'candidate_export_code_matches':True})
    result={'raw_inputs':inputs,'validation_code_matches':validation,'frozen_retrieval':frozen,
      'seconds':time.perf_counter()-start,'holdout_opened':False,
      'environment':{'python':platform.python_version(),'catboost':catboost.__version__,'numpy':np.__version__,
        'pandas':pd.__version__,'ram_total_bytes':psutil.virtual_memory().total,
        'ram_available_bytes':psutil.virtual_memory().available,'disk_free_bytes':psutil.disk_usage(str(root)).free}}
    write_json(root/'reports/ranker/integrity.json',result)
    return result
