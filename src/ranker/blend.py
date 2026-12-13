"""One fixed diagnostic rank blend, allowed only after full E05 evaluation."""
import json
from pathlib import Path
import time
from baseline.diagnostics import paired_bootstrap
from validation import FoldContext
from validation.evaluate import evaluate
from validation.io import copy_parquet,digest,file_hash,view,write_json


def run(root):
    root=Path(root);report=root/'reports/ranker'
    results=json.loads((report/'results.json').read_text())
    if {r['fold'] for r in results}!={'dev_early','dev_late'}:
        raise ValueError('Finish both full E05 folds before diagnostic alternatives')
    cfg=json.loads((root/'configs/ranker_blend.json').read_text())
    baseline=json.loads((root/'reports/baseline/results.json').read_text())
    alternatives=[];boot={}
    for result in results:
        refs={b['experiment']:b for b in baseline if b['fold']==result['fold']}
        ctx=FoldContext.load(result['context']);history=Path(refs['E02_history']['output'])
        e04=Path(refs['E04_hybrid']['output']);model=Path(result['output'])
        meta=json.loads((history/'evaluation/experiment.json').read_text())
        if file_hash(history/'candidates.parquet')!=meta['inputs']['candidates']['sha256']:
            raise ValueError('E02 rank reference was modified')
        key=digest({'parent_model':result['model_key'],'configuration':cfg,'code':file_hash(__file__)})
        out=root/'data/ranker_alternatives'/key[:16]/result['fold'];out.mkdir(parents=True,exist_ok=True)
        if not (out/'result.json').exists():
            start=time.perf_counter()
            with ctx.open(memory='1800MB',threads=2) as con:
                view(con,'learned',model/'parts/*.parquet');view(con,'history_rank',history/'candidates.parquet')
                score=f'-({cfg["model_rank_weight"]}*m.rank+{cfg["history_rank_weight"]}*coalesce(h.rank,{cfg["missing_history_rank"]}))'
                copy_parquet(con,f'''WITH fused AS(SELECT m.request_id,m.item_id,{score} score
                  FROM learned m LEFT JOIN history_rank h USING(request_id,item_id))
                  SELECT *,row_number() OVER(PARTITION BY request_id ORDER BY score DESC,item_id) rank
                  FROM fused ORDER BY request_id,rank''',out/'scores.parquet')
                view(con,'scored',out/'scores.parquet')
                rows=con.execute('SELECT count(*) FROM scored').fetchone()[0]
                if rows!=result['membership_checks']['scored_rows']:
                    raise AssertionError('Blend join changed candidate membership')
                copy_parquet(con,'''SELECT q.request_id,s.item_id,s.rank,s.score FROM queries q
                  LEFT JOIN scored s ON q.request_id=s.request_id AND s.rank<=10 ORDER BY q.request_id,s.rank''',out/'final.parquet')
            scoring=time.perf_counter()-start
            evaluation=out/'evaluation'
            if not (evaluation/'experiment.json').exists():
                evaluate(result['context'],candidates=e04/'candidates.parquet',final=out/'final.parquet',output=evaluation,
                  experiment_id=cfg['experiment'],model_config=cfg|{'parent_model_key':result['model_key']},seed=cfg['seed'],
                  notes='One fixed rank blend; E04 membership immutable; development comparison only, no fitting')
            evaluated=json.loads((evaluation/'experiment.json').read_text())
            for metric in ['recall100_positive_macro','candidate_oracle_ndcg10_positive_macro']:
                if abs(evaluated['summary'][metric]-result['metrics'][metric])>1e-12:raise AssertionError(metric)
            write_json(out/'result.json',{'fold':result['fold'],'experiment':cfg['experiment'],'output':str(out),
              'metrics':evaluated['summary'],'scoring_seconds':scoring,'evaluation_seconds':evaluated['elapsed_seconds'],
              'process_peak_ram_bytes':evaluated['process_peak_ram_bytes'],'membership_rows':rows})
        alt=json.loads((out/'result.json').read_text());alternatives.append(alt)
        with ctx.open(memory='512MB',threads=1) as con:
            for name,reference in [('E05',model),('E02_history',history),('E04_hybrid',e04)]:
                boot[result['fold']+'/'+name]=paired_bootstrap(con,reference,out,cfg['seed'])
        write_json(report/'alternatives.json',{'plan':cfg,'results':alternatives,'paired_bootstrap':boot,
          'replace_E05':len(alternatives)==2 and all(b['interval95'][0]>0 for b in boot.values())})
    decision=json.loads((report/'decision.json').read_text())
    replace=all(b['interval95'][0]>0 for b in boot.values())
    decision['fixed_blend_evaluated']=True;decision['fixed_blend_replaces_E05']=replace
    if replace:decision['preferred_model']=cfg['experiment']
    write_json(report/'decision.json',decision)
    return alternatives
