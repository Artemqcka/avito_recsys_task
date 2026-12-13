"""Private evaluation sensitivity of a FROZEN current-trained hybrid.

This is not a retrained historical model: current-snapshot feature bias remains.
Queries are matched before reading labels. The selected observed universe/metadata,
pre-T exclusions and distinct observed labels are respected by the shared evaluator.
"""
import json
from pathlib import Path
from validation import FoldContext
from validation.eligibility import eligible_sql
from validation.evaluate import evaluate
from validation.io import copy_parquet, digest, file_hash, view, write_json
from validation.splits import link_file


def run(root,fold='dev_early'):
    root=Path(root)
    if fold not in ['dev_early','dev_late']:
        raise PermissionError('Holdout is locked')
    build=json.loads((root/'reports/validation/latest.json').read_text())
    entries=json.loads((root/'reports/baseline/results.json').read_text())
    run=next(x for x in entries if x['fold']==fold and x['experiment']=='E04_hybrid')
    primary=FoldContext.load(run['context'])
    observed=FoldContext.load(build['folds'][fold]['policies']['observed']['context'])
    key=digest({'original_model':run['model_key'],'observed_snapshot':observed.fingerprint,'code':file_hash(__file__)})
    base=root/'data/baseline_sensitivity'/key[:16];model=base/fold/'observed/model';private=model.parent/'private'
    if (base/'evaluation/experiment.json').exists():
        return json.loads((base/'evaluation/experiment.json').read_text())
    model.mkdir(parents=True,exist_ok=True);private.mkdir(exist_ok=True)
    # Make the input-data fingerprint discoverable by the unchanged evaluator.
    link_file(Path(build['root'])/'build.json',base/'build.json')
    for name in ['history','catalog','exclusions','pool_counts']:
        link_file(observed.model_dir/f'{name}.parquet',model/f'{name}.parquet')
    with observed.open(memory='1500MB',threads=2) as con:
        view(con,'primary_queries',primary.model_dir/'queries.parquet')
        copy_parquet(con,'SELECT q.* FROM queries q SEMI JOIN primary_queries p USING(request_id)',model/'queries.parquet')
        copy_parquet(con,'SELECT f.* FROM query_features f SEMI JOIN primary_queries p USING(request_id)',model/'query_features.parquet')
        view(con,'matched_queries',model/'queries.parquet')
        view(con,'queries',model/'queries.parquet')
        view(con,'observed_labels',observed.model_dir.parent/'private/labels.parquet')
        copy_parquet(con,'SELECT l.* FROM observed_labels l JOIN queries q USING(request_id)',private/'labels.parquet')
        # Preserve the frozen model's ordering; no labels or target injection.
        sql='''WITH r AS(SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id ORDER BY original_rank,item_id) rank FROM allowed)
          SELECT q.request_id,r.item_id,r.rank FROM queries q LEFT JOIN r USING(request_id)'''
        parts=base/'parts';parts.mkdir(exist_ok=True)
        config=json.loads((Path(run['output'])/'evaluation/experiment.json').read_text())['model_config']['baseline_config']
        for b in range(config['buckets']):
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM matched_queries WHERE hash(user_id)%{config["buckets"]}={b}')
            view(con,'original_candidates',Path(run['output'])/f'parts/bucket_{b}.parquet')
            con.execute('CREATE OR REPLACE TEMP VIEW pairs AS SELECT h.request_id,h.item_id,h.rank original_rank FROM original_candidates h JOIN queries q USING(request_id) WHERE h.item_id IS NOT NULL')
            con.execute(f'CREATE OR REPLACE TEMP VIEW allowed AS {eligible_sql()}')
            copy_parquet(con,sql,parts/f'bucket_{b}.parquet')
        from validation.io import parquet
        copy_parquet(con,f'SELECT * FROM {parquet(parts/"*.parquet")}',base/'candidates.parquet')
        view(con,'filtered',base/'candidates.parquet')
        copy_parquet(con,'SELECT * FROM filtered WHERE rank<=10 OR rank IS NULL',base/'final.parquet')
        counts=con.execute('SELECT count(*) queries,count(DISTINCT request_id) distinct_queries FROM matched_queries').fetchdf().to_dict('records')[0]
    metadata=json.loads((observed.model_dir/'context.json').read_text())
    metadata['cache_key']=key
    metadata['sensitivity']='frozen current-trained model; matched queries; observed eligibility and labels; not historical refit'
    write_json(model/'context.json',metadata)
    result=evaluate(model/'context.json',candidates=base/'candidates.parquet',final=base/'final.parquet',
      output=base/'evaluation',experiment_id='E04_frozen_observed_sensitivity',
      model_config={'original_model_key':run['model_key'],'mode':metadata['sensitivity']},
      notes='Different label/candidate universe. Scores are not directly comparable as model gains. No refit or overfetch beyond original current top-100.')
    write_json(root/f'reports/baseline/{fold}/observed_sensitivity.json',dict(counts=counts,experiment=result,
      limitation=metadata['sensitivity']))
    return result
