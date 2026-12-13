"""Deterministic ID-ordered dummy lists, exclusively evaluator plumbing checks."""
from pathlib import Path
from .context import FoldContext
from .eligibility import eligible_sql
from .io import copy_parquet, literal, view
from .evaluate import evaluate


def smoke(context_path, output, max_candidates=3):
    if not 1<=max_candidates<=100:
        raise ValueError('Smoke candidate count must be in 1..100')
    ctx=FoldContext.load(context_path)
    output=Path(output)
    if (output/'evaluation/experiment.json').exists():
        raise FileExistsError('Completed smoke experiment exists; use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    with ctx.open() as con:
        # A bounded ID-ordered shortlist, never query x the entire catalog.
        con.execute(f'''CREATE TEMP TABLE shortlist AS SELECT * FROM catalog
          WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
          QUALIFY row_number() OVER(PARTITION BY microcat_id,region_id ORDER BY item_id)<={max_candidates+1}''')
        con.execute('CREATE TEMP TABLE smoke_queries AS SELECT * FROM queries')
        # Candidate IDs all come from this exact metadata subset. Using it for
        # lookup is equivalent to looking up those IDs in the full catalog.
        con.execute('CREATE OR REPLACE TEMP VIEW catalog AS SELECT * FROM shortlist')
        con.execute('''CREATE TEMP VIEW pairs AS SELECT q.request_id,c.item_id FROM queries q
          JOIN shortlist c USING(microcat_id,region_id)''')
        con.execute(f'CREATE TEMP VIEW allowed AS {eligible_sql()}')
        sql=f'''WITH ranked AS(SELECT *,row_number() OVER(PARTITION BY request_id ORDER BY item_id) rank FROM allowed)
          SELECT q.request_id,r.item_id,r.rank FROM queries q LEFT JOIN ranked r
          ON q.request_id=r.request_id AND r.rank<={max_candidates} ORDER BY q.request_id,r.rank'''
        batches=16 if max_candidates>10 else 1
        parts=output/'candidate_parts';parts.mkdir(exist_ok=True)
        for batch in range(batches):
            print(f'dummy batch {batch+1}/{batches}',flush=True)
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM smoke_queries WHERE hash(request_id)%{batches}={batch}')
            copy_parquet(con,sql,parts/f'batch_{batch}.parquet')
        files=','.join(literal((parts/f'batch_{batch}.parquet').resolve().as_posix()) for batch in range(batches))
        copy_parquet(con,f'SELECT * FROM read_parquet([{files}])',output/'dummy_candidates.parquet')
        view(con,'smoke_candidates',output/'dummy_candidates.parquet')
        copy_parquet(con,'SELECT * FROM smoke_candidates WHERE rank<=10 OR rank IS NULL',output/'dummy_final.parquet')
    return evaluate(context_path,candidates=output/'dummy_candidates.parquet',final=output/'dummy_final.parquet',
      output=output/'evaluation',experiment_id=f'smoke_{ctx.fold}_{ctx.policy}',
      model_config={'kind':'synthetic ID-ordered eligible lists','max_items':max_candidates,'shortlist_per_pool':max_candidates+1},
      notes='PIPELINE SMOKE ONLY. No trained model, not a baseline metric. Oracle sanity check runs privately in evaluator.')
