"""Exact query-local dev metrics; labels scope computation, never feature values."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from validation import FoldContext
from validation.io import parquet,write_json,copy_parquet,digest,connect
from validation.evaluate import load_predictions
from validation.metrics import IDCG,DISCOUNTS
from retrieval.catalog import Catalog
from retrieval.common import config,checkpoint_guard
from retrieval.sequences import build as build_sequences
from retrieval.ranker_features import export
from ranker.predict import ranked_frame


def prepare(root):
    root=Path(root);out=root/'reports/final';out.mkdir(exist_ok=True)
    bases=[e for e in json.loads((root/'reports/baseline/results.json').read_text()) if e['experiment']=='E04_hybrid']
    data=json.loads((root/'reports/neural_retrieval/development_data.json').read_text());sources=json.loads((root/'reports/neural_retrieval/causal_sources_mod1.json').read_text())
    multi=json.loads((root/'reports/neural_retrieval/multi_anchor.json').read_text());selected=json.loads((root/'reports/neural_retrieval/selection.json').read_text())
    checkpoint=selected['selected_neural_checkpoint'];meta=json.loads((Path(checkpoint)/'checkpoint.json').read_text());catalog=Catalog(meta['catalog']);results=[]
    for base in bases:
        ctx=FoldContext.load(base['context']);entry=next(e for e in data if e['fold']==ctx.fold).copy();checkpoint_guard(meta,ctx.cutoff_us)
        labels=pd.read_parquet(ctx.model_dir.parent/'private/labels.parquet');scope=sorted(labels.request_id.unique())
        entry['sequence']=build_sequences(ctx,root,catalog,config(root),scope)
        nn=next(s for s in sources if s['fold']==ctx.fold).copy();folder=root/'data/final_dev_native'/ctx.fold;folder.mkdir(parents=True,exist_ok=True)
        path=folder/'neural.parquet'
        if not path.exists():
            with ctx.open(memory='900MB',threads=1) as con:
                con.register('scope',pd.DataFrame({'request_id':scope}));copy_parquet(con,f'SELECT s.* FROM {parquet(nn["path"])} s SEMI JOIN scope q USING(request_id)',path)
        nn.update(path=str(path),root=str(folder),key=digest({'parent':nn['key'],'metric_scope':scope}))
        result=export(root,base,entry,next(s for s in multi if s['fold']==ctx.fold),nn,checkpoint)
        result['metric_scope']='ALL positive dev queries; complete candidate groups. Labels select only evaluation work, not features/scores. Original zero-label queries retained in metric denominator.'
        results.append(result);write_json(out/'development_features.json',results);print('DEV FEATURES READY',ctx.fold,flush=True)
    return results


def evaluate(root):
    root=Path(root);report=root/'reports/final';manifest=json.loads((report/'hybrid_model.json').read_text());model=CatBoostRanker();model.load_model(str(Path(manifest['model_dir'])/'model.cbm'))
    assert model.feature_names_==manifest['features'];entries=json.loads((report/'development_features.json').read_text());results=[]
    for entry in entries:
        start=time.perf_counter();ctx=FoldContext.load(entry['context']);assert manifest['max_label_end_us']<ctx.cutoff_us
        assert entry['schema']==manifest['schema'];frames=[]
        for path in sorted((Path(entry['root'])/'features').glob('*.parquet')):
            f=pd.read_parquet(path);scores=model.predict(f[manifest['features']].to_numpy(np.float32),thread_count=3)
            ranked=ranked_frame(f,scores);frames.append(ranked[ranked['rank']<=10])
        pred=pd.concat(frames,ignore_index=True);folder=root/'data/final_dev_predictions'/ctx.fold;folder.mkdir(parents=True,exist_ok=True);pred.to_parquet(folder/'final.parquet',index=False)
        labels=pd.read_parquet(ctx.model_dir.parent/'private/labels.parquet');lc=labels.groupby('request_id').size();queries=pd.read_parquet(ctx.model_dir/'queries.parquet');nq=len(queries)
        with ctx.open(memory='900MB',threads=1) as con:
            con.register('positive_scope',pd.DataFrame({'request_id':list(lc.index)}));con.execute('CREATE TEMP TABLE metric_queries AS SELECT q.* FROM queries q SEMI JOIN positive_scope s USING(request_id)')
            con.execute('CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM metric_queries')
            copy_parquet(con,f'SELECT q.request_id,p.item_id,p.rank,p.score FROM queries q LEFT JOIN {parquet(folder/"final.parquet")} p USING(request_id)',folder/'validated.parquet')
            check=load_predictions(con,folder/'validated.parquet','ranked',10);assert check['missing_requests']==0
        hit=pred.merge(labels,left_on=['request_id','item_id'],right_on=['request_id','target_item_id'],validate='one_to_one')
        hit['gain']=np.asarray(DISCOUNTS)[hit['rank'].to_numpy(int)-1]
        dcg=hit.groupby('request_id').gain.sum().reindex(lc.index,fill_value=0);ndcg=dcg/np.asarray(IDCG)[np.minimum(10,lc)]
        recall=hit.groupby('request_id').size().reindex(lc.index,fill_value=0)/lc
        per=pd.DataFrame({'request_id':lc.index,'ndcg10':ndcg.to_numpy(),'recall10':recall.to_numpy()});per.to_parquet(folder/'per_query.parquet',index=False)
        result={'fold':ctx.fold,'ndcg10_positive_macro':float(ndcg.mean()),'ndcg10_all_zero_macro':float(ndcg.sum()/nq),
          'recall10_positive_macro':float(recall.mean()),'queries':nq,'positive_queries':len(lc),'eligibility':check,
          'scope':'Exact metrics on every positive query using complete label-blind candidate groups; all original zero-label queries in all-zero denominator. No approximation/sample.',
          'feature_artifact':entry['root'],'predictions':str(folder),'seconds':time.perf_counter()-start}
        results.append(result);write_json(report/'hybrid_development_metrics.json',results);print(json.dumps(result),flush=True)
    old=json.loads((root/'reports/ranker/results.json').read_text());improved=all(r['ndcg10_positive_macro']>next(o['metrics']['ndcg10_positive_macro'] for o in old if o['fold']==r['fold']) for r in results)
    selection={'model':'hybrid77' if improved else 'E04_E05','model_dir':manifest['model_dir'] if improved else str(root/'data/ranker_models/d96a9435ee7d5d3a'),
      'development_metrics':results,'used_holdout_for_selection':False,'frozen_before_holdout':True,'selection_rule':'Must improve actual positive-query NDCG on both dev folds and pass eligibility/provenance checks',
      'expanded_ranker_control':'Not trained: submission contingency priority; retrieval-only same-budget control preserved from Task05'}
    write_json(report/'selection.json',selection);print('SELECTED',selection['model'],flush=True);return selection
