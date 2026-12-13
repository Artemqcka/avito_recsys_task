"""Task06 candidate feature artifacts. No ranker fitting; no labels in features."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from baseline.candidate_features import export as export_baseline_features
from validation import FoldContext
from validation.io import Recorder,copy_parquet,digest,file_hash,parquet,view,write_json
from ranker.features import FEATURES as BASE_FEATURES,fit_item_features,transform_sql
from .catalog import Catalog
from .checkpoint import load
from .common import checkpoint_guard,config
from .torch_data import SequenceData
from .train import torch_statistics
from .search import encode_queries

EXTRA=['e04_rank','e07_rank','e07_score','e07_best_edge_score','e07_support_sum','e07_seed_count','e07_available',
  'neural_rank','neural_native_score','neural_raw_similarity','neural_candidate_similarity','neural_item_oov','neural_available',
  'neural_checkpoint_age_hours','neural_history_length','neural_history_oov_fraction']


def build_pool(ctx,base,e07,neural,scope,out,c):
    """Pure query-local fixed quotas: E04 100 + E07 50 + neural 150, dedup."""
    out=Path(out);(out/'parts').mkdir(parents=True,exist_ok=True)
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        con.register('scope_ids',pd.DataFrame({'request_id':list(scope)}))
        con.execute('CREATE TEMP TABLE selected_queries AS SELECT q.* FROM queries q SEMI JOIN scope_ids s USING(request_id)')
        for b in range(32):
            con.execute(f'CREATE OR REPLACE TEMP VIEW queries AS SELECT * FROM selected_queries WHERE hash(user_id)%32={b}')
            view(con,'old',Path(base['output'])/f'parts/bucket_{b}.parquet')
            view(con,'multi',Path(e07['root'])/f'parts/bucket_{b}.parquet')
            view(con,'neural',neural['bucket_paths'][b] if 'bucket_paths' in neural else neural['path'])
            sql='''WITH stacked AS(
              SELECT b.request_id,b.item_id,b.rank source_rank,0 priority FROM old b SEMI JOIN queries q USING(request_id) WHERE b.item_id IS NOT NULL
              UNION ALL SELECT s.request_id,s.item_id,s.rank,1 FROM multi s SEMI JOIN queries q USING(request_id) WHERE s.rank<=50
              UNION ALL SELECT s.request_id,s.item_id,s.rank,2 FROM neural s SEMI JOIN queries q USING(request_id) WHERE s.rank<=150),
              unique_items AS(SELECT * FROM stacked QUALIFY row_number() OVER(PARTITION BY request_id,item_id ORDER BY priority,source_rank)=1),
              ranked AS(SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id ORDER BY priority,source_rank,item_id) rank FROM unique_items)
              SELECT q.request_id,r.item_id,r.rank FROM queries q LEFT JOIN ranked r USING(request_id)'''
            copy_parquet(con,sql,out/f'parts/bucket_{b}.parquet')
    key=digest({'snapshot':ctx.fingerprint,'base':base.get('retrieval_key',base.get('model_key')),'e07':e07['key'],'neural':neural['key'],'scope':sorted(scope),'quotas':[100,50,150]})
    write_json(out/'complete.json',{'key':key,'label_free_scores':True,'scope_is_supervised_query_membership':True,'max_candidates':300})
    return key


def export(root,base,entry,e07,neural,checkpoint):
    root=Path(root);c=config(root);ctx=FoldContext.load(entry['context']);checkpoint=Path(checkpoint)
    metadata=json.loads((checkpoint/'checkpoint.json').read_text());checkpoint_guard(metadata,ctx.cutoff_us)
    if e07['cutoff_us']!=ctx.cutoff_us or neural['cutoff_us']!=ctx.cutoff_us or entry['statistics']['cutoff_us']!=ctx.cutoff_us:
        raise ValueError('Cross-cutoff candidate/statistic feature reuse')
    if neural['checkpoint_content_sha256']!=file_hash(checkpoint/'checkpoint.json'):
        raise ValueError('Native neural scores and candidate scorer use different checkpoints')
    queries=pd.read_parquet(Path(entry['sequence']['root'])/'queries.parquet');scope=queries.request_id.tolist()
    key=digest({'context':ctx.fingerprint,'checkpoint':file_hash(checkpoint/'checkpoint.json'),'scope':entry['sequence']['key'],
      'e07':e07['key'],'neural':neural['key'],'base':base.get('retrieval_key',base.get('model_key')),
      'producer_code':file_hash(__file__),'base_feature_code':file_hash(root/'src/ranker/features.py')})
    out=root/'data/neural_ranker_features'/key[:16];out.mkdir(parents=True,exist_ok=True)
    marker=out/'manifest.json'
    if marker.exists():return json.loads(marker.read_text())
    start=time.perf_counter();rec=Recorder(root/f'reports/neural_retrieval/{ctx.fold}_ranker_features_log.json')
    pool_key=build_pool(ctx,base,e07,neural,scope,out/'pool',c)
    bc=json.loads((root/'configs/baseline.json').read_text())
    export_baseline_features(ctx,bc,base['natives'],out/'pool',out/'base_features',rec)
    item=fit_item_features(ctx,root/'data/ranker_features'/ctx.fingerprint[:16]/'items',rec,c['memory'],c['threads'])
    catalog=Catalog(metadata['catalog']);known=np.load(metadata['known_path'])
    model,_=load(checkpoint);model.eval();model.item.bind(torch.as_tensor(np.array(catalog.meta,copy=True),device='cuda'),torch.as_tensor(known,device='cuda'))
    statistics=torch_statistics(entry['statistics']);data=SequenceData(entry)
    query_vectors=encode_queries(model,data,statistics)
    request_index={q:i for i,q in enumerate(queries.request_id)}
    history_items=data.arrays['items'];valid=history_items>0
    history_length=valid.sum(1);history_oov=(((history_items==1)|(~known[history_items]))&valid).sum(1)/history_length.clip(1)
    (out/'similarities').mkdir(exist_ok=True);(out/'features').mkdir(exist_ok=True)
    age=(ctx.cutoff_us-max(metadata['max_training_label_end_us'],metadata['selection_label_end_us']))/3_600_000_000
    total=0
    with ctx.open(memory=c['memory'],threads=c['threads']) as con:
        for b in range(32):
            path=out/'pool'/f'parts/bucket_{b}.parquet'
            pool=pd.read_parquet(path);pool=pool[pool.item_id.notna()].copy()
            ids=catalog.rows(pool.item_id.to_numpy(np.int64));qi=np.array([request_index[q] for q in pool.request_id],np.int64)
            scores=np.empty(len(pool),np.float32)
            with torch.no_grad():
                for begin in range(0,len(pool),32768):
                    rows=torch.as_tensor(ids[begin:begin+32768],device='cuda',dtype=torch.long)
                    vectors=F.normalize(model.item(rows,statistics).half().float(),dim=-1)
                    qv=torch.as_tensor(query_vectors[qi[begin:begin+len(rows)]],device='cuda')
                    scores[begin:begin+len(rows)]=(vectors*qv).sum(1).cpu().numpy()
            similarity=pool[['request_id','item_id']].copy();similarity['neural_candidate_similarity']=scores
            similarity['neural_item_oov']=(~known[ids]).astype(np.float32)
            similarity['neural_history_length']=history_length[qi].astype(np.float32)
            similarity['neural_history_oov_fraction']=history_oov[qi].astype(np.float32)
            similarity.to_parquet(out/'similarities'/f'bucket_{b}.parquet',index=False)
            view(con,'base',out/'base_features'/f'bucket_{b}.parquet')
            sql=transform_sql(con,ctx,base['features'],item,Path(base['features'])/f'ui/bucket_{b}.parquet')
            con.execute(f'CREATE OR REPLACE TEMP VIEW enriched AS {sql}')
            view(con,'old',Path(base['output'])/f'parts/bucket_{b}.parquet')
            view(con,'e07',Path(e07['root'])/f'parts/bucket_{b}.parquet')
            view(con,'nn',neural['bucket_paths'][b] if 'bucket_paths' in neural else neural['path']);view(con,'similarity',out/'similarities'/f'bucket_{b}.parquet')
            extra='''o.rank e04_rank,m.rank e07_rank,m.score e07_score,m.best_edge_score e07_best_edge_score,
              m.support_sum e07_support_sum,m.seed_count e07_seed_count,(m.item_id IS NOT NULL)::INT e07_available,
              n.rank neural_rank,n.score neural_native_score,n.raw_similarity neural_raw_similarity,
              s.neural_candidate_similarity,s.neural_item_oov,(n.item_id IS NOT NULL)::INT neural_available,
              '''+str(age)+''' neural_checkpoint_age_hours,s.neural_history_length,s.neural_history_oov_fraction'''
            fields=','.join('f.'+name for name in BASE_FEATURES)
            joined=f'''SELECT f.request_id,f.item_id,f.user_id,{fields},{extra} FROM enriched f
              LEFT JOIN old o USING(request_id,item_id) LEFT JOIN e07 m USING(request_id,item_id)
              LEFT JOIN nn n USING(request_id,item_id) JOIN similarity s USING(request_id,item_id)'''
            numeric=','.join(f'{name}::FLOAT {name}' for name in BASE_FEATURES+EXTRA)
            rec.step(f'neural_ranker_features_{b}',lambda j=joined,p=out/f'features/bucket_{b}.parquet':copy_parquet(con,
              f'SELECT request_id,item_id,user_id,{numeric} FROM ({j}) ORDER BY request_id,item_id',p))
            total+=len(pool)
    result={'key':key,'root':str(out),'context':entry['context'],'cutoff_us':ctx.cutoff_us,'queries':len(scope),'candidate_rows':total,
      'pool_key':pool_key,'quotas':{'E04':100,'E07':50,'neural':150},'max_candidates':300,
      'scope':'all positive-label ranker-training queries, before filtering to retrieved-positive groups; no target injection',
      'feature_values_label_free':True,'scope_selected_only_using_training_labels':True,'development_labels_used':False,
      'checkpoint':str(checkpoint),'checkpoint_available_after_us':max(metadata['max_training_label_end_us'],metadata['selection_label_end_us']),
      'item_statistics_cutoff_us':entry['statistics']['cutoff_us'],'history_max_us':entry['statistics']['history_max_us'],
      'schema':{'version':'neural-candidates-v1','features':BASE_FEATURES+EXTRA,'dtype':'float32','missing':'absent native source scores/ranks are NaN, explicit flags 0'},
      'all_candidate_neural_similarities_computed':True,'source_manifests':{'e07':e07,'neural':neural},'seconds':time.perf_counter()-start}
    write_json(marker,result)
    return result
