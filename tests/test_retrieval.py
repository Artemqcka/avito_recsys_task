import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd
import torch
import test_validation as validation_tests
from retrieval.catalog import Catalog
from retrieval.common import checkpoint_guard
from retrieval.models import MessageRetriever,contrastive_loss,mask_history
from retrieval.checkpoint import save,load
from retrieval.training_data import sample_negatives
from retrieval.sequences import encode_sequence,build as build_sequences
from retrieval.statistics import build as build_statistics
from retrieval.search import exact_context
from retrieval.ann import ContextSearch,normalize
from retrieval.online import unique_pool
from retrieval.evaluation import evaluate_source


def small_catalog(path,rows):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    ordered=sorted(rows);ids=np.array([r[0] for r in ordered],np.int64);np.save(path/'ids.npy',ids)
    columns=[[r[1] for r in ordered],[r[3] for r in ordered],[r[2] for r in ordered]]
    meta=np.ones((len(rows)+3,3),np.int32);meta[:3]=np.arange(3)[:,None]
    sizes=[]
    for j,(name,values) in enumerate(zip(['microcat_id','region_id','location_id'],columns)):
        vocab=np.array(sorted({v for v in values if v is not None}),np.int64);np.save(path/f'{name}.npy',vocab);sizes.append(len(vocab)+3)
        for i,value in enumerate(values):meta[i+3,j]=1 if value is None else int(np.searchsorted(vocab,value))+3
    np.save(path/'meta.npy',meta)
    catalog=Catalog({'root':str(path),'key':'small-catalog','items':len(ids),'vocabulary_size':len(ids)+3,'metadata_sizes':sizes})
    for name in ['ids','meta']:
        mapped=getattr(catalog,name);setattr(catalog,name,np.array(mapped));mapped._mmap.close()
    return catalog


def tiny(encoder='pooling'):
    c=dict(dimension=8,item_id_dimension=4,id_dropout=0.,sequence_length=5,attention_heads=2,
      transformer_layers=2,dropout=0.)
    torch.manual_seed(2027);model=MessageRetriever(15,[8,8,8],c,encoder)
    meta=torch.full((15,3),3,dtype=torch.int32);meta[:3]=torch.arange(3)[:,None]
    known=torch.ones(15,dtype=torch.bool);model.item.bind(meta,known);model.eval()
    statistics=torch.zeros((15,6),dtype=torch.float16);statistics[3:,5]=1
    batch={'items':torch.tensor([[3,4,5,0,0],[4,6,7,8,0]]),'types':torch.tensor([[1,2,1,0,0],[1,1,2,1,0]]),
      'age':torch.tensor([[2,1,1,0,0],[3,2,1,1,0]]),'recency':torch.ones((2,5)),
      'anchor':torch.tensor([[1,0,0,0,0],[1,0,0,0,0]]),'context':torch.tensor([[1,1,1,0,0],[1,1,1,1,0]]),
      'location':torch.tensor([[3,3,3,0,0],[3,3,3,3,0]]),'anchor_rows':torch.tensor([3,4]),'query_context':torch.full((2,3),3)}
    return model,statistics,batch,meta,known


class RetrievalContracts(unittest.TestCase):
    def test_chronological_checkpoint_guard(self):
        m={'max_training_label_end_us':-200,'selection_label_end_us':-100,'vocabulary_behavior_cutoff_us':-200}
        checkpoint_guard(m,-100)
        with self.assertRaises(ValueError):checkpoint_guard(m,-101)
        with self.assertRaises(ValueError):checkpoint_guard(dict(m,used_development_labels=True),0)

    def test_negative_sampling_eligibility_and_determinism(self):
        pool=np.arange(3,10);hard=np.array([4,5,6]);excluded={4,5,7}
        a=sample_negatives(pool,hard,excluded,64,np.random.default_rng(2027))
        b=sample_negatives(pool,hard,excluded,64,np.random.default_rng(2027))
        np.testing.assert_array_equal(a,b)
        valid=a[a>0];self.assertEqual(len(valid),len(set(valid)));self.assertFalse(set(valid)&excluded)
        self.assertLessEqual(set(valid),set(pool));self.assertEqual(set(valid),{3,6,8,9})

    def test_loss_masks_all_positive_and_duplicate_negatives(self):
        model,stats,batch,_,_=tiny();q=model.encode(batch,stats)
        pos=torch.tensor([[3,5,0],[4,8,0]])
        neg=torch.tensor([[6,7,0],[3,9,0]])
        reference=contrastive_loss(q,pos,neg,model,stats,.15)
        false=neg.clone();false[:,-1]=pos[:,0]
        duplicate=neg.clone();duplicate[:,-1]=neg[:,0]
        self.assertAlmostEqual(float(reference),float(contrastive_loss(q,pos,false,model,stats,.15)),places=6)
        self.assertAlmostEqual(float(reference),float(contrastive_loss(q,pos,duplicate,model,stats,.15)),places=6)

    def test_query_label_isolation_padding_and_batch_parity(self):
        for encoder in ['pooling','causal','bidirectional']:
            model,stats,batch,_,_=tiny(encoder)
            with torch.no_grad():
                expected=model.encode(batch,stats)
                extra=dict(batch,positives=torch.tensor([[9],[10]]),labels=torch.tensor([1,0]),user_id=torch.tensor([123,456]))
                changed=model.encode(extra,stats)
                np.testing.assert_allclose(expected,changed,rtol=0,atol=0)
                single=torch.cat([model.encode({k:v[i:i+1] for k,v in batch.items()},stats) for i in range(2)])
                np.testing.assert_allclose(expected,single,rtol=1e-5,atol=2e-6)
                modified={k:v.clone() for k,v in batch.items()}
                pad=modified['items']==0;modified['age'][pad]=63;modified['types'][pad]=3
                np.testing.assert_allclose(expected,model.encode(modified,stats),rtol=1e-5,atol=2e-6)

    def test_causal_mask_blocks_later_prefix_tokens(self):
        model,stats,batch,_,_=tiny('causal')
        with torch.no_grad():
            _,before=model.encode(batch,stats,True)
            changed={k:v.clone() for k,v in batch.items()};changed['items'][:,2]=12
            _,after=model.encode(changed,stats,True)
        np.testing.assert_allclose(before[:,0],after[:,0],atol=2e-6)
        self.assertGreater(float((before[:,2]-after[:,2]).abs().max()),1e-4)

    def test_mask_removes_identity_and_preserves_anchor(self):
        _,_,batch,_,_=tiny('bidirectional')
        masked,target,position,mask=mask_history(batch,.15)
        self.assertFalse(bool(((batch['items']==batch['anchor_rows'][:,None])&mask).any()))
        self.assertTrue(bool((masked['items'][mask]==2).all()));self.assertTrue(bool((masked['location'][mask]==2).all()))
        self.assertTrue(bool((masked['context'][mask]==0).all()))
        self.assertTrue(bool((target>=3).all()))
        for i,t in enumerate(target):self.assertFalse(bool((masked['items'][i]==t).any()))

    def test_checkpoint_reload(self):
        model,stats,batch,meta,known=tiny('causal')
        with tempfile.TemporaryDirectory() as directory:
            save(model,directory,{'encoder':'causal','catalog':{'vocabulary_size':15,'metadata_sizes':[8,8,8]},'config':model.c})
            loaded,_=load(directory,device='cpu',verify=True);loaded.item.bind(meta,known);loaded.eval()
            with torch.no_grad():np.testing.assert_array_equal(model.encode(batch,stats),loaded.encode(batch,stats))

    def test_exact_search_ties_exclusion_and_chunk_invariance(self):
        rows=np.array([3,4,5,6,7],np.int32);vectors=torch.tensor([[1.,0.]]*5);q=torch.tensor([[1.,0.]])
        c={'search_item_chunk':2,'score_decimals':6}
        ids,scores=exact_context(q,rows,vectors,[np.array([3,4])],3,15,c)
        np.testing.assert_array_equal(ids,[[5,6,7]])
        other,other_scores=exact_context(q,rows,vectors,[np.array([3,4])],3,15,dict(c,search_item_chunk=4))
        np.testing.assert_array_equal(ids,other);np.testing.assert_array_equal(scores,other_scores)
        empty,_=exact_context(q,rows,vectors,[rows],3,15,c);self.assertTrue((empty==0).all())

    def test_context_index_exact_refill_and_hnsw_agreement(self):
        import faiss
        faiss.omp_set_num_threads(1)
        rng=np.random.default_rng(2027);vectors=normalize(rng.normal(size=(100,8)));rows=np.arange(3,103,dtype=np.int32)
        c={'score_decimals':6};flat=ContextSearch(rows,vectors,c)
        index=faiss.IndexHNSWFlat(8,16,faiss.METRIC_INNER_PRODUCT);index.hnsw.efConstruction=80;index.hnsw.efSearch=128;index.add(vectors)
        indexed=ContextSearch(rows,None,c,index)
        for query in vectors[:5]:
            expected,_,_=flat.search(query,10,[3,4,5]);actual,_,_=indexed.search(query,10,[3,4,5])
            np.testing.assert_array_equal(expected,actual)
        identical=ContextSearch(np.arange(3,8,dtype=np.int32),np.array([[1.,0.]]*5),c)
        actual,_,_=identical.search(np.array([1.,0.]),3,[3,4,5,6]);np.testing.assert_array_equal(actual,[7])

    def test_fusion_preserves_base_and_never_injects(self):
        base=list(range(-100,0));multi=list(range(-25,25));neural=list(range(20,170))
        pool=unique_pool(base,multi,neural)
        self.assertEqual(len(pool),len(set(pool)));self.assertLessEqual(len(pool),300)
        self.assertTrue(set(base)<=set(pool));self.assertTrue(set(pool)<=set(base+multi[:50]+neural[:150]))
        self.assertEqual(pool,unique_pool(base,multi,neural))


class PrefixFeatures(unittest.TestCase):
    def test_arbitrary_k_metrics_and_empty_source_coverage(self):
        f=validation_tests.Fixture(methodName='test_shared_eligibility');f.setUp()
        try:
            f.build('dev_early',policies=['current']);root=f.root
            (root/'configs').mkdir();(root/'configs/neural_retrieval.json').write_text(json.dumps({'memory':'512MB','threads':1,'search_k':300,'fusion_new_quota':40,'seed':2027}))
            q=pd.read_parquet(f.ctx.model_dir/'queries.parquet');request=q.loc[q.user_id==7,'request_id'].iloc[0]
            base=[];source=[]
            for r in q.itertuples(index=False):
                base.extend([(r.request_id,-2,1)] if r.user_id==7 else [(r.request_id,None,None)])
                source.extend([(r.request_id,-4,1,2.),(r.request_id,-5,2,1.)] if r.user_id==7 else [(r.request_id,None,None,None)])
            base_dir=root/'base';native=root/'native/personal';base_dir.mkdir();native.mkdir(parents=True)
            pd.DataFrame(base,columns=['request_id','item_id','rank']).astype({'item_id':'Int64','rank':'Int64'}).to_parquet(base_dir/'candidates.parquet',index=False)
            pd.DataFrame([(request,-2,1)],columns=['request_id','item_id','rank']).to_parquet(native/'one.parquet',index=False)
            pred=root/'source.parquet';pd.DataFrame(source,columns=['request_id','item_id','rank','score']).astype({'item_id':'Int64','rank':'Int64'}).to_parquet(pred,index=False)
            label_dir=root/'reports/baseline/dev_early';label_dir.mkdir(parents=True)
            pd.DataFrame({'request_id':[request,request],'item_id':[-4,-5],'own_views':[0,0],'own_favorite':[0,0],
              'cold_global':[True,True],'target_view_users':[0,0]}).to_parquet(label_dir/'label_diagnostics.parquet',index=False)
            result=evaluate_source(root,{'key':'fixture_source','experiment':'fixture','context':str(f.ctx.model_dir/'context.json'),
              'path':str(pred),'root':str(root)}, {'model_key':'fixture_base','output':str(base_dir),'natives':str(root/'native')})
            by={m['pool']:m for m in result['metrics']}
            self.assertEqual(by['native300']['recall_positive_macro'],1.)
            self.assertEqual(by['native200']['oracle_ndcg10_positive_macro'],1.)
            self.assertEqual(by['native100']['recall_all_zero_macro'],.25)
            self.assertEqual(by['base100']['recall_positive_macro'],0.)
            self.assertEqual(result['source_coverage']['native_requests'],1)
        finally:f.tearDown()
    def test_signed_catalog_lookup_anchor_retention_and_special_ids(self):
        with tempfile.TemporaryDirectory() as path:
            cat=small_catalog(path,[(-10,1,10,2),(-2,1,10,2),(-1,1,10,2),(8,1,10,2)])
            np.testing.assert_array_equal(cat.rows([-10,-2,-1,8,999]),[3,4,5,6,1])
            q=SimpleNamespace(anchor_item_id=-1,anchor_view_offset_us=-10,event_location_id=10,cutoff_us=0)
            seq=encode_sequence([-10,-2,8],[1,2,1],[-3,-2,-1],[10,10,10],q,cat,3)
            self.assertEqual(seq['anchor'].sum(),1);self.assertIn(5,seq['items']);self.assertNotIn(0,seq['items'])
            with self.assertRaises(AssertionError):encode_sequence([8],[1],[1],[10],q,cat,3)

    def test_future_event_mutation_preserves_new_features(self):
        f=validation_tests.Fixture(methodName='test_shared_eligibility');f.setUp()
        try:
            cat=small_catalog(f.root/'neural_catalog',f.catalog);c={'memory':'512MB','threads':1,'sequence_length':5}
            f.build('neural_before',policies=['current'])
            s=build_sequences(f.ctx,f.root,cat,c);t=build_statistics(f.ctx,f.root,cat,c)
            before={name:np.load(Path(s['root'])/f'{name}.npy').copy() for name in ['items','types','age','anchor','query_context']}
            values=np.load(Path(t['root'])/'features.npy').copy()
            f.rows.extend([(7,-2,'favorite',100,1,99,2),(777,-5,'view',1,1,10,2)]);f.write_inputs();f.build('neural_after',policies=['current'])
            new=build_sequences(f.ctx,f.root,cat,c);stats=build_statistics(f.ctx,f.root,cat,c)
            for name,expected in before.items():np.testing.assert_array_equal(expected,np.load(Path(new['root'])/f'{name}.npy'))
            np.testing.assert_array_equal(values,np.load(Path(stats['root'])/'features.npy'))
        finally:f.tearDown()
