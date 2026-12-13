from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from validation.io import DAY_US, Recorder, connect, copy_parquet, view
from validation.splits import build_fold, load_config, observed_catalog_sql, query_sql
from validation.context import FoldContext
from validation.eligibility import classification_sql
from validation.evaluate import evaluate
from validation.metrics import query_metrics
import pandas as pd


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'data')
        self.root=Path(self.tmp.name)
        self.con=connect('512MB',1,self.root/'tmp')
        self.t=0
        # Anchor -1; viewed item -2 remains eligible; -3 was messaged after
        # the anchor but before T. -4 and -5 are boundary future targets.
        self.rows=[
            (7,-1,'view',-100,1,10,2),
            (7,-2,'view',-90,1,99,2),
            (7,-1,'view',-80,1,10,2),
            (7,-3,'first_text_message',-50,1,10,2),
            (7,-1,'view',0,1,10,2),
            (7,-3,'first_text_message',1,1,10,2),
            (7,-4,'first_text_message',1,9,10,9),  # future metadata differs
            (7,-4,'first_text_message',1,9,10,9),
            (7,-5,'first_text_message',DAY_US,1,10,2),
            (7,-6,'first_text_message',DAY_US+1,1,10,2),
            (8,-2,'view',-100,1,99,2),
            (8,-1,'view',-100,1,10,2), # tie -> smaller signed ID -2
            (8,-3,'first_text_message',-90,1,10,2), # after anchor, before cutoff
            (8,-3,'first_text_message',10,1,10,2),
            (9,-7,'view',-100,1,10,None),
            (10,-1,'view',-DAY_US//4,1,10,2), # exactly left edge excluded
            (11,-1,'view',-1,1,10,2),
            (11,-8,'view',-2,2,10,2), # multiple queries per user
        ]
        self.catalog=[(-1,1,10,2),(-2,1,99,2),(-3,1,10,2),(-4,1,99,2),
                      (-5,1,10,2),(-6,1,10,2),(-7,1,10,None),(-8,2,10,2),(-9,1,10,3)]
        self.write_inputs()

    def write_inputs(self):
        self.con.register('rows_frame',pd.DataFrame(self.rows,columns=['user_id','item_id','event_type','event_time_offset_us','microcat_id','location_id','region_id']))
        copy_parquet(self.con,'SELECT user_id::INT user_id,item_id::INT item_id,event_type,event_time_offset_us::BIGINT event_time_offset_us,microcat_id::INT microcat_id,location_id::INT location_id,region_id::INT region_id FROM rows_frame',self.root/'history.parquet')
        self.con.register('catalog_frame',pd.DataFrame(self.catalog,columns=['item_id','microcat_id','location_id','region_id']))
        copy_parquet(self.con,'SELECT item_id::INT item_id,microcat_id::INT microcat_id,location_id::INT location_id,region_id::INT region_id FROM catalog_frame',self.root/'catalog.parquet')

    def build(self,name='fixture',policies=None):
        c=load_config(ROOT/'configs/validation.json')
        c.update(history=str(self.root/'history.parquet'),catalog=str(self.root/'catalog.parquet'),
                 memory_limit='512MB',threads=1,catalog_policies=policies or ['current','observed'])
        result=build_fold(c,name,0,self.root/'cache','fixture-key',Recorder(self.root/'log.json'))
        self.manifest=result['policies']['current']
        self.ctx=FoldContext.load(self.manifest['context'],allow_holdout=name=='holdout')
        return result

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def test_boundaries_labels_and_queries(self):
        result=self.build()
        observed=FoldContext.load(result['policies']['observed']['context'])
        self.assertNotEqual(self.ctx.fingerprint,observed.fingerprint)
        self.assertNotEqual(self.ctx.artifact_key({'model':'x'}),observed.artifact_key({'model':'x'}))
        with self.ctx.open(memory='512MB',threads=1) as con:
            q=con.execute('SELECT * FROM queries ORDER BY user_id,microcat_id').fetchdf()
            self.assertEqual(len(q),4)
            self.assertEqual(int(q[q.user_id==8].anchor_item_id.iloc[0]),-2)
            self.assertFalse(q.user_id.isin([9,10]).any())
            self.assertEqual(con.execute('SELECT max(event_time_offset_us) FROM history').fetchone()[0],0)
            view(con,'labels',self.manifest['labels'])
            self.assertEqual(set(con.execute('SELECT target_item_id FROM labels').fetchnumpy()['target_item_id']),{-4,-5})
            self.assertEqual(result['policies']['current']['statistics']['event_metadata_sensitivity']['event_rule_drops'],1)
            self.assertEqual(con.execute('SELECT count(*) FROM exclusions WHERE item_id=-3 AND user_id=7').fetchone()[0],1)

    def test_shared_eligibility(self):
        self.build()
        with self.ctx.open(memory='512MB') as con:
            req=con.execute('SELECT request_id FROM queries WHERE user_id=7').fetchall()[0][0]
            pairs=pd.DataFrame({'request_id':[req]*8,'item_id':[-1,-2,-3,-4,-7,-8,-9,-100]})
            con.register('pairs',pairs)
            reasons=dict(con.execute(classification_sql()).fetchdf()[['item_id','eligibility_reason']].itertuples(index=False,name=None))
            self.assertEqual(reasons[-1],'anchor'); self.assertEqual(reasons[-2],'eligible')
            self.assertEqual(reasons[-3],'prior_message'); self.assertEqual(reasons[-4],'eligible')
            self.assertEqual(reasons[-7],'unknown_metadata'); self.assertEqual(reasons[-8],'wrong_microcat')
            self.assertEqual(reasons[-9],'wrong_region'); self.assertEqual(reasons[-100],'outside_universe')
            req8=con.execute('SELECT request_id FROM queries WHERE user_id=8').fetchall()[0][0]
            con.register('after_anchor',pd.DataFrame({'request_id':[req8],'item_id':[-3]}))
            self.assertEqual(con.execute(classification_sql('after_anchor')).fetchall()[0][-1],'prior_message')

    def test_future_changes_do_not_change_model_inputs(self):
        self.build('before')
        def contents(ctx):
            with ctx.open(memory='512MB') as con:
                return {n:con.execute(f'SELECT * FROM {n} ORDER BY ALL').fetchall() for n in ['history','queries','exclusions','query_features']}
        before=contents(self.ctx)
        before_targets=set(pd.read_parquet(self.manifest['labels']).target_item_id)
        observed=self.root/'cache/before/shared/observed_catalog.parquet'
        old=self.con.execute(f"SELECT * FROM read_parquet('{observed.as_posix()}') ORDER BY ALL").fetchall()
        self.rows.append((999,-999,'view',1000,8,8,8))
        self.rows.append((7,-2,'first_text_message',100,1,99,2))
        self.write_inputs(); self.build('after')
        self.assertEqual(before,contents(self.ctx))
        after_targets=set(pd.read_parquet(self.manifest['labels']).target_item_id)
        self.assertNotIn(-2,before_targets)
        self.assertIn(-2,after_targets)
        new=self.con.execute(f"SELECT * FROM read_parquet('{(self.root/'cache/after/shared/observed_catalog.parquet').as_posix()}') ORDER BY ALL").fetchall()
        self.assertEqual(old,new)

    def test_observed_latest_null_metadata(self):
        self.rows.extend([(15,-2,'view',-2,1,10,2),(15,-2,'favorite',-1,1,10,None)])
        self.write_inputs()
        self.con.execute(f"CREATE VIEW history AS SELECT * FROM read_parquet('{(self.root/'history.parquet').as_posix()}') WHERE event_time_offset_us<=0")
        result=self.con.execute(observed_catalog_sql()).fetchdf()
        self.assertTrue(pd.isna(result[result.item_id==-2].region_id.iloc[0]))

    def test_context_has_no_labels_and_holdout_guard(self):
        self.build('holdout')
        # builder is internal; public builder/loader/evaluator enforce the gate.
        with self.assertRaises(PermissionError):
            FoldContext.load(self.manifest['context'])
        with self.assertRaises(PermissionError):
            evaluate(self.manifest['context'],candidates='not_opened.parquet',output=self.root/'locked')
        with self.ctx.open(memory='512MB') as con:
            self.assertNotIn('labels',{r[0] for r in con.execute('SHOW TABLES').fetchall()})

    def predictions(self, *, only_positive=False):
        with self.ctx.open(memory='512MB') as con:
            queries=con.execute('SELECT request_id,user_id,microcat_id FROM queries ORDER BY request_id').fetchdf()
        rows=[]
        for q in queries.itertuples(index=False):
            if only_positive and q.user_id!=7:
                continue
            ids=[-4,-2,-5] if q.user_id==7 else ([-4] if q.microcat_id==1 else [])
            rows.extend([(q.request_id,item,rank) for rank,item in enumerate(ids,1)] or [(q.request_id,None,None)])
        return pd.DataFrame(rows,columns=['request_id','item_id','rank']).astype({'item_id':'Int64','rank':'Int64'})

    def score(self,frame,**kwargs):
        path=self.root/'pred.parquet';frame.to_parquet(path,index=False)
        return evaluate(self.manifest['context'],candidates=path,final=path,output=self.root/('eval'+str(len(list(self.root.glob('eval*'))))),**kwargs)

    def test_evaluator_matches_independent_reference(self):
        self.build(policies=['current'])
        result=self.score(self.predictions())
        expected=query_metrics({-4,-5},[-4,-2,-5],[-4,-2,-5])
        self.assertAlmostEqual(result['summary']['ndcg10_positive_macro'],expected['ndcg10'])
        self.assertAlmostEqual(result['summary']['ndcg10_all_zero_macro'],expected['ndcg10']/4)
        self.assertEqual(result['summary']['recall100_positive_macro'],1)
        self.assertEqual(result['summary']['positive_queries'],1)
        self.assertEqual(result['summary']['empty_queries'],3)
        self.assertEqual(result['summary']['candidate_oracle_ndcg10_positive_macro'],1)

    def test_prediction_missing_strict_and_diagnostic(self):
        self.build(policies=['current'])
        frame=self.predictions(only_positive=True)
        with self.assertRaisesRegex(ValueError,'Missing requests'):
            self.score(frame)
        result=self.score(frame,diagnostic_missing=True)
        self.assertEqual(result['inputs']['final']['missing_requests'],3)
        self.assertEqual(result['summary']['queries'],4)

    def test_prediction_duplicates_extra_invalid_and_ranks(self):
        self.build(policies=['current']);frame=self.predictions()
        for kind in ['duplicate','extra','invalid','rank']:
            with self.subTest(kind=kind):
                f=frame.copy()
                if kind=='duplicate':
                    f=pd.concat([f,f.iloc[[0]]],ignore_index=True)
                elif kind=='extra':
                    f.loc[0,'request_id']='unknown'
                elif kind=='invalid':
                    f.loc[0,'item_id']=-100
                else:
                    f.loc[0,'rank']=99
                with self.assertRaises(ValueError):
                    self.score(f)

    def test_malformed_scores_markers_and_score_order(self):
        self.build(policies=['current']);frame=self.predictions()
        f=frame.copy();f['score']='bad'
        with self.assertRaisesRegex(ValueError,'Malformed'):
            self.score(f)
        f=frame.copy();f['score']=f['rank'].astype(float)
        with self.assertRaisesRegex(ValueError,'Score order'):
            self.score(f)
        empty=frame[frame['item_id'].isna()]
        with self.assertRaisesRegex(ValueError,'marker'):
            self.score(pd.concat([frame,empty],ignore_index=True))

    def test_candidate_set_bounds_final(self):
        self.build(policies=['current']);frame=self.predictions()
        candidates=frame.copy();candidates.loc[candidates['item_id']==-5,'item_id']=-6
        c=self.root/'c.parquet';f=self.root/'f.parquet'
        candidates.to_parquet(c,index=False);frame.to_parquet(f,index=False)
        with self.assertRaisesRegex(ValueError,'outside the actual'):
            evaluate(self.manifest['context'],candidates=c,final=f,output=self.root/'out')

    def test_recall100_is_independent_of_final_top10(self):
        self.catalog.extend([(i,1,10,2) for i in range(-29,-19)])
        self.write_inputs();self.build(policies=['current'])
        frame=self.predictions()
        req=frame.loc[frame.item_id==-5,'request_id'].iloc[0]
        rest=frame[frame.request_id!=req]
        rows=[(req,item,rank) for rank,item in enumerate(list(range(-29,-19))+[-4,-5],1)]
        candidates=pd.concat([rest,pd.DataFrame(rows,columns=frame.columns)]).astype({'item_id':'Int64','rank':'Int64'})
        final=candidates[(candidates['rank']<=10)|candidates['rank'].isna()]
        c=self.root/'c.parquet';f=self.root/'f.parquet'
        candidates.to_parquet(c,index=False);final.to_parquet(f,index=False)
        result=evaluate(self.manifest['context'],candidates=c,final=f,output=self.root/'out')
        self.assertEqual(result['summary']['recall100_positive_macro'],1)
        self.assertEqual(result['summary']['recall10_positive_macro'],0)
        self.assertEqual(result['summary']['ndcg10_positive_macro'],0)
        self.assertEqual(result['summary']['candidate_oracle_ndcg10_positive_macro'],1)

    def test_no_positive_labels(self):
        self.rows=[r for r in self.rows if not(r[2]=='first_text_message' and r[3]>0)]
        self.write_inputs();self.build(policies=['current'])
        result=self.score(self.predictions())
        self.assertEqual(result['summary']['positive_queries'],0)
        self.assertTrue(pd.isna(result['summary']['ndcg10_positive_macro']))
        self.assertEqual(result['summary']['ndcg10_all_zero_macro'],0)

    def test_sources_deduplicate_union(self):
        self.build(policies=['current']);frame=self.predictions()
        with self.ctx.open(memory='512MB') as con:
            req=con.execute('SELECT request_id FROM queries WHERE user_id=7').fetchall()[0][0]
        sources=pd.DataFrame([(req,-4,1,'a'),(req,-2,2,'a'),(req,-4,1,'b'),(req,-5,2,'b')],columns=['request_id','item_id','rank','source'])
        path=self.root/'sources.parquet';sources.to_parquet(path,index=False)
        result=self.score(frame,sources=path)
        self.assertEqual(result['sources']['union']['union_top100_recall_positive_macro'],1)
        self.assertEqual([r['incremental_unique_target_query_pairs'] for r in result['sources']['per_source']],[1,1])

    def test_smoke_batching_and_completed_run_guard(self):
        from validation.smoke import smoke
        self.build(policies=['current'])
        output=self.root/'smoke'
        result=smoke(self.manifest['context'],output,max_candidates=100)
        self.assertEqual(result['summary']['queries'],4)
        with self.assertRaises(FileExistsError):
            smoke(self.manifest['context'],output,max_candidates=3)

    def test_determinism_and_fold_cache_isolation(self):
        a=self.build('first',policies=['current'])
        old_fingerprint=self.ctx.fingerprint
        with self.ctx.open(memory='512MB') as con:
            original=con.execute('SELECT * FROM queries ORDER BY ALL').fetchall()
        b=self.build('second',policies=['current'])
        with self.ctx.open(memory='512MB') as con:
            self.assertEqual(original,con.execute('SELECT * FROM queries ORDER BY ALL').fetchall())
        self.assertNotEqual(a['policies']['current']['context'],b['policies']['current']['context'])
        self.assertNotEqual(old_fingerprint,self.ctx.fingerprint)
        self.assertEqual(a['policies']['current']['statistics'],b['policies']['current']['statistics'])

    def test_same_directory_cache_does_not_cross_cutoffs(self):
        self.build('same',policies=['current'])
        c=load_config(ROOT/'configs/validation.json')
        c.update(history=str(self.root/'history.parquet'),catalog=str(self.root/'catalog.parquet'),
                 memory_limit='512MB',threads=1,catalog_policies=['current'])
        result=build_fold(c,'same',-10,self.root/'cache','different-key',Recorder(self.root/'new_log.json'))
        self.assertEqual(result['cutoff_us'],-10)
        self.assertEqual(result['cache_key'],'different-key')
        ctx=FoldContext.load(result['policies']['current']['context'])
        with ctx.open(memory='512MB') as con:
            self.assertLessEqual(con.execute('SELECT max(event_time_offset_us) FROM history').fetchall()[0][0],-10)


class ReferenceMetrics(unittest.TestCase):
    def test_known_ndcg_perfect_no_hits_and_recall(self):
        import math
        x=query_metrics({1,2},[1,99,2],[1])
        self.assertAlmostEqual(x['ndcg10'],(1+1/math.log2(4))/(1+1/math.log2(3)))
        self.assertEqual(x['recall100'],.5)
        self.assertEqual(query_metrics({1,2},[1,2],[1,2])['ndcg10'],1)
        self.assertEqual(query_metrics({1},[2],[2])['ndcg10'],0)
        self.assertEqual(query_metrics({1},[],[])['recall100'],0)
        self.assertIsNone(query_metrics(set(),[1],[1])['ndcg10'])

    def test_oracle_upper_bound_for_every_permutation(self):
        import itertools
        for ranking in itertools.permutations([1,2,99]):
            x=query_metrics({1,2,3},ranking,[1,2,99])
            self.assertLessEqual(x['ndcg10'],x['candidate_oracle_ndcg10']+1e-12)

    def test_public_build_holdout_guard(self):
        from validation.splits import build
        with self.assertRaises(PermissionError):
            build(load_config(ROOT/'configs/validation.json'),['holdout'])


if __name__=='__main__':
    unittest.main()
