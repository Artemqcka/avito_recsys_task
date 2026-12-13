import json
from pathlib import Path
import unittest
import tempfile
import numpy as np
import pandas as pd
import test_baseline as baseline_tests
from ranker.features import FEATURES,FORBIDDEN,matrix,fit_item_features,transform_sql
from ranker.prepare import guard_training
from ranker.model import MessageRanker,validate_groups
from ranker.predict import ranked_frame
from ranker.data import load_training
from validation.io import view
from baseline.sources import generate_pop_history,generate_directional
from baseline.directional import build_index
from baseline.fusion import compose
from baseline.candidate_features import export


class RankerContracts(unittest.TestCase):
    def test_schema_float32_missing_and_label_isolation(self):
        frame=pd.DataFrame({c:[0.0,np.nan] for c in FEATURES})
        frame['request_id']=['q1','q2'];frame['item_id']=[-7,12];frame['label']=[0,1]
        before=matrix(frame);frame['item_id']=[999,888];frame['label']=[1,0]
        np.testing.assert_equal(before,matrix(frame));self.assertEqual(before.dtype,np.float32)
        self.assertFalse(set(FEATURES)&FORBIDDEN)
        with self.assertRaises(ValueError): matrix(frame.drop(columns=FEATURES[0]))
        with self.assertRaises(ValueError): matrix(frame,'unknown-version')
        bad=frame.copy();bad[FEATURES[0]]=np.inf
        with self.assertRaises(ValueError): matrix(bad)

    def test_temporal_boundaries_and_training_guard(self):
        guard_training(0,86_400_000_000,86_400_000_000)
        with self.assertRaises(ValueError):guard_training(0,86_400_000_000,86_400_000_000-1)
        with self.assertRaises(ValueError):guard_training(0,1,86_400_000_000)

    def test_group_contiguity_and_whole_groups(self):
        validate_groups([1,0,0,1],[0,0,1,1])
        with self.assertRaises(ValueError):validate_groups([1,0,1],[0,1,0])
        with self.assertRaises(ValueError):validate_groups([0,0],[0,0])
        with self.assertRaises(ValueError):validate_groups([1,1],[0,0])

    def test_snapshot_group_ids_are_unique_and_collisions_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifests=[]
            for i in range(2):
                frame=pd.DataFrame({name:[0.,np.nan] for name in FEATURES})
                frame['request_id']=[f'cutoff_{i}']*2;frame['item_id']=[-3,7]
                frame['user_id']=[9,9];frame['label']=[1,0]
                path=Path(directory)/f'{i}.parquet';frame.to_parquet(path,index=False)
                manifests.append({'rows':str(path)})
            _,x,y,groups=load_training(manifests)
            np.testing.assert_array_equal(groups,[0,0,1,1])
            self.assertEqual(x.dtype,np.float32)
            with self.assertRaises(ValueError):load_training([manifests[0],manifests[0]])

    def test_source_guard_and_saved_score_ties(self):
        class Fake:
            def predict(self,x,thread_count=4):return np.ones(len(x))
        frame=pd.DataFrame({c:[0.,0.,0.] for c in FEATURES})
        frame['request_id']=['q']*3;frame['item_id']=[-2,7,-10]
        model=MessageRanker(Fake(),{'source_signature':'fixed'})
        with self.assertRaises(ValueError):model.predict(frame,source_signature='expanded')
        scores=model.predict(frame,source_signature='fixed')
        out=ranked_frame(frame,scores).sort_values('rank')
        self.assertEqual(out.item_id.tolist(),[-10,-2,7])
        self.assertEqual(set(out.item_id),set(frame.item_id))
        with self.assertRaises(ValueError):ranked_frame(frame,[1,np.nan,2])


class RankerFeatureTests(unittest.TestCase):
    def test_train_inference_parity_and_post_anchor_intent(self):
        helper=baseline_tests.BaselineTests(methodName='test_duplicate_events_and_weight_formula')
        helper.setUp()
        try:
            helper.f.rows.append((8,-4,'favorite',-50,1,99,2))
            helper.f.write_inputs();helper.prepare();f=helper.f;c=helper.c;ctx=helper.ctx
            native=f.root/'native';generate_pop_history(ctx,c,helper.features,native,helper.log)
            index=f.root/'index';build_index(ctx,c,helper.features,index,helper.log)
            generate_directional(ctx,c,index,native,helper.log)
            out=f.root/'hybrid';compose(ctx,c,native,'E04_hybrid',out,helper.log)
            base=f.root/'base';export(ctx,c,native,out,base,helper.log)
            item=fit_item_features(ctx,f.root/'items',helper.log,'512MB',1)
            allframes=[]
            with ctx.open(memory='512MB',threads=1) as con:
                for b in range(2):
                    view(con,'base',base/f'bucket_{b}.parquet')
                    sql=transform_sql(con,ctx,helper.features,item,helper.features/f'ui/bucket_{b}.parquet')
                    frame=con.execute(sql).fetchdf();allframes.append(frame)
                    np.testing.assert_equal(matrix(frame),matrix(frame.copy()))
                frame=pd.concat(allframes,ignore_index=True)
                row=frame[(frame.user_id==8)&(frame.item_id==-4)].iloc[0]
                self.assertEqual(row.prior_favorite,1);self.assertEqual(row.prior_seen,1)
                self.assertGreater(row.intent_relative_to_anchor_seconds,0)
                self.assertTrue(pd.isna(row.view_age_hours));self.assertGreaterEqual(row.favorite_age_hours,0)
                self.assertTrue((frame.item_observed_age_days.dropna()>=0).all())
                self.assertNotIn('label',frame.columns)
        finally:
            helper.tearDown()
