import json
import math
from pathlib import Path
import unittest
import test_validation as fixture_module
from baseline.features import ui_sql, weight_sql, fit_features
from baseline.directional import build_index
from baseline.sources import generate_pop_history, generate_directional
from baseline.fusion import compose
from validation.io import Recorder, view
from validation.eligibility import classification_sql


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.f=fixture_module.Fixture(methodName='test_shared_eligibility')
        self.f.setUp()
        self.c=json.loads((fixture_module.ROOT/'configs/baseline.json').read_text())
        self.c.update(buckets=2,memory='512MB',threads=1)

    def tearDown(self):
        self.f.tearDown()

    def prepare(self):
        self.f.build('baseline',policies=['current'])
        self.ctx=self.f.ctx
        self.log=Recorder(self.f.root/'baseline_log.json')
        self.features=self.f.root/'features'
        fit_features(self.ctx,self.c,self.features,self.log)

    def test_duplicate_events_and_weight_formula(self):
        self.f.rows.append((7,-1,'view',0,1,10,2))
        self.f.write_inputs();self.prepare()
        with self.ctx.open(memory='512MB',threads=1) as con:
            view(con,'ui',self.features/'ui/*.parquet')
            result=con.execute('SELECT views,weight FROM ui WHERE user_id=7 AND item_id=-1').fetchall()[0]
            self.assertEqual(result[0],3)
            self.assertAlmostEqual(result[1],math.log(4),places=10)

    def test_history_after_anchor_and_shared_eligibility(self):
        self.f.rows.extend([(8,-4,'favorite',-50,1,99,2),(8,-4,'favorite',-50,1,99,2)])
        self.f.write_inputs();self.prepare()
        natives=self.f.root/'native'
        generate_pop_history(self.ctx,self.c,self.features,natives,self.log)
        with self.ctx.open(memory='512MB',threads=1) as con:
            view(con,'p',natives/'personal/*.parquet')
            rows=con.execute('SELECT p.item_id,p.favorite FROM p JOIN queries q USING(request_id) WHERE user_id=8').fetchall()
            self.assertIn((-4,1),rows)
            self.assertNotIn(-3,{x[0] for x in rows})
            self.assertEqual(con.execute(f"SELECT count(*) FROM ({classification_sql('p')}) WHERE eligibility_reason<>'eligible'").fetchall()[0][0],0)

    def test_popularity_overfetch_survives_heavy_exclusions(self):
        self.f.catalog.extend([(i,1,10,2) for i in range(-500,-249)])
        self.f.rows.extend([(7,i,'first_text_message',-30,1,10,2) for i in range(-500,-370)])
        self.f.write_inputs();self.prepare();native=self.f.root/'native'
        generate_pop_history(self.ctx,self.c,self.features,native,self.log)
        with self.ctx.open(memory='512MB',threads=1) as con:
            view(con,'p',native/'popularity/*.parquet')
            n=con.execute('SELECT count(*) FROM p JOIN queries q USING(request_id) WHERE q.user_id=7').fetchall()[0][0]
            self.assertEqual(n,100)
            self.assertEqual(con.execute(f"SELECT count(*) FROM ({classification_sql('p')}) WHERE eligibility_reason<>'eligible'").fetchall()[0][0],0)

    def test_directional_support_independent_users_ties_and_future(self):
        self.f.rows.extend([(41,-1,'view',-3,1,10,2),(41,-4,'first_text_message',-1,1,99,2),
            (41,-4,'first_text_message',-1,1,99,2),(42,-1,'view',-3,1,10,2),
            (42,-4,'first_text_message',-1,1,99,2),(43,-1,'view',-1,1,10,2),
            (43,-4,'first_text_message',-1,1,99,2),(44,-1,'view',1,1,10,2),
            (44,-4,'first_text_message',2,1,99,2)])
        self.f.write_inputs();self.prepare()
        index=self.f.root/'index'
        build_index(self.ctx,self.c,self.features,index,self.log)
        with self.ctx.open(memory='512MB',threads=1) as con:
            view(con,'edges',index/'edges/*.parquet')
            support,score=con.execute('SELECT support,directional_score FROM edges WHERE anchor_item_id=-1 AND item_id=-4').fetchall()[0]
            self.assertEqual(support,2);self.assertGreater(score,0)

    def test_fusion_fallback_top10_subset_deterministic(self):
        self.prepare();native=self.f.root/'native'
        generate_pop_history(self.ctx,self.c,self.features,native,self.log)
        index=self.f.root/'index';build_index(self.ctx,self.c,self.features,index,self.log)
        generate_directional(self.ctx,self.c,index,native,self.log)
        out=self.f.root/'hybrid';compose(self.ctx,self.c,native,'E04_hybrid',out,self.log)
        out2=self.f.root/'hybrid2';compose(self.ctx,self.c,native,'E04_hybrid',out2,self.log)
        from baseline.candidate_features import export
        export(self.ctx,self.c,native,out,out/'candidate_features',self.log)
        with self.ctx.open(memory='512MB',threads=1) as con:
            for name,path in [('c',out/'candidates.parquet'),('f',out/'final.parquet'),('c2',out2/'candidates.parquet')]:
                view(con,name,path)
            self.assertEqual(con.execute('SELECT count(*) FROM f ANTI JOIN c USING(request_id,item_id) WHERE f.item_id IS NOT NULL').fetchall()[0][0],0)
            self.assertEqual(con.execute('SELECT * FROM c ORDER BY ALL').fetchall(),con.execute('SELECT * FROM c2 ORDER BY ALL').fetchall())
            con.execute('CREATE TEMP VIEW pairs AS SELECT request_id,item_id FROM c WHERE item_id IS NOT NULL')
            self.assertEqual(con.execute(f"SELECT count(*) FROM ({classification_sql()}) WHERE eligibility_reason<>'eligible'").fetchall()[0][0],0)
            view(con,'features',out/'candidate_features/*.parquet')
            columns={r[0] for r in con.execute('DESCRIBE features').fetchall()}
            self.assertNotIn('label',columns);self.assertNotIn('target_item_id',columns)
            self.assertIn('personal_score',columns);self.assertIn('directional_score',columns)
            self.assertEqual(con.execute('SELECT count(*) FROM features').fetchall()[0][0],con.execute('SELECT count(*) FROM c WHERE item_id IS NOT NULL').fetchall()[0][0])

    def test_future_mutation_leaves_pre_cutoff_source_features(self):
        self.prepare()
        with self.ctx.open(memory='512MB',threads=1) as con:
            view(con,'ui',self.features/'ui/*.parquet')
            before=con.execute('SELECT * FROM ui ORDER BY ALL').fetchall()
        self.f.rows.extend([(7,-2,'favorite',1,1,99,2),(88,-1,'view',2,1,10,2)])
        self.f.write_inputs();self.f.build('mutated',policies=['current'])
        new=self.f.root/'features2';fit_features(self.f.ctx,self.c,new,self.log)
        with self.f.ctx.open(memory='512MB',threads=1) as con:
            view(con,'ui',new/'ui/*.parquet')
            self.assertEqual(before,con.execute('SELECT * FROM ui ORDER BY ALL').fetchall())
        self.assertNotEqual(self.ctx.artifact_key(self.c),self.f.ctx.artifact_key(self.c))

    def test_diagnostics_does_not_multiply_multiple_targets(self):
        from validation.evaluate import evaluate
        from baseline.diagnostics import diagnose_fold
        self.f.rows.extend([(7,-4,'view',-10,1,99,2),(7,-5,'view',-20,1,10,2)])
        self.f.write_inputs();self.prepare();native=self.f.root/'native'
        generate_pop_history(self.ctx,self.c,self.features,native,self.log)
        index=self.f.root/'index';build_index(self.ctx,self.c,self.features,index,self.log)
        generate_directional(self.ctx,self.c,index,native,self.log)
        entries=[]
        for name in self.c['experiments']:
            output=self.f.root/name;compose(self.ctx,self.c,native,name,output,self.log)
            evaluate(self.f.manifest['context'],candidates=output/'candidates.parquet',final=output/'final.parquet',output=output/'evaluation')
            entries.append(dict(experiment=name,context=self.f.manifest['context'],output=str(output),natives=str(native),features=str(self.features),index=str(index)))
        diagnose_fold(entries,self.c,self.f.root/'diagnostics')
        result=json.loads((self.f.root/'diagnostics/sources.json').read_text())
        self.assertEqual(result['missed_targets']['target_query_pairs'],2)
        self.assertEqual(result['missed_targets']['seen_by_buyer'],2)


if __name__=='__main__':
    unittest.main()
