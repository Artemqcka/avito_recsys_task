import unittest
from types import SimpleNamespace
import tempfile
import numpy as np
from test_retrieval import small_catalog
from retrieval.sequences import encode_sequence
from validation.metrics import query_metrics


class DeliveryTests(unittest.TestCase):
    def test_anchor_retained_when_official_context_has_no_prefix(self):
        with tempfile.TemporaryDirectory() as path:
            catalog=small_catalog(path,[(-10,1,10,2),(8,1,10,2)])
            query=SimpleNamespace(anchor_item_id=-10,anchor_view_offset_us=-5,event_location_id=10,cutoff_us=0)
            result=encode_sequence([],[],[],[],query,catalog,50)
            self.assertEqual(int((result['items']>0).sum()),1)
            self.assertEqual(int(result['anchor'].sum()),1)
            self.assertEqual(int(result['items'][0]),3)

    def test_diagnostic_oracle_is_not_actual_ranking_quality(self):
        metric=query_metrics({1},[2,1],[1,2])
        self.assertAlmostEqual(metric['ndcg10'],1/np.log2(3))
        self.assertEqual(metric['candidate_oracle_ndcg10'],1.)
