import unittest
from .metrics import breakdown


class MetricTests(unittest.TestCase):
    def row(self, kind, index, correct=1):
        return dict(dataset='graphrag-bench',question_id=str(index),kind=kind,correct=correct,
                    generated_answer='yes' if correct else 'no',ground_truth='yes')

    def test_drop_oe_from_match_only(self):
        rows=[self.row(k,i) for i,k in enumerate(('FB','MC','MS','TF'))]+[self.row('OE',4,0)]
        result=breakdown(rows)
        self.assertIsNone(result['by_type']['OE']['match_pct'])
        m=result['overall']
        self.assertEqual((m['questions'],m['match_n'],m['matched']),(5,4,4))
        self.assertEqual(m['match_pct'],100)
        self.assertTrue(all(m[k]==80 for k in ('match_all_pct','acc_pct','em_pct','f1_pct')))

    def test_errors(self):
        x=self.row('TF',1)
        with self.assertRaises(ValueError):
            breakdown([x,x])
        with self.assertRaises(ValueError):
            breakdown([self.row('Unknown',1)])

    def test_other_benchmarks(self):
        r={**self.row('OE',1),'dataset':'musique'}
        self.assertEqual(breakdown([r])['overall']['match_n'],1)

    def test_keep_label_sensitivity_separate(self):
        r={**self.row('MC',1,0),'ground_truth':'A','generated_answer':'B'}
        scored=breakdown([r])['overall']
        self.assertEqual(scored['match_pct'],100)
        self.assertEqual(scored['label_checked_match_pct'],0)
