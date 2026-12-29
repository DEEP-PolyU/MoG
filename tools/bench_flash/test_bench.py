"""Run with the local archive and frozen study directory available."""
import unittest

from .audit import check_scope
from .inputs import STUDY, read
from .sample import get_sample, render
from .score import exact_label, status
from tools.flash_eval.metrics import answer_metrics


class BenchTests(unittest.TestCase):
    def test_inputs(self):
        sample = get_sample()
        self.assertEqual(sample,read(STUDY / 'sample.json'))
        self.assertEqual(sample['counts'],dict(FB=5, MC=9, MS=3, OE=16, TF=17))
        self.assertEqual(sample['matched_records'],1018)
        for item in sample['items']:
            self.assertNotIn('Rationale',item)
            if item['kind']=='OE':
                self.assertEqual(item['question'],item['stem'])
            self.assertTrue(item['question'].startswith(item['stem']))

    def test_choices(self):
        options = dict(A='alpha',B='beta',C='gamma',D='delta')
        text = render('MS','Which?',options)
        self.assertTrue(text.startswith('Which?\nA. alpha\nB. beta\nC. gamma\nD. delta\n'))
        with self.assertRaises(AssertionError):
            render('MC','Missing choices?',{})
        with self.assertRaises(AssertionError):
            render('TF','Statement',options)

    def test_label_diagnostic(self):
        row = dict(kind='MC',correct=0,ground_truth='A',generated_answer='B')
        self.assertEqual(answer_metrics(row)['match'],1)
        self.assertEqual(exact_label(row),0)
        row.update(kind='MS',ground_truth='ACD',generated_answer='ACD ')
        self.assertEqual(exact_label(row),1)
        row.update(kind='OE')
        self.assertIsNone(exact_label(row))

    def test_budget_violation(self):
        s = dict(budget_unit='sub_query',total_entities=214533,total_triples=729026,
                 entity_row_limit=96539,triple_row_limit=328061,adjacency_rows_scanned=1,
                 triple_index_rows_scanned=0,triple_rows_scanned=1,entity_rows_scanned=1,
                 eligible_triple_count=1,entities_with_endpoints_count=2,entity_scope_fraction=2/214533,
                 entity_scan_fraction=1/214533,triple_scope_fraction=1/729026,triple_scan_fraction=1/729026)
        check_scope(s)
        s.update(entity_rows_scanned=96540,entity_scan_fraction=96540/214533)
        with self.assertRaises(AssertionError):
            check_scope(s)

    def test_tolerance(self):
        self.assertEqual(status(82.8,84.3,1.5),'within_tolerance')
        self.assertEqual(status(82.7,84.3,1.5),'below')
        self.assertEqual(status(84.4,84.3,1.5),'met')


if __name__=='__main__':
    unittest.main()
