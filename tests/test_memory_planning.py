"""Expand an original Dev sample without mining failures or touching holdout."""

import unittest


class MemoryPlanningTests(unittest.TestCase):
    def fixtures(self):
        from evaluation.public_benchmarks.memory_planning import QUESTION_TYPES
        rows=[]
        for kind in QUESTION_TYPES:
            for i in range(5):
                rows.append({'question_id':kind+'-'+str(i),'question_type':kind})
        rows.extend({'question_id':'abs-'+str(i)+'_abs','question_type':'knowledge-update'} for i in range(5))
        return rows

    def test_selects_from_dev_only_preserves_prior_tasks_and_is_order_independent(self):
        from evaluation.public_benchmarks.memory_planning import select_stratified_dev
        rows=self.fixtures()
        dev=[row['question_id'] for row in rows]
        prior=[rows[4]['question_id'],'abs-4_abs']
        selected=select_stratified_dev(rows,dev,prior)
        self.assertEqual(len(selected),28)
        self.assertTrue(set(prior)<=set(selected)<=set(dev))
        self.assertEqual(selected,select_stratified_dev(list(reversed(rows)),list(reversed(dev)),prior))
        rows.append({'question_id':'holdout','question_type':'knowledge-update'})
        self.assertNotIn('holdout',select_stratified_dev(rows,dev,prior))

    def test_no_fallback_into_holdout_to_fill_a_stratum(self):
        from evaluation.public_benchmarks.memory_planning import select_stratified_dev
        rows=self.fixtures()
        dev=[row['question_id'] for row in rows if row['question_type']!='multi-session']
        with self.assertRaises(ValueError): select_stratified_dev(rows,dev,[])
        with self.assertRaises(ValueError): select_stratified_dev(rows,dev,['multi-session-0'])

    def test_selection_does_not_consume_answers_or_performance(self):
        from evaluation.public_benchmarks.memory_planning import select_stratified_dev
        rows=self.fixtures()
        dev=[row['question_id'] for row in rows]
        expected=select_stratified_dev(rows,dev,[])
        poisoned=[{**row,'answer':'UNUSED_GOLD','label':False,'system_score':0} for row in rows]
        self.assertEqual(expected,select_stratified_dev(poisoned,dev,[]))


if __name__=='__main__':
    unittest.main()
