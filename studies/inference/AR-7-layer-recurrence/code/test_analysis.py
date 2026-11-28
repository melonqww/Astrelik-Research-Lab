import copy
import unittest
from analyze import analyze, grade, load

class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load()

    def test_final_line_and_eos_are_required(self):
        self.assertEqual(grade('Reasoning\nANSWER: 33','33','eos'),('33',True,True))
        self.assertEqual(grade('ANSWER: 33','33','token_limit'),('33',True,False))
        self.assertEqual(grade('Answer: 33','33','eos'),(None,False,False))
        self.assertEqual(grade('ANSWER: 33','33','eos',thinking=True),(None,False,False))

    def test_reconstructs_primary_and_proxy_results(self):
        primary,proxy=analyze(self.data)
        self.assertEqual([x['correct'] for x in primary],[17,12,21,21])
        self.assertEqual([x['correct'] for x in proxy],[4,1,3,4])
        self.assertTrue(all(x['budget_stops']==0 for x in proxy))
        self.assertEqual([(x['paired_gains'],x['paired_losses']) for x in primary],[(5,10),(5,10),(1,1),(1,1)])

    def test_rejects_stale_grades_and_duplicate_rows(self):
        data=copy.deepcopy(self.data);data['experiments']['initial']['report']['results'][0]['correct_completed']=False
        row=data['experiments']['initial']['report']['results'][0]
        row['correct_completed']=not self.data['experiments']['initial']['report']['results'][0]['correct_completed']
        with self.assertRaises(ValueError):analyze(data)
        data=copy.deepcopy(self.data);results=data['experiments']['additional']['report']['results'];results[1]=copy.deepcopy(results[0])
        with self.assertRaises(ValueError):analyze(data)

    def test_rejects_proxy_cost_tampering(self):
        data=copy.deepcopy(self.data);data['experiments']['proxy']['report']['results'][0]['proxy_spent_layer_token_positions']+=1
        with self.assertRaises(ValueError):analyze(data)

if __name__=='__main__':unittest.main()
