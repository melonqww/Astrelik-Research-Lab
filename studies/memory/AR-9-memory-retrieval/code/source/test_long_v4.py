import unittest
from long_core_v4 import select_hierarchical
class HierarchyTests(unittest.TestCase):
 def case(self,n):return {'question':'test','labels':{'secret':'DO NOT EXPOSE'},'records':[{'id':f'r{i}','order':i,'text':str(i),'secret':'hidden'} for i in range(n)]}
 def test_all_groups_seen_and_blind(self):
  seen=[]
  def search(v,i):
   self.assertEqual(set(v),{'question','records'});self.assertTrue(all(set(r)=={'id','order','text'} for r in v['records']));seen.extend(r['id'] for r in v['records']);return {'selected':v['records'][-1]['id']}
  pick,trace=select_hierarchical(self.case(17),search);self.assertEqual(pick,'r16');self.assertTrue(set(f'r{i}' for i in range(17))<=set(seen));self.assertEqual(trace[-1]['kind'],'final')
 def test_no_candidate_cannot_reappear(self):
  pick,trace=select_hierarchical(self.case(12),lambda v,i:{'selected':None});self.assertIsNone(pick);self.assertEqual(len(trace),3)
 def test_outside_id_rejected(self):
  with self.assertRaises(AssertionError):select_hierarchical(self.case(8),lambda v,i:{'selected':'oracle'})
 def test_single_winner_still_gets_final_call(self):
  def search(v,i):return {'selected':v['records'][0]['id'] if i==0 else None}
  pick,trace=select_hierarchical(self.case(8),search);self.assertIsNone(pick);self.assertEqual(trace[-1]['kind'],'final')
if __name__=='__main__':unittest.main()
