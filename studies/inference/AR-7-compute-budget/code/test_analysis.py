import csv
import tempfile
import unittest
from pathlib import Path
from audit import audit,parse
from analyze import main
ROOT=Path(__file__).resolve().parents[1]
class PublicAnalysisTests(unittest.TestCase):
 def test_all_published_tables_recreated(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp);main(ROOT,out)
   for name in ('metrics.csv','paired.csv','task-differences.csv'):
    with (ROOT/'metrics'/name).open(encoding='utf-8',newline='') as expected, (out/name).open(encoding='utf-8',newline='') as actual:
     self.assertEqual(list(csv.reader(expected)),list(csv.reader(actual)),name)
 def test_strict_format_and_eos(self):
  self.assertEqual(parse('work\nANSWER: 42','eos'),'42')
  self.assertIsNone(parse('ANSWER: 42','wall_budget'))
  self.assertIsNone(parse('ANSWER: 42\nextra','eos'))
 def test_group_count_and_modes(self):
  result=audit(ROOT);self.assertEqual(result['groups'],192)
  self.assertEqual(result['summary']['2B']['repeat']['correct'],14)
  self.assertEqual(result['summary']['0.8B']['two_attempts']['correct'],13)
if __name__=='__main__':unittest.main()
