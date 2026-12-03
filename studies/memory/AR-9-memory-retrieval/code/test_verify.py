import contextlib,io,shutil,tempfile,unittest
from pathlib import Path
import verify
class VerificationTests(unittest.TestCase):
 def test_unicode_baseline(self):
  c={'question':'ЛЕНА','records':[{'id':'a','order':1,'text':'Лена принесёт чай'},{'id':'b','order':2,'text':'Олег чинит полку'}]}
  self.assertEqual(verify.bm25(c)[0]['id'],'a')
  c['question']='несуществующееслово';self.assertEqual(verify.bm25(c),[])
 def test_strict_proxy_does_not_equate_numbers(self):
  self.assertEqual(verify.norm('  МАША  и Олег\n'),'маша и олег')
  self.assertNotEqual(verify.norm('70 граммов'),verify.norm('Семьдесят граммов'))
 def check_tamper(self,mutate,expected):
  original=verify.P
  with tempfile.TemporaryDirectory(prefix='ar9-public-test-') as tmp:
   root=Path(tmp).resolve();self.assertTrue(root.is_relative_to(Path(tempfile.gettempdir()).resolve()))
   target=root/'study';shutil.copytree(original,target)
   try:
    verify.P=target;verify.cache.clear();verify._bundle=None;mutate(target)
    with self.assertRaises(expected),contextlib.redirect_stdout(io.StringIO()):verify.main()
   finally:verify.P=original;verify.cache.clear();verify._bundle=None
 def test_changed_input_is_rejected(self):
  self.check_tamper(lambda p:(p/'data/panels.json').write_text('[]',encoding='utf-8'),AssertionError)
 def test_changed_archive_is_rejected(self):
  def mutate(p):
   f=p/'evidence/measurements.json.gz';raw=bytearray(f.read_bytes());raw[-1]^=1;f.write_bytes(raw)
  self.check_tamper(mutate,(AssertionError,OSError,ValueError))
if __name__=='__main__':unittest.main()
