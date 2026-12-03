import contextlib,io,shutil,tempfile,unittest,zlib
from pathlib import Path
from unittest.mock import patch
import verify

class VerificationTests(unittest.TestCase):
    def test_saved_results(self):
        with contextlib.redirect_stdout(io.StringIO()):verify.main()
    def test_corrupted_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('data','source','metrics','evidence'):shutil.copytree(verify.ROOT/name,root/name)
            p=root/'evidence/measurements.json.gz';b=bytearray(p.read_bytes());b[len(b)//2]^=1;p.write_bytes(b)
            with patch.object(verify,'ROOT',root),self.assertRaises((ValueError,OSError,EOFError,zlib.error)):verify.main()
    def test_modified_table_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('data','source','metrics','evidence'):shutil.copytree(verify.ROOT/name,root/name)
            p=root/'metrics/retrieval.csv';p.write_bytes(p.read_bytes().replace(b'bm25,mem-007',b'badx,mem-007',1))
            with patch.object(verify,'ROOT',root),self.assertRaisesRegex(ValueError,'table differs'):verify.main()

if __name__=='__main__':unittest.main()
