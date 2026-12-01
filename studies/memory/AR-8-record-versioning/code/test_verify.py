import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import verify

class PublicVerificationTests(unittest.TestCase):
    def test_published_data(self):
        with contextlib.redirect_stdout(io.StringIO()):verify.main()

    def test_corrupt_measurement_archive_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('data','metrics','evidence'):shutil.copytree(verify.ROOT/name,root/name)
            path=root/'evidence/measurements.json.gz'
            data=bytearray(path.read_bytes());data[len(data)//2]^=1;path.write_bytes(data)
            with patch.object(verify,'ROOT',root), self.assertRaises((ValueError,OSError,EOFError)):
                verify.main()

    def test_changed_table_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('data','metrics','evidence'):shutil.copytree(verify.ROOT/name,root/name)
            path=root/'metrics/answers.csv';path.write_bytes(path.read_bytes().replace(b'append_first',b'append_bogus',1))
            with patch.object(verify,'ROOT',root), self.assertRaisesRegex(ValueError,'table mismatch'):
                verify.main()

if __name__=='__main__':unittest.main()
