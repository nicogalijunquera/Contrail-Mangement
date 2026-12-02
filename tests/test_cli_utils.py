import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cli_utils import file_sha256


class TestFileSha256(unittest.TestCase):
    def test_hashes_file_contents_across_chunks(self):
        content = b"ERA5 and flight provenance test data"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.bin"
            path.write_bytes(content)

            self.assertEqual(
                file_sha256(path, chunk_size=5),
                hashlib.sha256(content).hexdigest(),
            )

    def test_rejects_nonpositive_chunk_size(self):
        with self.assertRaisesRegex(ValueError, "chunk size must be positive"):
            file_sha256(Path("unused"), chunk_size=0)


if __name__ == "__main__":
    unittest.main()
