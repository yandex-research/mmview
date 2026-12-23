import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import numpy as np
from mmview_codec import pack, decode, unpack, NAMES


class CodecTest(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            raw, packed, rebuilt = [
                root / n for n in ("original.npz", "embeddings.mmz", "embeddings.npz")
            ]
            data = np.random.default_rng(42).standard_normal(
                (100, 8, 384), dtype=np.float32
            )
            data[0, 0, :4] = [-0.0, np.inf, -np.inf, np.nan]
            np.savez_compressed(
                raw,
                inputs_utf8=np.arange(100, dtype=np.uint8),
                inputs_offsets=np.arange(101),
                embeddings=data,
            )
            pack(raw, packed)
            decode(packed)
            unpack(packed, rebuilt)
            with zipfile.ZipFile(raw) as before, zipfile.ZipFile(rebuilt) as after:
                for name in NAMES:
                    self.assertEqual(before.read(name), after.read(name))
            with np.load(rebuilt) as x:
                self.assertEqual(x["embeddings"].tobytes(), data.tobytes())
            rebuilt.unlink()
            packed.write_bytes(packed.read_bytes()[:-10])
            with self.assertRaises(ValueError):
                unpack(packed, rebuilt)
            self.assertFalse(rebuilt.exists())
