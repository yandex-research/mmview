"""Lossless MMView cache transport. Requires Python 3.11+, NumPy and the zstd CLI."""

import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

import numpy as np

NAMES = ("inputs_utf8.npy", "inputs_offsets.npy", "embeddings.npy")
HEADER = struct.Struct("<8s3Q")
MAGIC = b"MMVIEW01"
BLOCK = 1024 * 1024


def shuffle(data, inverse=False):
    a = np.frombuffer(data, np.uint8)
    return a.reshape((4, -1) if inverse else (-1, 4)).T.tobytes()


def blocks(size):
    while size:
        take = min(BLOCK, size)
        yield take
        size -= take


def pack(src, dest):
    """Shuffle FP32 bytes in fixed blocks. The NPY headers are also reversible."""
    with zipfile.ZipFile(src) as z, dest.open("wb") as stream:
        sizes = [z.getinfo(n).file_size for n in NAMES]
        with subprocess.Popen(
            ["zstd", "-q", "-3", "-c"], stdin=subprocess.PIPE, stdout=stream
        ) as proc:
            with proc.stdin as out:
                out.write(HEADER.pack(MAGIC, *sizes))
                for name, size in zip(NAMES, sizes):
                    h = hashlib.sha256()
                    with z.open(name) as f:
                        for count in blocks(size):
                            chunk = f.read(count)
                            if len(chunk) != count:
                                raise ValueError("Short source file")
                            h.update(chunk)
                            out.write(shuffle(chunk) if name == NAMES[-1] else chunk)
                    out.write(h.digest())
        if proc.returncode:
            raise RuntimeError("zstd compression failed")


def decode(src, archive=None):
    """Verify every original NPY member, optionally rebuilding the standard NPZ."""
    with subprocess.Popen(
        ["zstd", "-q", "-d", "-c", "--", str(src)], stdout=subprocess.PIPE
    ) as proc:
        with proc.stdout as stream:
            magic, *sizes = HEADER.unpack(stream.read(HEADER.size))
            if magic != MAGIC or any(s > 128 * 2**30 for s in sizes):
                raise ValueError("Invalid MMView header")
            for name, size in zip(NAMES, sizes):
                h = hashlib.sha256()
                out = archive.open(name, "w", force_zip64=True) if archive else None
                try:
                    for count in blocks(size):
                        chunk = stream.read(count)
                        if len(chunk) != count:
                            raise ValueError("Truncated cache")
                        data = shuffle(chunk, True) if name == NAMES[-1] else chunk
                        h.update(data)
                        if out:
                            out.write(data)
                    if stream.read(32) != h.digest():
                        raise ValueError(f"{src}: {name} checksum failed")
                finally:
                    if out:
                        out.close()
            if stream.read(1):
                raise ValueError("Unexpected trailing data")
    if proc.returncode:
        raise ValueError("zstd decompression failed")


def unpack(src, dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        rebuilt = Path(tmp) / "embeddings.npz"
        with zipfile.ZipFile(rebuilt, "w", compression=zipfile.ZIP_DEFLATED) as z:
            decode(src, z)
        if dest.exists():
            with zipfile.ZipFile(rebuilt) as a, zipfile.ZipFile(dest) as b:
                for n in NAMES:
                    with a.open(n) as f, b.open(n) as g:
                        if (
                            hashlib.file_digest(f, "sha256").digest()
                            != hashlib.file_digest(g, "sha256").digest()
                        ):
                            raise FileExistsError(
                                f"Different cache already exists at {dest}"
                            )
            return
        os.link(rebuilt, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Downloaded cache folder or one embeddings.mmz.zst file"
    )
    root = parser.parse_args().root
    sources = [root] if root.is_file() else sorted(root.rglob("embeddings.mmz.zst"))
    if not sources:
        parser.error("No embeddings.mmz.zst files found")
    for src in sources:
        dest = src.with_name("embeddings.npz")
        unpack(src, dest)
        print(dest, flush=True)
