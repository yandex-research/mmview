"""Assemble MulTaBench with the MMView modules. Requires Python 3.11 and Git."""
import argparse
from pathlib import Path
import subprocess
import tempfile

BASE = "89fa285f1118b14302d3a6339d6b0ecbbdc4e352"
URL = "https://github.com/alanarazi7/MulTaBench.git"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="existing Git checkout containing the pinned commit")
    args = parser.parse_args()
    target = ROOT / ".runtime"
    if target.exists():
        raise SystemExit("Move .runtime aside before rebuilding. Edits to existing MMView files are already live.")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        source = args.source or Path(tmp) / "upstream"
        if not args.source:
            subprocess.run(["git", "clone", "--no-checkout", "--filter=blob:none", URL, source], check=True)
        runtime = Path(tmp) / "runtime"
        runtime.mkdir()
        archive = Path(tmp) / "base.tar"
        subprocess.run(["git", "-C", source, "archive", "-o", archive, BASE, "multabench"], check=True)
        subprocess.run(["tar", "-xf", archive, "-C", runtime], check=True)
        for file in (ROOT / "bin/multabench").rglob("*.py"):
            dest = runtime / file.relative_to(ROOT / "bin")
            dest.unlink(missing_ok=True)
            dest.symlink_to(file)
        runtime.rename(target)


if __name__ == "__main__":
    main()
