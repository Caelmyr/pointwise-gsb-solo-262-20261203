"""Run a workbench command with the locked locally supplied Python wheels."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def expand(wheel_paths, directory):
    for wheel in wheel_paths:
        with ZipFile(wheel) as archive:
            for item in archive.infolist():
                path=Path(item.filename)
                if path.is_absolute() or '..' in path.parts:
                    raise SystemExit(f'Invalid local wheel member in {wheel.name}.')
            archive.extractall(directory)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('script',help='Python script to run with the locked local packages')
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    chosen=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    wheel_paths=sorted((root/'.wheelhouse').glob('*.whl'))
    if len(wheel_paths)!=len((root/'requirements.lock').read_text().splitlines()):
        raise SystemExit('Place the complete matching Python 3.11 Linux wheel bundle in .wheelhouse.')
    with TemporaryDirectory(prefix='momentraster-wheels-') as directory:
        expand(wheel_paths,directory)
        environ=dict(os.environ,PYTHONPATH=str(directory)+os.pathsep+str(root),
                     OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run([sys.executable,chosen.script,*chosen.arguments],env=environ,check=False).returncode


if __name__=='__main__':
    raise SystemExit(main())
