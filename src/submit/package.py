"""Zip an exported submission directory for upload (solution.py at the archive root).

    python -m submit.package [--dir ../submission]   # -> ../submission.zip
"""
import argparse
import json
import zipfile
from pathlib import Path

from core.paths import ROOT
FILES = ['solution.py', 'model.onnx', 'model.json']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT / 'submission'))
    ap.add_argument('--out', default=str(ROOT / 'submission.zip'))
    args = ap.parse_args()
    src = Path(args.dir)
    meta = json.loads((src / 'model.json').read_text())
    fast = meta.get('fast_graph')
    with zipfile.ZipFile(args.out, 'w', zipfile.ZIP_DEFLATED) as zf:
        # routed archives list their extra graphs and the router weights under 'files'
        for name in FILES + ([fast['file']] if fast else []) + meta.get('files', []):
            zf.write(src / name, name)
    size = Path(args.out).stat().st_size / 2**20
    assert size < 20, 'submission must be at most 20 MB'
    print(f'{args.out}: {size:.2f} MB, {zipfile.ZipFile(args.out).namelist()}')
