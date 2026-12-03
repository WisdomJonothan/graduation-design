"""Read an optionally gzip-compressed record without third-party dependencies."""
import argparse
import gzip
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('path', type=Path)
a = parser.parse_args()
opener = gzip.open if a.path.suffix == '.gz' else open
with opener(a.path, 'rt', encoding='utf8') as f:
    for line in f:
        sys.stdout.write(line)
