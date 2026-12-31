"""Reproduce the Twitter update without replacing newer local measurements.

From the repository root, with pyg-bench at 1db84e52e550b99b6c4b6395834a4d05954f3e2f:

    git show 30f62b156bcaea4c57a28fd5625ce432e62d9ad2:docs/source/_data/gfql_benchmarks.json > base.json
    python docs/vendor_twitter.py base.json ../pyg-bench/published/docs-numbers.json > updated.json

Compare updated.json with docs/source/_data/gfql_benchmarks.json. Both inputs
are pinned because seven older PageRank values differ between the repositories.
"""

import hashlib
import json
from pathlib import Path
import sys


BASE = '89949440b007945d2debfdc4fbe28af903225fa9adccddf6cca0918e39a44ea7'
EXPORT = 'ffece360a8a6a42c8386b2e6dc9b2e8a5bc21f68130c77419aba02ae4beb5f8c'
REVISION = '1db84e52e550b99b6c4b6395834a4d05954f3e2f'
SOURCE = '9d7ea95f97fcaa3d86cc65592a6c97f2fdf11d87'


def pinned(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Unexpected input digest for {path}')
    return json.loads(raw)


def overlay(base, export):
    if export['generated_by'] != f'graphistry/pyg-bench {SOURCE[:8]} scripts/export_docs_numbers.py':
        raise ValueError('Unexpected producer source')
    keys = {
        'runs': [f'{device}-0634-20261231' for device in ('cpu', 'gpu')],
        'cells': [f'pagerank.twitter.gfql_{device}_0634_{order}'
                  for device in ('cpu', 'gpu') for order in ('ab', 'ba')],
    }
    result = dict(base)
    for group, names in keys.items():
        if not set(names).issubset(set(export[group]).difference(base[group])):
            raise ValueError(f'Unexpected new or overlapping {group}')
        result[group] = {**base[group], **{key: export[group][key] for key in names}}
    result['generated_at'] = export['generated_at']
    result['generated_by'] = (
        f"{base['generated_by']}. Twitter overlay from graphistry/pyg-bench "
        f"{REVISION}, exported from {SOURCE} via scripts/export_docs_numbers.py."
    )
    return result


if __name__ == '__main__':
    original, published = sys.argv[1:]
    updated = overlay(pinned(original, BASE), pinned(published, EXPORT))
    sys.stdout.write(json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
