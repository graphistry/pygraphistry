"""Reproduce the Twitter update without replacing newer local measurements.

From the repository root, with pyg-bench at 918f28ac244a989e574b57522964950bb515925b:

    git show 045ee45ec1d7e9539973eb9c4a8bf579a0d2b800:docs/source/_data/gfql_benchmarks.json > base.json
    python docs/vendor_twitter.py base.json ../pyg-bench/published/docs-numbers.json > updated.json

Compare updated.json with docs/source/_data/gfql_benchmarks.json. Both inputs
are pinned because each repository also carries other measurements.
"""

import hashlib
import json
from pathlib import Path
import sys


BASE = '5abbf4eb1c1a7fd318ae133a77900fd841575be3692fc9a0eb35c85434337839'
EXPORT = '538f9b8e670886ad51a6af23ac677184a1a8bb61161880d3a403c866ce68d552'
REVISION = '918f28ac244a989e574b57522964950bb515925b'
SOURCE = '8d285136a1d27caf90cd4afb6811df721ad15e76'


def pinned(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Unexpected input digest for {path}')
    return json.loads(raw)


def overlay(base, export):
    if export['generated_by'] != f'graphistry/pyg-bench {SOURCE[:8]} scripts/export_docs_numbers.py':
        raise ValueError('Unexpected producer source')
    keys = {
        'runs': [f'twitter-single-{device}' for device in ('cpu', 'gpu')],
        'cells': [f'pagerank.twitter.gfql_{device}_single_{order}'
                  for device in ('cpu', 'gpu') for order in (1, 2)],
    }
    result = dict(base)
    for group, names in keys.items():
        if not set(names).issubset(set(export[group]).difference(base[group])):
            raise ValueError(f'Unexpected new or overlapping {group}')
        result[group] = {**base[group], **{key: export[group][key] for key in names}}
    result['generated_at'] = export['generated_at']
    result['generated_by'] = (
        f"{base['generated_by'].rstrip('.')}. Single-call Twitter overlay from graphistry/pyg-bench "
        f"{REVISION}, exported from {SOURCE} via scripts/export_docs_numbers.py."
    )
    return result


if __name__ == '__main__':
    original, published = sys.argv[1:]
    updated = overlay(pinned(original, BASE), pinned(published, EXPORT))
    sys.stdout.write(json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
