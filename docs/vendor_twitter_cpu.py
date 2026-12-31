"""Reproduce the Twitter CPU update without replacing newer local measurements.

From the repository root, with pyg-bench at afe3ea172874522e718861dbc29ba6076466bcb9:

    git show 30f62b156bcaea4c57a28fd5625ce432e62d9ad2:docs/source/_data/gfql_benchmarks.json > base.json
    python docs/vendor_twitter_cpu.py base.json ../pyg-bench/published/docs-numbers.json > updated.json

Compare updated.json with docs/source/_data/gfql_benchmarks.json. Both inputs
are pinned because seven older PageRank values differ between the repositories.
"""

import hashlib
import json
from pathlib import Path
import sys


BASE = '89949440b007945d2debfdc4fbe28af903225fa9adccddf6cca0918e39a44ea7'
EXPORT = '7ec1ab6ef2a23280ba0868cfaff5555d5eef8581ff1db13aa853fc9d7ae95c69'
REVISION = 'afe3ea172874522e718861dbc29ba6076466bcb9'
SOURCE = 'f0aa03b78a71433a068a7be88446a9a7f24229d5'


def pinned(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Unexpected input digest for {path}')
    return json.loads(raw)


def overlay(base, export):
    if export['generated_by'] != f'graphistry/pyg-bench {SOURCE[:8]} scripts/export_docs_numbers.py':
        raise ValueError('Unexpected producer source')
    keys = {
        'runs': [f'cpu-{v}-20261231' for v in ('0633', '0634')],
        'cells': [f'pagerank.twitter.gfql_cpu_{v}_{order}'
                  for v in ('0633', '0634') for order in ('ab', 'ba')],
    }
    result = dict(base)
    for group, names in keys.items():
        if set(export[group]).difference(base[group]) != set(names):
            raise ValueError(f'Unexpected new or overlapping {group}')
        result[group] = {**base[group], **{key: export[group][key] for key in names}}
    result['generated_at'] = export['generated_at']
    result['generated_by'] = (
        f"{base['generated_by']}. Twitter CPU overlay from graphistry/pyg-bench "
        f"{REVISION}, exported from {SOURCE} via scripts/export_docs_numbers.py."
    )
    return result


if __name__ == '__main__':
    original, published = sys.argv[1:]
    updated = overlay(pinned(original, BASE), pinned(published, EXPORT))
    sys.stdout.write(json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
