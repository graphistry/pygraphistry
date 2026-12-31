# Paired release distribution validation

`bin/check_paired_distributions.py` checks a paired `graphistry` and `gfql` release set against an external manifest before upload. It reads archives in memory and does not build, install, import, extract, or contact a package index.

## Usage

Pass the manifest path and both distribution directories:

```bash
python bin/check_paired_distributions.py /path/to/paired-manifest.json \
  --graphistry-dist /path/to/graphistry-dist \
  --gfql-dist /path/to/gfql-dist
```

The manifest lists the release version, full 40-character source SHAs, and SHA-256 digests for all four archives:

```json
{
  "schema": "pygraphistry-paired-distributions-manifest-v1",
  "version": "0.63.2",
  "source_refs": {
    "graphistry": "2f1ec38303c5b42434ee87acc734236644d2fdce",
    "gfql": "c60d1d65e4b91f92705eefa3d01176ba774f7ac5"
  },
  "artifacts": {
    "graphistry-0.63.2-py3-none-any.whl": "<sha256>",
    "graphistry-0.63.2.tar.gz": "<sha256>",
    "gfql-0.63.2-py3-none-any.whl": "<sha256>",
    "gfql-0.63.2.tar.gz": "<sha256>"
  }
}
```

## What it checks

- Manifest schema, duplicate JSON keys, normalized PEP 440 version, 40-character SHAs, and all four archive digests.
- Exact directory contents with no missing, extra, non-file, or normalized-name-colliding entries.
- Archive structure: no duplicate zip or tar members, exact `dist-info` and sdist top directories, and `py3-none-any` `WHEEL` tags.
- Metadata consistency between wheel and sdist, including `Requires-Python`, declared `License-File` entries, `BSD-3-Clause` and `py.typed` for `gfql`, and sdist `VERSION` parity.
- Dependency pins: `gfql` must pin `graphistry==V` and `graphistry[polars]==V; extra == "polars"`, and every additional forwarded single-extra pin `graphistry[<extra>]==V; extra == "<extra>"` must use canonical extra names, exclude internal extras (`all`, `build`, `dev`, `docs`, `test`, `testai`), and match a populated `Provides-Extra` in `graphistry` (non-`graphistry` dependencies are allowed only under local `extra == "test"`, and `graphistry` must declare `Provides-Extra: polars` with a bounded `polars` requirement).

The command writes a JSON report to stdout and exits nonzero on any failure. It always reports `"build_provenance": "not_verified"` and `"installed_tests": "not_evaluated"` because static archive checks do not prove build provenance or installed runtime behavior.

## Tests

```bash
python -m pytest -q graphistry/tests/test_check_paired_distributions.py
```
