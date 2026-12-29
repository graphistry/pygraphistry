# Paired release distribution validation

`bin/check_paired_distributions.py` is a read-only local validator for a paired
PyGraphistry and GFQL distribution set. It does not build, install, import, extract,
upload, or contact an index. It accepts one external manifest and the two distribution
directories.

## Example

Paths and refs below are illustrative. Supply the manifest and paths independently:

```bash
export MANIFEST=/path/to/paired-manifest.json
export GRAPHISTRY_DIST=/path/to/graphistry-dist
export GFQL_DIST=/path/to/gfql-dist

python bin/check_paired_distributions.py "${MANIFEST:?set MANIFEST}" \
  --graphistry-dist "${GRAPHISTRY_DIST:?set GRAPHISTRY_DIST}" \
  --gfql-dist "${GFQL_DIST:?set GFQL_DIST}"
```

The external manifest supplies the expected version, two full 40-character refs, and
all four artifact digests:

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

The command writes a JSON verification record to stdout only and exits nonzero on any
validation failure. It has no output-file option and never writes into the input
directories. It records the declared refs but does not claim tested or build-provenance
status (`build_provenance: not_verified`, `installed_tests: not_evaluated`); a recorded
SHA alone does not prove source-to-artifact provenance.

It rejects malformed or duplicate-key manifests, missing/extra files, normalized
project-name collisions, duplicate archive members and singleton `Name`/`Version`
headers, inconsistent filenames/metadata or WHEEL tags, wrong patch/local/suffix
versions, missing GFQL typing markers, missing/mismatched GFQL BSD-3-Clause licenses,
declared license files outside wheel `dist-info/licenses`/legacy `dist-info` or sdist
root, and missing, relaxed, or conditional graphistry pins. GFQL must declare
`Provides-Extra: polars` and exactly pin `graphistry[polars]==V; extra == "polars"`.
Graphistry must declare `Provides-Extra: polars` and require `polars` for that extra in
both wheel and sdist. Archives are inspected in memory; package code is never imported.
Inputs are unchanged on success and failure.

## Tests

```bash
python -m pytest bin/tests/test_check_paired_distributions.py
```

The focused fixture tests live outside the runtime package and are discovered by the
repository's root pytest run (`./bin/test.sh`); `bin/pytest.sh` differs. No workflow,
publish, tag, permission, or index-client changes are included.
