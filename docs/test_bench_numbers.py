"""Consumer-side re-verification of the benchmark numbers pyg-bench publishes.

`docs/source/_data/gfql_benchmarks.json` is a vendored copy of that repository's
`published/docs-numbers.json`, and `gfql_benchmarks.contract.json` is a vendored copy of
the contract it promises to satisfy. pyg-bench checks those promises before it publishes;
this checks them again before we print anything, because a boundary only holds if both
sides check it.

These run in the docs lane (`docs/docker/build-docs.sh`), which CI runs for every pull
request that touches docs, Python or infrastructure, next to the Sphinx build whose
extension refuses a stale or unpublished number at its point of use. They are kept out of
the root-collecting Python test runners on purpose: a vendored number ageing past
`policy.max_age_days` is a docs publication fact, and letting it fail every Python lane
turned the rule into a calendar time bomb for unrelated work. Every rule still lives in
`gfql_bench_data`, which imports nothing but the standard library; the docutils half is a
renderer.
"""

import base64
import datetime
import hashlib
import importlib
import json
import os
import re
import sys
import types
import typing

import pytest

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(DOCS_DIR, 'source')
sys.path.insert(0, os.path.join(SOURCE_DIR, '_ext'))

import gfql_bench_charts as charts  # noqa: E402
import gfql_bench_data as bench  # noqa: E402

#: ``:bench:`key``` / ``:bench-diag:`key``` as written in the .rst sources.
BENCH_REF = re.compile(r':(bench|bench-diag):`([^`]+)`')


@pytest.fixture(scope='module')
def payload() -> bench.JSONObject:
    return bench.load(bench.BENCHMARKS_JSON)


@pytest.fixture(scope='module')
def contract() -> bench.JSONObject:
    return bench.load(bench.CONTRACT_JSON)


def _rst_sources() -> typing.Iterator[str]:
    for root, _dirs, files in os.walk(SOURCE_DIR):
        for name in files:
            if name.endswith('.rst') or name.endswith('.md'):
                yield os.path.join(root, name)


def _references() -> typing.Iterator[typing.Tuple[str, str, bool]]:
    """(path, key, is_diagnostic) for every benchmark reference in the docs."""
    for path in sorted(_rst_sources()):
        with open(path, encoding='utf-8') as handle:
            text = handle.read()
        for role, key in BENCH_REF.findall(text):
            yield path, key, role == 'bench-diag'


def test_the_vendored_artifact_satisfies_the_vendored_contract(payload, contract):
    bench.reverify(payload, contract)


def test_the_vendored_contract_is_the_one_the_artifact_was_built_against(payload, contract):
    assert payload['contract_version'] == contract['contract_version']


def quotable_runs(payload):
    """Runs with at least one board-quotable cell. A run no board can quote and no page
    cites cannot mislead anyone, so its age is the publisher's concern, not this build's;
    a page that DOES cite one of its cells is still age-checked per citation by the
    Sphinx extension."""
    return {cell['run'] for cell in payload['cells'].values() if cell.get('board_quotable') is True}


def overdue_runs(payload, today):
    max_age = payload['policy']['max_age_days']
    quotable = quotable_runs(payload)
    overdue = []
    for run_id, run in sorted(payload['runs'].items()):
        if run_id not in quotable:
            continue
        measured = datetime.datetime.strptime(run['measured_at'], '%Y-%m-%d').date()
        age = (today - measured).days
        if age > max_age:
            overdue.append('{} measured {} days ago (limit {})'.format(run_id, age, max_age))
    return overdue


REMEASURE_ISSUE = 'https://github.com/graphistry/pyg-bench/issues/338'


def _synthetic_cell_key(payload):
    template_key, _template = sorted(payload['cells'].items())[0]
    return 'synthetic.' + template_key


def test_a_stale_published_number_stays_published_and_tracked(payload):
    """Staleness is a rendered caveat, not permission to erase public evidence."""
    doc, run_id = _with_synthetic_run(payload, quotable=True)
    doc['policy']['remeasure_issue'] = REMEASURE_ISSUE
    key = _synthetic_cell_key(payload)
    state = bench.State(doc, datetime.date(2026, 11, 5))
    cell = bench.check_reference(state, key, 'doc', 1, diagnostic=False)
    assert cell is not None and key in state.stale_keys
    assert state.problems == []
    assert overdue_runs(doc, datetime.date(2026, 11, 5))


def test_a_stale_published_number_without_a_remeasure_link_fails(payload):
    doc, _run_id = _with_synthetic_run(payload, quotable=True)
    doc['policy']['remeasure_issue'] = None
    key = _synthetic_cell_key(payload)
    state = bench.State(doc, datetime.date(2027, 1, 1))
    bench.check_reference(state, key, 'doc', 1, diagnostic=False)
    assert any('policy.remeasure_issue is missing' in problem for problem in state.problems)


def test_a_compute_drifted_number_stays_published_and_tracked(monkeypatch, payload):
    doc, run_id = _with_synthetic_run(payload, quotable=True)
    doc['policy']['remeasure_issue'] = REMEASURE_ISSUE
    doc['policy']['max_compute_commit_drift'] = 12
    doc['runs'][run_id]['measured_at'] = '2026-11-01'
    monkeypatch.setattr(bench, 'compute_commit_drift', lambda commit, repo_root=None: 13)
    key = _synthetic_cell_key(payload)
    state = bench.State(doc, datetime.date(2026, 11, 5))
    cell = bench.check_reference(state, key, 'doc', 1, diagnostic=False)
    assert cell is not None and key in state.stale_keys
    assert state.problems == []


def _with_synthetic_run(payload, quotable):
    """A copy of the payload plus one run measured long ago, carrying one cell that is
    board-quotable or not. Synthetic so the test does not depend on what the live artifact
    happens to publish -- the earlier IS3 probe was the only diagnostic-only run, and the
    day it was retired a test keyed on it would have stopped being able to fail."""
    doc = json.loads(json.dumps(payload))
    template_key, template = sorted(payload['cells'].items())[0]
    run_id = 'synthetic-run-20200101'
    doc['runs'][run_id] = dict(payload['runs'][template['run']], measured_at='2020-01-01')
    cell = dict(template, run=run_id, board_quotable=quotable, comparison_allowed=False)
    doc['cells']['synthetic.' + template_key] = cell
    return doc, run_id


def test_a_stale_run_no_board_can_quote_does_not_fail_the_build(payload):
    doc, run_id = _with_synthetic_run(payload, quotable=False)
    assert run_id not in quotable_runs(doc)
    assert not any(run_id in line for line in overdue_runs(doc, datetime.date(2026, 1, 1)))


def test_a_stale_run_a_board_can_quote_still_fails_the_build(payload):
    doc, run_id = _with_synthetic_run(payload, quotable=True)
    assert run_id in quotable_runs(doc)
    assert any(run_id in line for line in overdue_runs(doc, datetime.date(2026, 1, 1)))


def test_every_number_the_docs_reference_is_published(payload):
    cells = payload['cells']
    missing = ['{}: {}'.format(os.path.relpath(path, DOCS_DIR), key)
               for path, key, _ in _references() if key not in cells]
    assert not missing, 'the docs reference numbers pyg-bench does not publish: ' + '; '.join(missing)


def test_every_reference_uses_the_role_its_quotability_allows(payload):
    cells = payload['cells']
    wrong = []
    for path, key, diagnostic in _references():
        cell = cells.get(key)
        if cell is None:
            continue
        quotable = cell['board_quotable'] is True
        if quotable and diagnostic:
            wrong.append('{}: {} is a published result, use :bench:'.format(path, key))
        if not quotable and not diagnostic:
            wrong.append('{}: {} is diagnostic-only, use :bench-diag:'.format(path, key))
    assert not wrong, '; '.join(wrong)


def test_a_board_quotable_cell_that_is_not_comparable_is_rejected(payload, contract):
    broken = json.loads(json.dumps(payload))
    key = sorted(broken['cells'])[0]
    broken['cells'][key]['board_quotable'] = True
    broken['cells'][key]['comparison_allowed'] = False
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'not comparison_allowed' in str(excinfo.value)


def test_a_run_missing_provenance_is_rejected(payload, contract):
    broken = json.loads(json.dumps(payload))
    run_id = sorted(broken['runs'])[0]
    del broken['runs'][run_id]['host']
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert "missing provenance 'host'" in str(excinfo.value)


def test_a_gfql_pagerank_cell_without_measurement_contract_is_rejected(payload, contract):
    broken = json.loads(json.dumps(payload))
    del broken['cells']['pagerank.twitter.gfql_cpu']['measurement_contract']
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'GFQL PageRank cell needs measurement_contract' in str(excinfo.value)


def test_a_gfql_pagerank_cell_rejects_invalid_workload_metadata(payload, contract):
    broken = json.loads(json.dumps(payload))
    metadata = broken['cells']['pagerank.twitter.gfql_cpu']['measurement_contract']
    metadata['pagerank_quantile'] = 1.1
    metadata['source_sha'] = '3fb216dd'
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'measurement_contract.pagerank_quantile must be in (0, 1]' in str(excinfo.value)
    assert 'measurement_contract.source_sha must be a full lowercase Git SHA' in str(excinfo.value)


def test_a_caveated_number_without_its_caveat_is_rejected(payload, contract):
    broken = json.loads(json.dumps(payload))
    key = sorted(broken['cells'])[0]
    broken['cells'][key]['status'] = 'partial'
    broken['cells'][key]['board_quotable'] = False
    broken['cells'][key]['comparison_allowed'] = False
    broken['cells'][key]['disclosures'] = []
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'carries no disclosure' in str(excinfo.value)


def _use(
    key: str,
    diagnostic: bool = False,
    today: typing.Optional[datetime.date] = None,
) -> typing.List[str]:
    """Reference a benchmark key the way a page does, and report what broke.

    Deliberately does not go through Sphinx: the decision lives in the stdlib-only
    module precisely so it is checked in every lane, not just the docs build.
    """
    state = bench.State(bench.load(bench.BENCHMARKS_JSON), today or datetime.date.today())
    bench.check_reference(state, key, 'gfql/example', 1, diagnostic)
    return state.problems


def test_a_key_that_is_not_published_fails_the_build(payload):
    problems = _use('pagerank.twitter.this_was_never_measured')
    assert problems and 'no published benchmark number' in problems[0]


def test_a_published_key_renders_cleanly(payload):
    assert _use(sorted(payload['cells'])[0]) == []


def test_a_number_older_than_the_policy_still_renders(payload):
    """The old hard refusal is reversed; staleness is kept in the data and the build log."""
    oldest = min(
        datetime.datetime.strptime(run['measured_at'], '%Y-%m-%d').date()
        for run in payload['runs'].values())
    much_later = oldest + datetime.timedelta(days=payload['policy']['max_age_days'] + 400)
    assert _use(sorted(payload['cells'])[0], today=much_later) == []


def test_a_diagnostic_only_number_cannot_be_printed_as_a_result(payload):
    diagnostic = [key for key, cell in sorted(payload['cells'].items())
                  if cell['board_quotable'] is not True]
    if not diagnostic:
        pytest.skip('the artifact currently publishes no diagnostic-only cell')
    problems = _use(diagnostic[0])
    assert problems and 'not board-quotable' in problems[0]
    assert _use(diagnostic[0], diagnostic=True) == []


def test_an_artifact_from_another_contract_version_is_rejected(payload, contract):
    broken = json.loads(json.dumps(payload))
    broken['contract_version'] = int(contract['contract_version']) + 1
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'contract_version' in str(excinfo.value)


def _ratio_key(payload: bench.JSONObject) -> str:
    cells = payload['cells']
    assert isinstance(cells, dict)
    return next(
        key for key, cell in sorted(cells.items())
        if isinstance(cell, dict) and cell.get('unit') == 'x')


def test_a_negative_value_is_rejected(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = sorted(broken['cells'])[0]
    broken['cells'][key]['value'] = -1
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'finite non-negative number' in str(excinfo.value)


def test_a_ratio_without_two_distinct_published_operands_is_rejected(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = _ratio_key(payload)
    broken['cells'][key]['operands'] = [key, key]
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'exactly two distinct cell keys' in str(excinfo.value)


def test_a_ratio_over_an_unpublished_operand_is_rejected(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = _ratio_key(payload)
    broken['cells'][key]['operands'][0] = 'missing.operand'
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'operands name unpublished cells' in str(excinfo.value)


def test_a_ratio_across_measurement_profiles_is_rejected(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = _ratio_key(payload)
    operand = broken['cells'][key]['operands'][0]
    broken['cells'][operand]['measurement_profile'] = 'different-profile'
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'share one non-empty measurement_profile' in str(excinfo.value)


def test_a_derived_cell_cannot_be_more_quotable_than_an_operand(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = _ratio_key(payload)
    operand = broken['cells'][key]['operands'][0]
    broken['cells'][operand]['board_quotable'] = False
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'more quotable than an operand' in str(excinfo.value)


def test_a_derived_cell_cannot_be_more_comparable_than_an_operand(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = _ratio_key(payload)
    operand = broken['cells'][key]['operands'][0]
    broken['cells'][operand]['comparison_allowed'] = False
    broken['cells'][operand]['board_quotable'] = False
    broken['cells'][operand]['disclosures'].append('comparison withdrawn')
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'more comparable than an operand' in str(excinfo.value)


def test_operand_disclosures_travel_to_the_derived_cell(
    payload: bench.JSONObject,
    contract: bench.JSONObject,
) -> None:
    broken = json.loads(json.dumps(payload))
    key = _ratio_key(payload)
    operand = broken['cells'][key]['operands'][0]
    broken['cells'][operand]['disclosures'].append('new operand caveat')
    with pytest.raises(bench.BenchDataError) as excinfo:
        bench.reverify(broken, contract)
    assert 'operand disclosure did not travel' in str(excinfo.value)


@pytest.mark.parametrize('dataset', ['twitter', 'gplus'])
def test_pagerank_ratios_use_matched_timings(payload, contract, dataset):
    prefix = f'pagerank.{dataset}.gfql_'
    cells = payload['cells']
    ratio = cells[prefix + 'gpu_vs_gfql_cpu']
    assert ratio['operands'] == [prefix + 'gpu', prefix + 'cpu']
    changed = json.loads(json.dumps(payload))
    changed['cells'][prefix + 'cpu']['run'] = 'filter-pagerank-059-20260904'
    with pytest.raises(bench.BenchDataError, match='PageRank timings must share'):
        bench.reverify(changed, contract)


def test_cross_profile_ratios_stay_unpublished(payload: bench.JSONObject) -> None:
    cells = payload['cells']
    assert isinstance(cells, dict)
    assert 'pagerank.twitter.gfql_cpu_vs_neo4j_gds' not in cells
    assert 'pagerank.twitter.gfql_gpu_vs_neo4j_gds' not in cells
    assert 'pagerank.gplus.gfql_cpu_vs_neo4j_gds' not in cells
    assert 'pagerank.gplus.gfql_gpu_vs_neo4j_gds' not in cells
    assert not any(
        key.startswith('graphbench.') and key.endswith('.polars_vs_kuzu')
        for key in cells
    )


def test_every_chart_matches_the_published_numbers():
    """A chart is a number too.

    The withdrawn figures outlived their withdrawal on this page because they were
    baked into an SVG as glyph paths, where no check could see them. The charts are
    now rendered from the artifact, so this re-renders them and fails on any drift.
    Regenerate with ``python3 docs/source/_ext/gfql_bench_charts.py --write``.
    """
    stale = []
    renders = {
        today: charts.rendered(today=today)
        for today in (datetime.date(2026, 11, 5), datetime.date(2027, 1, 1))
    }
    for name, committed_svg in renders[datetime.date(2026, 11, 5)].items():
        path = charts.chart_path(name)
        if not os.path.exists(path):
            stale.append('{} is missing'.format(name))
            continue
        with open(path, encoding='utf-8') as handle:
            if handle.read() != committed_svg:
                stale.append('{} no longer matches the published numbers'.format(name))
        if renders[datetime.date(2027, 1, 1)][name] != committed_svg:
            stale.append('{} is calendar-dependent'.format(name))
    assert not stale, (
        'Regenerate: python3 docs/source/_ext/gfql_bench_charts.py --write — '
        + '; '.join(stale))


def test_every_chart_draws_only_published_cells(payload):
    """The charts obey the same rule the prose does: published cells, or nothing."""
    referenced = sorted({
        key
        for chart in charts.CHARTS.values()
        for bar in chart.bars
        for key in (bar.value, bar.second, bar.ratio)
        if key is not None})
    assert referenced, 'the charts reference no benchmark cell at all'
    missing = [key for key in referenced if key not in payload['cells']]
    assert not missing, 'charts draw numbers pyg-bench does not publish: ' + '; '.join(missing)


def test_twitter_rounded_times_are_descriptive(payload):
    svg = charts.render('twitter_pipeline.svg', payload)
    assert '975 ms' in svg and '89–103 ms' in svg
    assert '11.7 s' in svg and 'faster' not in svg and '<path' not in svg
    assert 'DGX Spark' in svg and 'NVIDIA L4' not in svg
    assert '0.63.3' not in svg
    for field, value in [('run', 'other'), ('unit', 's'), ('comparison_allowed', True),
                         ('board_quotable', True), ('measurement_profile', 'other'),
                         ('value', 0), ('measurement_contract', {})]:
        changed = json.loads(json.dumps(payload))
        changed['cells']['pagerank.twitter.gfql_cpu_single_2'][field] = value
        with pytest.raises(charts.ChartError):
            charts.render('twitter_pipeline.svg', changed)


def test_twitter_process_medians(payload):
    import statistics

    for bar in charts.CHARTS['twitter_pipeline.svg'].bars[1:]:
        for index, key in enumerate((bar.value, bar.second)):
            cell = payload['cells'][key]
            observation = payload['runs'][cell['run']]['observations'][index]
            assert observation['cell'] == f'timing-{index + 1}'
            assert observation['warmups'] == 2 and len(observation['runs_s']) == 5
            assert statistics.median(observation['runs_s']) == observation['median_s']
            assert round(observation['median_s'] * 1000, cell['decimals']) == cell['value']


def test_twitter_range_rounds_each_endpoint(payload):
    bar = charts.CHARTS['twitter_pipeline.svg'].bars[1]
    changed = json.loads(json.dumps(payload))
    left, right = bar.value, bar.second
    for a, b, expected in [(975.499, 974.501, '975 ms'), (975.501, 974.499, '974–976 ms')]:
        changed['cells'][left]['value'] = a
        changed['cells'][right]['value'] = b
        assert charts.pagerank_time(changed, left, right) == expected
        assert charts.pagerank_time(changed, right, left) == expected
    for invalid in (float('nan'), float('inf'), -1, True):
        changed['cells'][left]['value'] = invalid
        with pytest.raises(charts.ChartError):
            charts.pagerank_time(changed, left, right)


def test_pagerank_notebook_matches_charts(payload):
    # The docs image copies demos into the Sphinx source directory.
    relative = os.path.join('demos', 'gfql', 'benchmark_filter_pagerank_cpu_gpu.ipynb')
    notebook = os.path.join(DOCS_DIR, '..', relative)
    if not os.path.isfile(notebook):
        notebook = os.path.join(SOURCE_DIR, relative)
    with open(notebook, encoding='utf-8') as stream:
        cells = json.load(stream)['cells']
    gpu_call = ('CALL graphistry.cugraph.pagerank.write('
                '{directed: false, params: {alpha: 0.85, max_iter: 100, tol: 1.0e-6}})')
    table = '\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'markdown')
    assert gpu_call in table
    ratio = payload['cells']['pagerank.gplus.gfql_gpu_vs_gfql_cpu']
    assert ratio['comparison_allowed'] is True
    assert bench.format_cell(ratio).replace('x', '×') in table
    for dataset, name in (('Twitter', 'twitter_pipeline.svg'), ('GPlus', 'gplus_pipeline.svg')):
        row, = [line for line in table.splitlines() if line.startswith('| ' + dataset + ' |')]
        edges = row.split('|')[2].strip()
        assert edges + ' edges' in charts.render(name, payload)
        times = [cell.strip().split(' on ')[0] for cell in row.split('|')[3:-1]]
        assert times == [charts.pagerank_time(payload, bar.value, bar.second)
                         for bar in charts.CHARTS[name].bars]
        for text in ('GB10', '2026', 'Dec 31', 'warmups', 'process median', '0.63.4', '56,725'):
            assert text not in table and text not in charts.render(name, payload)
    code = [c for c in cells if c['cell_type'] == 'code']
    example = '\n'.join(''.join(c['source']) for c in code)
    query, = [''.join(c['source']) for c in code if ''.join(c['source']).startswith('result = g.gfql(')]
    for fragment in ('GRAPH g1 = GRAPH {', 'GRAPH g2 = GRAPH {', 'USE g1', 'USE g2',
                     'graphistry.graphblas.pagerank.write', '$degree_cutoff', '$pagerank_quantile'):
        assert fragment in query
    assert example.count('.gfql(') == 1
    assert 'WHERE n.pagerank >= nodeQuantile(n.pagerank, $pagerank_quantile)' in query
    assert 'pagerank_quantile = 0.99' in example
    assert 'two GFQL calls' in table and 'one GFQL call' in table
    # GitHub prefers SVG but strips its stylesheet. Pin each PNG together with
    # its rendered source so changing either requires checking the new preview.
    images = [out['data'] for c in code for out in c['outputs'] if 'data' in out]
    assert len(images) == 2
    for image, name, digest in zip(images, ('twitter_pipeline.svg', 'gplus_pipeline.svg'), (
        '59551699ce9e4a45f7e55ad90af84d0bff1da3c7cb8140f263121561931c36a1',
        '40eab4f08e8c9bac4ca496f25208dada571a4605d234323f0146add08cc60d76',
    )):
        assert set(image) == {'image/png'}
        raster = base64.b64decode(''.join(image['image/png']))
        source = charts.render(name, payload).encode()
        assert hashlib.sha256(source + raster).hexdigest() == digest


def test_pagerank_navigation_scope():
    # A doc role may wrap between title and target. A toctree title
    # occupies one indented line without backticks.
    role = re.compile(r':doc:`([^`]+)`')
    entry = re.compile(r'^[ \t]+([^`<>\n]+<[^<>\n]+>)[ \t]*$', re.MULTILINE)
    target = re.compile(r'(?:^|<)(?:[^<>\s]*/)?benchmark_filter_pagerank>?$')
    roles, entries = set(), set()
    misleading = []
    for path in _rst_sources():
        with open(path, encoding='utf-8') as stream:
            text = stream.read()
        for pattern, pages in ((role, roles), (entry, entries)):
            for link in pattern.findall(text):
                label = ' '.join(link.split())
                if target.search(label):
                    page = os.path.relpath(path, SOURCE_DIR).replace(os.sep, '/')
                    pages.add(page)
                    if 'speedup' in label.lower():
                        misleading.append((page, label))
    assert not misleading, misleading
    assert 'gfql/index.rst' in entries
    assert {'gfql/index.rst', 'gfql/overview.rst', 'gfql/perf/index.rst',
            'gfql/performance.rst'} <= roles


def test_a_chart_over_an_unpublished_cell_fails(payload):
    """The failure the SVGs needed and did not have."""
    broken = json.loads(json.dumps(payload))
    name = sorted(charts.CHARTS)[0]
    drawn = next(bar.value for bar in charts.CHARTS[name].bars if bar.value)
    del broken['cells'][drawn]
    with pytest.raises(charts.ChartError) as excinfo:
        charts.render(name, broken)
    assert 'does not publish' in str(excinfo.value)


def _gf_payload(payload, kernel=True, gpu=True):
    """A copy of the vendored artifact carrying a synthetic GraphFrames ladder for lj."""
    synthetic = json.loads(json.dumps(payload))
    for key in [k for k in synthetic['cells'] if k.startswith('graphframes')]:
        del synthetic['cells'][key]  # the synthetic ladder replaces any vendored one
    run = 'graphframes-ladder-test'
    synthetic['runs'][run] = dict(next(iter(payload['runs'].values())))

    def cell(key, value, unit='ms', **extra):
        base = {'run': run, 'workload': key, 'engine': 'x',
                'measurement_profile': 'graphframes-tasks-warm-resident', 'value': value,
                'unit': unit, 'decimals': 1, 'status': 'ok', 'comparison_allowed': True,
                'board_quotable': True, 'disclosures': []}
        base.update(extra)
        synthetic['cells'][key] = base

    for task, cpu, gf in (('filter', 2.0, 90.0), ('hop1', 200.0, 1400.0),
                          ('pagerank', 3000.0, 16000.0)):
        cell('graphframes.lj.{}.gfql_polars'.format(task), cpu)
        cell('graphframes.lj.{}.graphframes'.format(task), gf)
        cell('graphframes.lj.{}.gfql_polars_vs_graphframes'.format(task), gf / cpu, 'x')
        if gpu:
            cell('graphframes.lj.{}.gfql_polars_gpu'.format(task), cpu / 2)
    if kernel:
        cell('graphframes.lj.pagerank.gfql_polars_kernel', 2100.0, status='ok',
             comparison_allowed=False, board_quotable=False)
    return synthetic


def test_graphframes_charts_are_skipped_until_the_ladder_is_published(payload):
    if charts.gf_published(payload):
        pytest.skip('the vendored artifact publishes the ladder')
    assert not any(name in charts.rendered(payload) for name in charts.GF_CHARTS)


def test_graphframes_chart_shades_the_kernel_inside_the_query_bar(payload):
    svg = charts.render_graphframes('livejournal_tasks.svg', _gf_payload(payload))
    assert '3000.0 ms' in svg and '(solver 2100.0 ms)' in svg
    assert 'opacity="0.4"' in svg, 'the query bar is drawn light behind the solid kernel bar'
    assert '5.3x faster than GraphFrames' in svg
    assert 'solid part is the solver alone' in svg
    # Orkut has no synthetic cells: its chart refuses rather than drawing an empty frame.
    with pytest.raises(charts.ChartError, match='draws no published cell'):
        charts.render_graphframes('orkut_tasks.svg', _gf_payload(payload))


def test_graphframes_chart_draws_diagnostic_prefix_cells_lighter_and_labelled(payload):
    synthetic = _gf_payload(payload, gpu=False)
    cell = dict(synthetic['cells']['graphframes.lj.filter.gfql_polars'])
    cell.update({'value': 27.0, 'board_quotable': False, 'comparison_allowed': False})
    synthetic['cells']['graphframes_059.lj.hop2.gfql_polars'] = cell
    svg = charts.render_graphframes('livejournal_tasks.svg', synthetic)
    assert '27.0 ms' in svg and charts.GF_DIAG_NOTE in svg
    assert 'released code with #2023' in svg
    assert svg.count('not measured') == 3 + 2  # GPU on three tasks + hop2 GPU/GraphFrames


def test_graphframes_chart_marks_an_unmeasured_system_without_a_bar(payload):
    svg = charts.render_graphframes('livejournal_tasks.svg', _gf_payload(payload, gpu=False))
    assert svg.count('not measured') == 3 + 3  # GPU on three tasks + hop2 for all three
    assert 'opacity="0.4"' in svg


def test_graphframes_chart_refuses_a_kernel_above_its_query(payload):
    synthetic = _gf_payload(payload)
    synthetic['cells']['graphframes.lj.pagerank.gfql_polars_kernel']['value'] = 3000.1
    with pytest.raises(charts.ChartError, match='exceeds its query time'):
        charts.render_graphframes('livejournal_tasks.svg', synthetic)


def test_graphframes_charts_draw_only_published_cells(payload):
    if not charts.gf_published(payload):
        pytest.skip('the vendored artifact publishes no ladder yet')
    keys = charts.gf_cell_keys(payload)
    assert keys and all(key in payload['cells'] for key in keys)


def test_the_chart_renderer_stays_importable_without_sphinx():
    with open(os.path.join(SOURCE_DIR, '_ext', 'gfql_bench_charts.py'), encoding='utf-8') as f:
        source = f.read()
    for forbidden in ('docutils', 'sphinx', 'matplotlib'):
        assert 'import {}'.format(forbidden) not in source


def test_the_rules_module_stays_importable_without_sphinx():
    """CI caught the first draft: the rules lived in the docutils module, so the
    minimal lane could not import them and the whole gate ran in one job."""
    with open(os.path.join(SOURCE_DIR, '_ext', 'gfql_bench_data.py'), encoding='utf-8') as f:
        source = f.read()
    for forbidden in ('docutils', 'sphinx'):
        assert 'import {}'.format(forbidden) not in source
        assert 'from {}'.format(forbidden) not in source


def _tally_payload(**cells: float) -> bench.JSONObject:
    """A minimal artifact: one run, ms cells under ``gb.<q>.<engine>``, all quotable."""
    out_cells: bench.JSONObject = {}
    for name, value in cells.items():
        query, engine = name.split("__")
        out_cells[f"gb.{query}.{engine}"] = {
            "run": "r", "workload": "w", "engine": engine, "measurement_profile": "p",
            "value": value, "unit": "ms", "decimals": 2, "status": "ok",
            "comparison_allowed": True, "board_quotable": True, "disclosures": [],
        }
    return {
        "policy": {"max_age_days": 60},
        "runs": {"r": {"measured_at": datetime.date.today().isoformat(),
                       "pygraphistry_commit": "0123456789ab"}},
        "cells": out_cells,
    }


def test_a_stale_number_renders_as_the_number_alone(monkeypatch):
    pytest.importorskip('sphinx')
    extension = importlib.import_module('gfql_bench')
    payload = _tally_payload(q1__polars=1.0, q1__kuzu=2.0)
    payload['policy']['remeasure_issue'] = REMEASURE_ISSUE
    payload['policy']['max_compute_commit_drift'] = 12
    monkeypatch.setattr(bench, 'compute_commit_drift', lambda commit, repo_root=None: 274)
    state = bench.State(payload, datetime.date.today())
    logged = []
    monkeypatch.setattr(extension, '_state', lambda: state)
    monkeypatch.setattr(extension.logger, 'info', lambda message, *args: logged.append(message % args))
    monkeypatch.setattr(extension.logger, 'warning', lambda message, *args: pytest.fail(message % args))
    inliner = types.SimpleNamespace(document=types.SimpleNamespace(settings=types.SimpleNamespace(env=types.SimpleNamespace(docname='doc'))))
    role = extension._bench_role(diagnostic=False)
    for key in ('gb.q1.polars', 'gb.q1.kuzu'):
        nodes, messages = role('bench', key, key, 1, inliner)
        assert [node.astext() for node in nodes] == [bench.format_cell(state.payload['cells'][key])] and messages == []
    assert len(logged) == 1 and 'stale run r' in logged[0] and REMEASURE_ISSUE in logged[0]
    assert state.stale_keys == {'gb.q1.polars', 'gb.q1.kuzu'}


def test_tally_counts_strict_wins_and_registers_every_cell_it_read():
    state = bench.State(_tally_payload(
        q1__polars=1.0, q1__kuzu=2.0,
        q2__polars=2.0, q2__kuzu=2.0,
        q3__polars=3.0, q3__kuzu=1.0), datetime.date.today())
    assert bench.tally(state, "gb", "polars", "kuzu", "doc", 1) == (1, 3)
    assert state.problems == []
    assert sorted(state.refs["doc"]) == sorted([
        "gb.q1.polars", "gb.q1.kuzu", "gb.q2.polars", "gb.q2.kuzu", "gb.q3.polars", "gb.q3.kuzu"])
    assert bench.format_tally(1, 3) == "1 of 3"
    assert bench.format_tally(3, 3) == "all"
    assert bench.format_tally(0, 3) == "none"
    assert bench.format_tally(0, 0) == "0 of 0"


def test_tally_with_no_quotable_pair_is_a_recorded_problem():
    state = bench.State(_tally_payload(q1__polars=1.0), datetime.date.today())
    assert bench.tally(state, "gb", "polars", "kuzu", "doc", 7) is None
    assert any("bench-tally" in problem for problem in state.problems)


def test_a_run_that_drifted_past_the_policy_still_renders(monkeypatch):
    payload = _tally_payload(q1__polars=1.0, q1__kuzu=2.0)
    payload["policy"]["max_compute_commit_drift"] = 12
    payload["policy"]["remeasure_issue"] = REMEASURE_ISSUE
    monkeypatch.setattr(bench, "compute_commit_drift", lambda commit, repo_root=None: 274)
    state = bench.State(payload, datetime.date.today())
    bench.check_reference(state, "gb.q1.polars", "doc", 1, diagnostic=False)
    assert "gb.q1.polars" in state.stale_keys
    assert state.problems == []

    payload["policy"]["drift_waivers"] = {"r": "release re-measurement tracked"}
    waived = bench.State(payload, datetime.date.today())
    bench.check_reference(waived, "gb.q1.polars", "doc", 1, diagnostic=False)
    assert "gb.q1.polars" not in waived.stale_keys
    assert waived.problems == []


def test_unknown_drift_never_fails_the_build(monkeypatch):
    payload = _tally_payload(q1__polars=1.0, q1__kuzu=2.0)
    payload["policy"]["max_compute_commit_drift"] = 12
    monkeypatch.setattr(bench, "compute_commit_drift", lambda commit, repo_root=None: None)
    state = bench.State(payload, datetime.date.today())
    bench.check_reference(state, "gb.q1.polars", "doc", 1, diagnostic=False)
    assert state.problems == []


def test_compute_commit_drift_rejects_a_malformed_commit():
    assert bench.compute_commit_drift("not a sha") is None


def test_every_vendored_run_is_within_drift_policy_or_waived():
    """The shipping artifact's own runs, against this checkout (skips on shallow clones)."""
    state = bench.load_state()
    limit = state.max_compute_commit_drift
    assert isinstance(limit, int)
    over = []
    for run_id in sorted(state.runs):
        drift = state.drift(run_id)
        if drift is not None and drift > limit and run_id not in state.drift_waivers:
            over.append((run_id, drift))
    assert not over, f"runs past max_compute_commit_drift={limit} without a waiver: {over}"


def test_every_bench_provenance_names_a_published_run(payload):
    """THE REPUBLICATION PIN: ``bench-provenance`` names run ids as literal text, so a
    republished board silently orphans them. Six were stale at once when GraphBench moved to
    the shipped tree, and the only thing that caught it was a full docs build in CI."""
    import glob
    import os
    import re
    runs = set(payload['runs'])
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'source')
    stale = []
    for pattern in ('**/*.rst', '**/*.md'):
        for path in glob.glob(os.path.join(source, pattern), recursive=True):
            with open(path, encoding='utf-8') as handle:
                for number, line in enumerate(handle, 1):
                    match = re.search(r'\.\.\s+bench-provenance::\s*(.+)', line)
                    if not match:
                        continue
                    for run_id in match.group(1).split():
                        if run_id not in runs:
                            stale.append('{}:{}: {}'.format(
                                os.path.relpath(path, source), number, run_id))
    assert stale == [], 'bench-provenance names runs absent from the artifact: {}'.format(stale)


def test_the_snb_summary_sentences_match_the_published_rankings(payload):
    """The overview and performance pages name the one SNB row GFQL Polars does not win; the rows and columns are the page's own tables."""
    def page(name):
        with open(os.path.join(SOURCE_DIR, 'gfql', name), encoding='utf-8') as handle:
            return handle.read()

    boards = re.findall(r'\.\. bench-board:: (snb\.\w+)\n\s+:rows: (\S+)\n\s+:columns: (.+)', page('performance.rst'))
    rankings, exceptions = 0, []
    for board, rows, columns in boards:
        keys = [column.split('=')[0].strip() for column in columns.split(',')]
        for row in rows.split(','):
            values = {key: payload['cells'].get('{}.{}.{}'.format(board, row, key), {}).get('value') for key in keys}
            numbers = {key: value for key, value in values.items() if isinstance(value, (int, float))}
            winners = [key for key, value in numbers.items() if value == min(numbers.values())]
            rankings += 1
            if winners != ['gfql_polars_idx']:
                exceptions.append((board, row, winners))
    assert rankings == 10 and exceptions == [('snb.sf01', 'recent_replies', ['neo4j'])]

    overview, performance = (' '.join(page(name).split()) for name in ('overview.rst', 'performance.rst'))
    assert 'except one: recent replies at SF 0.1, where Neo4j is faster' in overview
    assert 'fastest in every row of the two SNB tables except one. For recent replies at SF 0.1, Neo4j took' in performance
    assert not re.search(r'with one tie|are level', overview + performance)


def test_graphframes_ratios_agree_with_their_own_times(payload):
    """A chart takes "faster" or "slower" from the published ratio, so a ratio left behind by a changed time must not pass."""
    cells, checked = payload['cells'], 0
    for key, cell in cells.items():
        if not key.endswith('_vs_graphframes'):
            continue
        stem, system = key.rsplit('.', 1)
        value = cells[stem + '.' + system[:-len('_vs_graphframes')]]['value']
        base = cells[stem + '.graphframes']['value']
        assert abs(cell['value'] - base / value) <= 0.05 + 0.01 * cell['value'], key  # ratios and times are each rounded
        checked += 1
    assert checked


def _ratio(value):
    return {'value': value, 'decimals': 1, 'unit': 'x', 'status': 'ok'}


@pytest.mark.parametrize('ms,baseline', [(66.6, 66.1), (66.1, 66.6)])
def test_a_ratio_that_reads_one_claims_neither_faster_nor_slower(ms, baseline):
    assert charts._gf_ratio_text(_ratio(1.0), ms, baseline) == '1.0x vs GraphFrames'


def test_equal_published_times_are_the_same_time_and_a_visible_ratio_keeps_its_direction():
    assert charts._gf_ratio_text(_ratio(1.0), 66.1, 66.1) == 'same time as GraphFrames'
    assert charts._gf_ratio_text(_ratio(1.1), 57.7, 66.1) == '1.1x faster than GraphFrames'
    assert charts._gf_ratio_text(_ratio(0.8), 4277.8, 3632.2) == '0.8x, slower'


def test_committed_charts_give_a_ratio_that_reads_one_neither_word(payload):
    """Driven by the data, so a re-measured board stays checkable: wherever a ratio against GraphFrames reads 1.0x, the chart says
    "1.0x vs GraphFrames", and no chart ever calls a 1.0x faster or slower."""
    cells = payload['cells']
    for name, chart in charts.GF_CHARTS.items():
        with open(os.path.join(SOURCE_DIR, 'gfql', '_static', 'graphframes', name), encoding='utf-8') as handle:
            drawn = handle.read()
        assert '1.0x faster' not in drawn and '1.0x, slower' not in drawn, name
        prefix = 'graphframes.{}.'.format(chart.dataset)
        for key, cell in cells.items():
            if key.startswith(prefix) and key.endswith('_vs_graphframes') and cell['value'] == 1:
                gfql, rival = (cells[o]['value'] for o in cell['operands'])
                if gfql != rival:
                    assert '1.0x vs GraphFrames<' in drawn, '{}: {}'.format(name, key)


@pytest.mark.parametrize('name', sorted(charts.GF_CHARTS))
def test_graphframes_chart_labels_end_inside_the_chart(name):
    """No browser here: the width of a bar label or footnote is estimated at 6.3 px a character plus its gaps, just above what Chrome draws
    them at (median 6.0). Titles are set larger and are not covered."""
    with open(os.path.join(SOURCE_DIR, 'gfql', '_static', 'graphframes', name), encoding='utf-8') as handle:
        chart = handle.read()
    too_long = []
    for x, inner in re.findall(r'<text[^>]* x="([0-9.]+)"[^>]*>(.*?)</text>', chart):
        gaps = sum(int(d) for d in re.findall(r' dx="(\d+)"', inner))
        text = re.sub(r'<[^>]+>', '', inner)
        if ('<tspan class="n">' in inner or text.startswith('Bars ')) and float(x) + gaps + 6.3 * len(text) > charts.WIDTH:
            too_long.append(text)
    assert not too_long, 'past the right edge of {}: {}'.format(name, too_long)


def test_the_recent_replies_sentence_names_each_system_beside_its_own_number():
    """Both bench roles in place: swapped or borrowed roles would still render a sentence, with each system given the other's time."""
    with open(os.path.join(SOURCE_DIR, 'gfql', 'performance.rst'), encoding='utf-8') as handle:
        page = ' '.join(handle.read().split())
    assert ('For recent replies at SF 0.1, Neo4j took :bench:`snb.sf01.recent_replies.neo4j` and GFQL Polars took '
            ':bench:`snb.sf01.recent_replies.gfql_polars_idx`.') in page


def test_graphframes_charts_link_to_their_own_file():
    """A :width: makes Sphinx wrap an image in a link to the file, so a chart shrunk on a narrow screen can be opened on its own."""
    folder = os.path.join(SOURCE_DIR, 'gfql')
    with open(os.path.join(folder, 'benchmark_graphframes.rst'), encoding='utf-8') as handle:
        images = re.findall(r'^\.\. image:: (_static/graphframes/\w+_tasks\.svg)\n((?:[ \t]+:.*\n)+)', handle.read(), re.M)
    assert len(images) == 3
    for path, options in images:
        with open(os.path.join(folder, path), encoding='utf-8') as handle:
            width = re.search(r'<svg[^>]*\swidth="(\d+)"', handle.read()).group(1)
        assert re.search(r'^\s+:width: %spx$' % width, options, re.M), path


def test_pagerank_times_render_without_hover_annotations(monkeypatch, payload):
    pytest.importorskip('sphinx')
    extension = importlib.import_module('gfql_bench')
    state = bench.State(payload, datetime.date.today())
    monkeypatch.setattr(extension, '_state', lambda: state)
    env = types.SimpleNamespace(docname='gfql/benchmark_filter_pagerank')
    settings = types.SimpleNamespace(env=env)
    inliner = types.SimpleNamespace(document=types.SimpleNamespace(settings=settings))
    for role, key, expected in (
        (extension._bench_role(False), 'pagerank.gplus.gfql_gpu', '2.72 s'),
        (extension._bench_role(False), 'pagerank.gplus.gfql_gpu_vs_gfql_cpu', '12.7x'),
    ):
        nodes, messages = role('bench', key, key, 1, inliner)
        assert messages == [] and len(nodes) == 1
        assert isinstance(nodes[0], extension.nodes.literal)
        assert nodes[0].astext() == expected
    assert not state.problems


def test_pagerank_table_uses_chart_times_and_checks_both_observations(monkeypatch, payload):
    pytest.importorskip('sphinx')
    extension = importlib.import_module('gfql_bench')
    state = bench.State(payload, datetime.date.today())
    monkeypatch.setattr(extension, '_state', lambda: state)
    env = types.SimpleNamespace(docname='gfql/benchmark_filter_pagerank')
    settings = types.SimpleNamespace(env=env)
    inliner = types.SimpleNamespace(document=types.SimpleNamespace(settings=settings))
    with open(os.path.join(SOURCE_DIR, 'gfql', 'benchmark_filter_pagerank.rst'), encoding='utf-8') as f:
        page = f.read()
    keys = re.findall(r':pagerank-time:`([^`]+)`', page)
    bars = [bar for chart in charts.CHARTS.values() for bar in chart.bars]
    assert keys == [bar.value for bar in bars]
    times = []
    for key in keys:
        nodes, messages = extension._pagerank_time_role('pagerank-time', key, key, 1, inliner)
        assert not messages
        times.append(nodes[0].astext())
    assert times == ['11.7 s', '975 ms', '89–103 ms', '354 s', '34.5 s', '2.72 s']
    assert state.refs[env.docname] == [k for bar in bars for k in (bar.value, bar.second) if k]
    assert not state.problems


def test_pagerank_medians_and_selected_ids(payload):
    import statistics

    run = 'filter-pagerank-0631-20261229'
    with open(os.path.join(SOURCE_DIR, '_data', run + '.json'), encoding='utf-8') as f:
        receipts = json.load(f)
    for dataset in ('twitter', 'gplus'):
        prefix = f'pagerank.{dataset}.gfql_'
        cpu, gpu = (receipts[prefix + device] for device in ('cpu', 'gpu'))
        speedup = statistics.median(cpu['samples']) / statistics.median(gpu['samples'])
        assert payload['cells'][prefix + 'gpu_vs_gfql_cpu']['value'] == round(speedup, 1)
        assert cpu['selected_sha256'] == gpu['selected_sha256']
        assert cpu['counts'] == gpu['counts']
        for device in ('cpu', 'gpu'):
            key = prefix + device
            cell = payload['cells'][key]
            assert cell['run'] == run
            samples = receipts[key]['samples']
            assert len(samples) == 5 and min(samples) > 0
            assert cell['decimals'] == 2
            assert cell['value'] == round(statistics.median(samples), 2)
