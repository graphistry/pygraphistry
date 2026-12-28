"""Load and re-verify the benchmark artifact pyg-bench publishes.

Deliberately stdlib-only. The Sphinx extension in ``gfql_bench.py`` needs docutils;
the contract re-verification, the staleness rule and the point-of-use decision must
not, or they would run in exactly one CI lane and be invisible everywhere else.

``docs/source/_data/gfql_benchmarks.json`` is a vendored copy of pyg-bench's
``published/docs-numbers.json``; ``gfql_benchmarks.contract.json`` is a vendored copy
of the contract it promises to satisfy. pyg-bench checks those promises before it
publishes. This checks them again, from the contract *document*, with an
implementation that does not import that repository - a shared library would fail
identically on both sides of the boundary and prove nothing.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import subprocess
import typing

#: A decoded JSON document.
JSONValue = typing.Union[
    None,
    bool,
    int,
    float,
    str,
    typing.List["JSONValue"],
    typing.Dict[str, "JSONValue"],
]
JSONObject = typing.Dict[str, JSONValue]

#: ``_ext`` and ``_data`` are siblings under ``docs/source``.
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '_data')
BENCHMARKS_JSON = os.path.join(DATA_DIR, 'gfql_benchmarks.json')
CONTRACT_JSON = os.path.join(DATA_DIR, 'gfql_benchmarks.contract.json')


class BenchDataError(Exception):
    """The vendored artifact cannot be trusted; nothing may render from it."""


def _obj(value: JSONValue, where: str) -> JSONObject:
    if not isinstance(value, dict):
        raise BenchDataError('{}: expected an object'.format(where))
    return value


def _strings(value: JSONValue, where: str) -> typing.List[str]:
    if not isinstance(value, list):
        raise BenchDataError('{}: expected an array of strings'.format(where))
    out: typing.List[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise BenchDataError('{}: entries must be non-empty strings'.format(where))
        out.append(item)
    return out


def load(path: str) -> JSONObject:
    if not os.path.exists(path):
        raise BenchDataError(
            '{} is missing. It is a vendored copy of pyg-bench '
            'published/docs-numbers.json.'.format(path))
    with open(path, encoding='utf-8') as handle:
        return _obj(json.load(handle), path)


def reverify(payload: JSONObject, contract: JSONObject) -> None:
    """Check the artifact against the contract document, before anything renders."""
    problems: typing.List[str] = []

    expected_version = contract.get('contract_version')
    if payload.get('contract_version') != expected_version:
        problems.append(
            'contract_version {!r} but this repository vendors contract {!r}'.format(
                payload.get('contract_version'), expected_version))

    for field in _strings(contract.get('top_level_required'), 'contract.top_level_required'):
        if field not in payload:
            problems.append('artifact is missing {!r}'.format(field))

    policy = payload.get('policy')
    if not isinstance(policy, dict):
        problems.append('policy: expected an object')
        policy = {}
    for field in _strings(contract.get('policy_required'), 'contract.policy_required'):
        if field not in policy:
            problems.append('policy is missing {!r}'.format(field))

    run_required = _strings(contract.get('run_required'), 'contract.run_required')
    cell_required = _strings(contract.get('cell_required'), 'contract.cell_required')
    statuses = _strings(contract.get('cell_status'), 'contract.cell_status')
    units = _strings(contract.get('cell_unit'), 'contract.cell_unit')
    key_re = re.compile(str(contract.get('key_pattern')))
    gfql_pagerank_key_re = re.compile(str(contract.get('gfql_pagerank_key_pattern')))
    gfql_measurement_contract_required = _strings(
        contract.get('gfql_measurement_contract_required'),
        'contract.gfql_measurement_contract_required')
    date_re = re.compile(str(contract.get('date_pattern')))
    max_decimals = contract.get('max_decimals')
    if not isinstance(max_decimals, int) or isinstance(max_decimals, bool):
        raise BenchDataError('contract.max_decimals must be an integer')

    runs = payload.get('runs')
    if not isinstance(runs, dict):
        problems.append('runs: expected an object')
        runs = {}
    for run_id in sorted(runs):
        run = runs[run_id]
        if not isinstance(run, dict):
            problems.append('runs.{}: expected an object'.format(run_id))
            continue
        for field in run_required:
            if field not in run:
                problems.append('runs.{}: missing provenance {!r}'.format(run_id, field))
        measured_at = run.get('measured_at')
        if not isinstance(measured_at, str) or not date_re.match(measured_at):
            problems.append('runs.{}: measured_at is not a date'.format(run_id))

    cells = payload.get('cells')
    if not isinstance(cells, dict):
        problems.append('cells: expected an object')
        cells = {}
    if not cells:
        problems.append('cells: the artifact publishes nothing')
    for key in sorted(cells):
        cell = cells[key]
        if not isinstance(cell, dict):
            problems.append('cells.{}: expected an object'.format(key))
            continue
        if not key_re.match(key):
            problems.append('cells.{}: key does not match the published pattern'.format(key))
        missing = [field for field in cell_required if field not in cell]
        if missing:
            problems.append('cells.{}: missing {}'.format(key, ', '.join(sorted(missing))))
            continue
        if cell['run'] not in runs:
            problems.append('cells.{}: run {!r} has no provenance'.format(key, cell['run']))
        if cell['status'] not in statuses:
            problems.append('cells.{}: unknown status {!r}'.format(key, cell['status']))
        if cell['unit'] not in units:
            problems.append('cells.{}: unknown unit {!r}'.format(key, cell['unit']))
        if not isinstance(cell['engine'], str) or not cell['engine']:
            problems.append('cells.{}: engine is not named'.format(key))
        profile = cell['measurement_profile']
        if not isinstance(profile, str) or not profile:
            problems.append('cells.{}: measurement_profile is not named'.format(key))
        quotable = cell['board_quotable']
        comparable = cell['comparison_allowed']
        if not isinstance(quotable, bool) or not isinstance(comparable, bool):
            problems.append('cells.{}: quotability flags must be booleans'.format(key))
            continue
        disclosures = cell['disclosures']
        if not isinstance(disclosures, list):
            problems.append('cells.{}: disclosures must be an array'.format(key))
            disclosures = []
        elif any(not isinstance(item, str) or not item for item in disclosures):
            problems.append(
                'cells.{}: disclosures must contain non-empty strings'.format(key))
        if quotable and not comparable:
            problems.append('cells.{}: board_quotable but not comparison_allowed'.format(key))
        if quotable and cell['status'] != 'ok':
            problems.append('cells.{}: board_quotable with status {!r}'.format(key, cell['status']))
        if (cell['status'] != 'ok' or not comparable) and not disclosures:
            problems.append('cells.{}: caveated but carries no disclosure'.format(key))
        if cell['unit'] == 'x' and not comparable:
            problems.append('cells.{}: a ratio over figures never established as comparable'.format(key))
        if gfql_pagerank_key_re.match(key):
            metadata = cell.get('measurement_contract')
            if not isinstance(metadata, dict):
                problems.append('cells.{}: GFQL PageRank cell needs measurement_contract'.format(key))
            else:
                missing_metadata = [
                    field for field in gfql_measurement_contract_required
                    if field not in metadata
                ]
                if missing_metadata:
                    problems.append(
                        'cells.{}: measurement_contract is missing {}'.format(
                            key, ', '.join(sorted(missing_metadata))))
                for field in ('degree_quantile', 'pagerank_quantile'):
                    quantile = metadata.get(field)
                    if (isinstance(quantile, bool) or not isinstance(quantile, (int, float))
                            or not math.isfinite(float(quantile)) or not 0 < float(quantile) <= 1):
                        problems.append(
                            'cells.{}: measurement_contract.{} must be in (0, 1]'.format(
                                key, field))
                if not isinstance(metadata.get('directed'), bool):
                    problems.append(
                        'cells.{}: measurement_contract.directed must be a boolean'.format(key))
                source_sha = metadata.get('source_sha')
                if not isinstance(source_sha, str) or not re.fullmatch(r'[0-9a-f]{40}', source_sha):
                    problems.append(
                        'cells.{}: measurement_contract.source_sha must be a full lowercase Git SHA'.format(key))
        value = cell['value']
        decimals = cell['decimals']
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or value < 0):
            problems.append('cells.{}: value is not a finite non-negative number'.format(key))
            continue
        if not isinstance(decimals, int) or isinstance(decimals, bool) or not 0 <= decimals <= max_decimals:
            problems.append('cells.{}: decimals out of range'.format(key))
            continue
        if round(float(value), decimals) != float(value):
            problems.append('cells.{}: value is not rounded to its own decimals'.format(key))

    # Derived-cell checks intentionally run after every cell's local shape was checked:
    # a ratio may name a cell that sorts after it, and key order must not change trust.
    for key in sorted(cells):
        cell = cells[key]
        if not isinstance(cell, dict):
            continue
        has_operands = 'operands' in cell
        if cell.get('unit') != 'x' and not has_operands:
            continue
        raw_operands = cell.get('operands')
        if not isinstance(raw_operands, list):
            problems.append('cells.{}: operands must be an array'.format(key))
            continue
        operand_keys: typing.List[str] = []
        for raw_operand in raw_operands:
            if isinstance(raw_operand, str) and raw_operand:
                operand_keys.append(raw_operand)
        if len(operand_keys) != 2 or len(raw_operands) != 2 or len(set(operand_keys)) != 2:
            problems.append(
                'cells.{}: operands must be exactly two distinct cell keys'.format(key))
            continue
        operand_cells: typing.List[JSONObject] = []
        missing_operands: typing.List[str] = []
        for operand_key in operand_keys:
            operand = cells.get(operand_key)
            if isinstance(operand, dict):
                operand_cells.append(operand)
            else:
                missing_operands.append(operand_key)
        if missing_operands:
            problems.append(
                'cells.{}: operands name unpublished cells {}'.format(
                    key, ', '.join(sorted(missing_operands))))
            continue

        raw_profiles = [cell.get('measurement_profile')] + [
            operand.get('measurement_profile') for operand in operand_cells
        ]
        profiles = [
            profile for profile in raw_profiles
            if isinstance(profile, str) and profile
        ]
        if len(profiles) != 3 or len(set(profiles)) != 1:
            problems.append(
                'cells.{}: ratio and operands must share one non-empty '
                'measurement_profile'.format(key))

        if cell.get('board_quotable') is True and any(
                operand.get('board_quotable') is not True for operand in operand_cells):
            problems.append(
                'cells.{}: derived cell is more quotable than an operand'.format(key))
        if cell.get('comparison_allowed') is True and any(
                operand.get('comparison_allowed') is not True for operand in operand_cells):
            problems.append(
                'cells.{}: derived cell is more comparable than an operand'.format(key))

        derived_disclosures = cell.get('disclosures')
        if not isinstance(derived_disclosures, list):
            continue
        for operand in operand_cells:
            operand_disclosures = operand.get('disclosures')
            if not isinstance(operand_disclosures, list):
                continue
            for disclosure in operand_disclosures:
                if disclosure not in derived_disclosures:
                    problems.append(
                        'cells.{}: operand disclosure did not travel to derived cell'.format(
                            key))

    if problems:
        raise BenchDataError(
            '{} breaks the data contract vendored at {}:\n  {}'.format(
                BENCHMARKS_JSON, CONTRACT_JSON, '\n  '.join(problems)))


class State:
    """Loaded once per build: the data, the clock, and the problems found."""

    def __init__(self, payload: JSONObject, today: datetime.date) -> None:
        self.payload = payload
        self.today = today
        self.problems: typing.List[str] = []
        self.refs: typing.Dict[str, typing.List[str]] = {}
        self.provenance: typing.Dict[str, typing.List[str]] = {}
        self.disclosed: typing.List[str] = []
        self.stale_keys: typing.Set[str] = set()
        self.stale_runs_logged: typing.Set[str] = set()

        policy = _obj(payload.get('policy'), 'policy')
        max_age = policy.get('max_age_days')
        self.max_age_days = max_age if isinstance(max_age, int) and not isinstance(max_age, bool) else 0
        drift = policy.get('max_compute_commit_drift')
        self.max_compute_commit_drift = (
            drift if isinstance(drift, int) and not isinstance(drift, bool) else None)
        remeasure = policy.get('remeasure_issue')
        self.remeasure_issue = remeasure if isinstance(remeasure, str) and remeasure else None
        waivers = policy.get('drift_waivers')
        self.drift_waivers: typing.Dict[str, str] = {
            run_id: reason for run_id, reason in (waivers.items() if isinstance(waivers, dict) else [])
            if isinstance(reason, str) and reason}
        self.drift_by_run: typing.Dict[str, typing.Optional[int]] = {}
        self.cells = _obj(payload.get('cells'), 'cells')
        self.runs = _obj(payload.get('runs'), 'runs')

    def fail(self, message: str) -> None:
        self.problems.append(message)

    def forget(self, docname: str) -> None:
        self.refs.pop(docname, None)
        self.provenance.pop(docname, None)
        if docname in self.disclosed:
            self.disclosed.remove(docname)

    def cell(self, key: str) -> typing.Optional[JSONObject]:
        raw = self.cells.get(key)
        return raw if isinstance(raw, dict) else None

    def run(self, run_id: str) -> typing.Optional[JSONObject]:
        raw = self.runs.get(run_id)
        return raw if isinstance(raw, dict) else None

    def drift(self, run_id: str) -> typing.Optional[int]:
        """Compute-commit drift of a run, computed once per build; None when unknowable."""
        if run_id not in self.drift_by_run:
            run = self.run(run_id)
            commit = run.get('pygraphistry_commit') if run is not None else None
            self.drift_by_run[run_id] = (
                compute_commit_drift(commit) if isinstance(commit, str) else None)
        return self.drift_by_run[run_id]

    def age_days(self, run_id: str) -> typing.Optional[int]:
        run = self.run(run_id)
        if run is None:
            return None
        measured_at = run.get('measured_at')
        if not isinstance(measured_at, str):
            return None
        measured = datetime.datetime.strptime(measured_at, '%Y-%m-%d').date()
        return (self.today - measured).days

    def staleness_reasons(self, run_id: str) -> typing.List[str]:
        """Return why a run is stale; an empty list means it is fresh or undated."""
        run = self.run(run_id)
        reasons: typing.List[str] = []
        if run is None:
            return reasons
        measured_at = run.get('measured_at')
        if not isinstance(measured_at, str):
            return reasons
        age = self.age_days(run_id)
        if age is not None and age > self.max_age_days:
            reasons.append('measured {} ({} days ago; max_age_days {})'.format(
                measured_at, age, self.max_age_days))
        limit = self.max_compute_commit_drift
        drift = self.drift(run_id) if limit is not None and run_id not in self.drift_waivers else None
        if drift is not None and drift > limit:
            reasons.append(
                'measured {} compute commits ago (max_compute_commit_drift {})'.format(
                    drift, limit))
        return reasons




def format_cell(cell: JSONObject) -> str:
    """Print the number exactly as published; rounding never happens at render time."""
    value = cell['value']
    decimals = cell['decimals']
    unit = cell['unit']
    assert isinstance(value, (int, float)) and isinstance(decimals, int) and isinstance(unit, str)
    text = '{:.{}f}'.format(float(value), decimals)
    return text if unit == 'fraction' else ('{}{}'.format(text, unit) if unit == 'x' else '{} {}'.format(text, unit))


def check_reference(state: State, key: str, docname: str, lineno: int,
                    diagnostic: bool) -> typing.Optional[JSONObject]:
    """Decide whether this page may print this number, AT THE POINT OF USE.

    Returns the cell to render, or None when there is nothing publishable. Every
    refusal is recorded on ``state.problems``, which the build turns into a failure.
    """
    state.refs.setdefault(docname, []).append(key)

    cell = state.cell(key)
    if cell is None:
        state.fail(
            '{}:{}: no published benchmark number {!r}. pyg-bench publishes it or the '
            'docs do not print it.'.format(docname, lineno, key))
        return None

    run_id = cell['run']
    if isinstance(run_id, str):
        age = state.age_days(run_id)
        if age is None:
            state.fail('{}:{}: {!r} names run {!r}, which has no usable measurement '
                       'date'.format(docname, lineno, key, run_id))
        else:
            reasons = state.staleness_reasons(run_id)
            if reasons and not state.remeasure_issue:
                state.fail(
                    '{}:{}: {!r} is stale but policy.remeasure_issue is missing; stale '
                    'numbers stay published only while a re-measure issue tracks them'.format(docname, lineno, key))
            elif reasons:
                state.stale_keys.add(key)

    quotable = cell['board_quotable'] is True
    if diagnostic and quotable:
        state.fail('{}:{}: {!r} is a published result; use :bench: not :bench-diag:'.format(
            docname, lineno, key))
    if not diagnostic and not quotable:
        state.fail(
            '{}:{}: {!r} is not board-quotable (status={!r}, comparison_allowed={!r}); it '
            'may only appear through :bench-diag:, which labels it diagnostic-only'.format(
                docname, lineno, key, cell['status'], cell['comparison_allowed']))
    return cell


def gplus_elapsed_time(state: State, contract: JSONObject, docname: str, lineno: int) -> str:
    """Temporary timing annotation for the run tracked in #2022. Never a board cell."""
    pin = _obj(contract.get('gplus_elapsed_time'), 'gplus_elapsed_time')
    times: typing.List[float] = []
    for device in ('cpu', 'gpu'):
        key = 'pagerank.gplus.gfql_' + device
        cell = check_reference(state, key, docname, lineno, diagnostic=device == 'gpu')
        seconds = pin.get(device + '_seconds')
        if (cell is None or cell['status'] != 'ok' or cell['unit'] != 's'
                or not isinstance(seconds, float) or not 0 < seconds < float('inf')
                or cell['value'] != round(seconds, 2)
                or cell['comparison_allowed'] is not (device == 'cpu')
                or cell['board_quotable'] is not (device == 'cpu')
                or (device == 'gpu' and not cell['disclosures'])
                or any(not pin.get(k) or cell.get(k) != pin[k]
                       for k in ('run', 'measurement_profile', 'measurement_contract'))):
            raise BenchDataError(f'{key} no longer matches the GPlus timing record. See #2022.')
        times.append(seconds)
    return f'{times[0] / times[1]:.1f}×'


def audit_pages(state: State) -> None:
    """Every page that prints a number must also carry its provenance and caveats."""
    for docname, keys in sorted(state.refs.items()):
        runs = set()
        needs_disclosure = False
        for key in keys:
            cell = state.cell(key)
            if cell is None:
                continue
            run = cell['run']
            if isinstance(run, str):
                runs.add(run)
            raw = cell.get('disclosures')
            if isinstance(raw, list) and raw:
                needs_disclosure = True
        rendered = set(state.provenance.get(docname, []))
        for run_id in sorted(runs - rendered):
            state.fail('{}: prints a number from run {!r} without rendering its provenance '
                       '(add ".. bench-provenance:: {}")'.format(docname, run_id, run_id))
        if needs_disclosure and docname not in state.disclosed:
            state.fail('{}: prints a number that carries a disclosure but has no '
                       '".. bench-disclosures::" block'.format(docname))


#: Repository root: ``docs/source/_data`` is three levels below it.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(DATA_DIR)))
COMPUTE_PATH = 'graphistry/compute'


def compute_commit_drift(measured_commit: str, repo_root: str = REPO_ROOT) -> typing.Optional[int]:
    """Commits touching ``graphistry/compute`` between a measurement and this checkout.

    ``None`` when git or the measured commit is unavailable (a shallow clone), in which
    case the caller must not treat the number as fresh either way.
    """
    if not re.match(r'^[0-9a-f]{7,40}$', measured_commit):
        return None
    try:
        completed = subprocess.run(
            ['git', 'rev-list', '--count', '{}..HEAD'.format(measured_commit), '--', COMPUTE_PATH],
            cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    text = completed.stdout.decode().strip()
    return int(text) if text.isdigit() else None


def tally(state: 'State', prefix: str, left: str, right: str,
          docname: str, lineno: int) -> typing.Optional[typing.Tuple[int, int]]:
    """How many of ``<prefix>.<q>.<left>`` beat ``<prefix>.<q>.<right>`` (lower is faster).

    Every cell the tally reads is registered as a reference, so the page owes the run's
    provenance exactly as if it had printed the numbers. Ties are not wins. Returns None
    (and records the problem) when no quotable pair exists.
    """
    wins = 0
    total = 0
    for key in sorted(state.cells):
        head, _, engine = key.rpartition('.')
        if engine != left or not head.startswith(prefix + '.'):
            continue
        right_key = '{}.{}'.format(head, right)
        left_cell = check_reference(state, key, docname, lineno, diagnostic=False)
        right_cell = check_reference(state, right_key, docname, lineno, diagnostic=False)
        if left_cell is None or right_cell is None:
            continue
        if left_cell.get('unit') != 'ms' or right_cell.get('unit') != 'ms':
            continue
        total += 1
        if float(left_cell['value']) < float(right_cell['value']):
            wins += 1
    if total == 0:
        state.fail('{}:{}: bench-tally {}|{}|{} matched no quotable cell pair'.format(
            docname, lineno, prefix, left, right))
        return None
    return wins, total


def format_tally(wins: int, total: int) -> str:
    """A clean sweep reads as a word, not a fraction: "all" and "none" instead of "9 of 9"."""
    if total > 0 and wins == total:
        return 'all'
    if total > 0 and wins == 0:
        return 'none'
    return '{} of {}'.format(wins, total)



def load_state(today: typing.Optional[datetime.date] = None) -> State:
    """Load the vendored artifact, re-verify it, and return the render-time state."""
    payload = load(BENCHMARKS_JSON)
    contract = load(CONTRACT_JSON)
    reverify(payload, contract)
    return State(payload, today or datetime.date.today())
