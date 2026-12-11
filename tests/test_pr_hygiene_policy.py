"""Tests for the pure master-base policy embedded in the no-checkout workflow."""

import ast
from pathlib import Path
import re
import textwrap


def _workflow_policy():
    workflow = Path(__file__).parents[1] / ".github/workflows/pr-hygiene.yml"
    source = workflow.read_text(encoding="utf-8").split("python3 - <<'PY'\n", 1)[1].split("\n          PY", 1)[0]
    tree = ast.parse(textwrap.dedent(source))
    names = {"has_hotfix_reason", "base_problem_for_pull_request", "skip_same_repository_draft"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    policy = {"re": re, "HOTFIX_REASON_LINE": re.compile(r"Hotfix:[ \t]*\S.*", re.IGNORECASE)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(workflow), "exec"), policy)
    return policy


def test_master_base_policy_for_fork_and_same_repository():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](False, "master", "") == (
        "For a fork pull request, target develop or a stacked feature branch; master is reserved for maintainer releases and hotfixes."
    )
    assert policy["base_problem_for_pull_request"](True, "master", "") == (
        "This repository uses master for hotfixes to released behaviour; retarget to develop or state the hotfix reason."
    )


def test_hotfix_reason_suppresses_master_base_problem():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](True, "master", "Summary\nHotfix: released behavior fix") is None
    assert policy["base_problem_for_pull_request"](False, "master", "Hotfix: urgent correction") is None


def test_same_repository_master_draft_is_not_skipped():
    policy = _workflow_policy()
    problem = policy["base_problem_for_pull_request"](True, "master", "")
    assert problem is not None
    assert policy["skip_same_repository_draft"](True, True, problem) is False
    assert policy["skip_same_repository_draft"](True, True, None) is True


def test_develop_and_stacked_bases_have_no_base_problem():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](True, "develop", "") is None
    assert policy["base_problem_for_pull_request"](True, "feature/forward-develop", "") is None


def test_hotfix_reason_inside_html_comment_does_not_count():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](True, "master", "<!--\nHotfix: hidden reason\n-->") == (
        "This repository uses master for hotfixes to released behaviour; retarget to develop or state the hotfix reason."
    )
