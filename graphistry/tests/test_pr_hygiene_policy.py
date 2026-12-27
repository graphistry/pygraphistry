"""Tests for the pure master-base policy embedded in the no-checkout workflow."""

import ast
from pathlib import Path
import re
import textwrap


def _workflow_policy():
    workflow = Path(__file__).parents[2] / ".github/workflows/pr-hygiene.yml"
    source = workflow.read_text(encoding="utf-8").split("python3 - <<'PY'\n", 1)[1].split("\n          PY", 1)[0]
    tree = ast.parse(textwrap.dedent(source))
    names = {"has_hotfix_reason", "base_problem_for_pull_request", "skip_same_repository_draft"}
    constants = {"HOTFIX_REASON_LINE", "SAME_REPOSITORY_BASE_WARNING"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    assignments = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)
    ]
    assert {target.id for node in assignments for target in node.targets if isinstance(target, ast.Name)} >= constants
    policy = {"re": re}
    exec(compile(ast.Module(body=assignments + functions, type_ignores=[]), str(workflow), "exec"), policy)
    return policy


def test_master_base_policy_for_fork_and_same_repository():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](False, "master", "") == (
        "For a fork pull request, target develop or a stacked feature branch; master is reserved for maintainer releases and hotfixes."
    )
    assert policy["base_problem_for_pull_request"](True, "master", "") == (
        policy["SAME_REPOSITORY_BASE_WARNING"]
    )


def test_hotfix_reason_suppresses_master_base_problem():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](True, "master", "Summary\nHotfix: released behavior fix") is None
    assert policy["base_problem_for_pull_request"](False, "master", "Hotfix: urgent correction") == (
        "For a fork pull request, target develop or a stacked feature branch; master is reserved for maintainer releases and hotfixes."
    )


def test_bare_hotfix_prefix_does_not_suppress_master_base_problem():
    policy = _workflow_policy()
    assert policy["base_problem_for_pull_request"](True, "master", "Hotfix:") == (
        policy["SAME_REPOSITORY_BASE_WARNING"]
    )


def test_unfilled_template_hotfix_placeholder_does_not_count():
    policy = _workflow_policy()
    template = Path(__file__).parents[2] / ".github/pull_request_template.md"
    template_line = next(
        line for line in template.read_text(encoding="utf-8").splitlines()
        if line.startswith("- [ ] Base branch:")
    )
    assert policy["base_problem_for_pull_request"](True, "master", template_line) == (
        policy["SAME_REPOSITORY_BASE_WARNING"]
    )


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
        policy["SAME_REPOSITORY_BASE_WARNING"]
    )
