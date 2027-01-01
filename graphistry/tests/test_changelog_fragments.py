"""Tests for fragment-based changelog validation, rendering, and release audit."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "bin" / "changelog.py"
spec = importlib.util.spec_from_file_location("pygraphistry_changelog", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
cl = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cl
spec.loader.exec_module(cl)

SAMPLE_CHANGELOG = """\
# Changelog

All notable changes are documented in this file.

## [Development]
<!-- Do Not Erase This Section - Used for tracking unreleased changes -->

## [0.63.3] - 2026-12-30

### Fixed

- Existing released fix (#3242).

## [0.63.2] - 2026-12-29

### Docs

- Earlier docs entry (#3308).
"""


def _git(cwd: Path, args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test Author",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test Committer",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        check=check,
        capture_output=True,
        text=True,
    )


def _init_repo(tmp_path: Path, changelog_text: str = SAMPLE_CHANGELOG) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, ["init", "-b", "develop"])
    (repo / "CHANGELOG.md").write_text(changelog_text, encoding="utf-8")
    (repo / "changelog.d").mkdir()
    (repo / "changelog.d" / "README.md").write_text("# Fragments\n", encoding="utf-8")
    (repo / "graphistry" / "compute" / "gfql").mkdir(parents=True)
    (repo / "graphistry" / "compute" / "gfql" / "engine.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "chore: initial release 0.63.3"])
    _git(repo, ["tag", "0.63.3"])
    return repo


def test_deterministic_order_headings_attribution_and_byte_identical_real_changelog(tmp_path: Path) -> None:
    real_cl = REPO_ROOT / "CHANGELOG.md"
    base_bytes = real_cl.read_bytes() if real_cl.exists() else SAMPLE_CHANGELOG.encode("utf-8")
    prefix, dev_body, orig_tail = cl.split_changelog(base_bytes)
    # A manual heading can also appear in the generated release.
    dev_body += "\n### Fixed\n\n- Pending manual fix.\n\n"
    preserved = (prefix + dev_body).encode("utf-8")
    base_bytes = preserved + orig_tail
    orig_tail_sha = hashlib.sha256(orig_tail).hexdigest()

    frags_dir = tmp_path / "changelog.d"
    frags_dir.mkdir()
    (frags_dir / "README.md").write_text("# readme\n", encoding="utf-8")
    (frags_dir / "3412-tigergraph.docs.md").write_text(
        "- **Local TigerGraph harness** (#3379): adds pinned `Dockerfile` and README.\n", encoding="utf-8"
    )
    (frags_dir / "3409-spanner.fixed.md").write_text(
        "**Spanner client arg order** (#3408): passes `(instance_id, database_id, project=...)`.\n", encoding="utf-8"
    )
    (frags_dir / "3410-arrow.perf.md").write_text(
        "- **Arrow lookup** (#3395): keeps `string_view` on Arrow-native path.\n", encoding="utf-8"
    )
    (frags_dir / "3398-welcome.contributor.md").write_text(
        "<!-- author: @Green-Skeleton -->\n"
        "- Welcome new contributor @Green-Skeleton (#3398, #3400, #3412).\n",
        encoding="utf-8",
    )
    (frags_dir / "3378-internal.ignore.md").write_text(
        "Internal agent workflow docs update; excluded from user release notes.\n", encoding="utf-8"
    )

    loaded = cl.load_fragments(frags_dir)
    assert loaded.errors == []
    assert len(loaded.fragments) == 5

    out1, b1, a1 = cl.render_changelog_bytes(base_bytes, "0.63.4", "2026-12-31", loaded.fragments, include_unreleased_manual=False)
    out2, b2, a2 = cl.render_changelog_bytes(base_bytes, "0.63.4", "2026-12-31", list(reversed(loaded.fragments)), include_unreleased_manual=False)

    assert out1 == out2
    assert b1 == a1 == b2 == a2 == orig_tail_sha
    assert out1.endswith(orig_tail)

    assert out1.startswith(preserved)
    rel_block = out1[len(preserved):len(out1) - len(orig_tail)].decode("utf-8")
    assert "## [0.63.4] - 2026-12-31" in rel_block
    assert "### Performance" in rel_block
    assert "### Fixed" in rel_block
    assert "### Docs" in rel_block
    assert "### New Contributors" in rel_block
    assert rel_block.index("### Performance") < rel_block.index("### Fixed") < rel_block.index("### Docs") < rel_block.index("### New Contributors")
    assert "Internal agent workflow" not in rel_block
    assert "<!-- author:" not in rel_block
    assert "@Green-Skeleton" in rel_block
    assert "- **Spanner client arg order**" in rel_block


def test_gfql_query_example_gate_and_past_release_immutability(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "graphistry" / "compute" / "gfql" / "engine.py").write_text("X = 2\n", encoding="utf-8")
    frag = repo / "changelog.d" / "3500-gfql-fix.fixed.md"
    frag.write_text("- **GFQL engine fix** (#3500): avoids wrong fallback.\n", encoding="utf-8")

    res_bad = cl.check_repo(repo, repo / "changelog.d", repo / "CHANGELOG.md", base_ref="0.63.3", head_ref="WORKTREE")
    assert any("GFQL code changed" in err for err in res_bad.errors)

    frag.write_text(
        "- **GFQL engine fix** (#3500): `MATCH (a)-[r]->(b) RETURN b.id` avoids wrong fallback.\n",
        encoding="utf-8",
    )
    res_ok = cl.check_repo(repo, repo / "changelog.d", repo / "CHANGELOG.md", base_ref="0.63.3", head_ref="WORKTREE")
    assert res_ok.errors == []

    tampered = (repo / "CHANGELOG.md").read_text(encoding="utf-8").replace("Existing released fix", "Edited fix")
    (repo / "CHANGELOG.md").write_text(tampered, encoding="utf-8")
    res_tamper = cl.check_repo(repo, repo / "changelog.d", repo / "CHANGELOG.md", base_ref="0.63.3", head_ref="WORKTREE")
    assert any("past released sections modified" in err for err in res_tamper.errors)


def test_detects_collisions_duplicates_and_malformed_fragments(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    d = repo / "changelog.d"
    (d / "badname.md").write_text("- Missing category\n", encoding="utf-8")
    (d / "3501.unknown.md").write_text("- Unknown category\n", encoding="utf-8")
    (d / "3502.fixed.md").write_text("- Same stem fixed\n", encoding="utf-8")
    (d / "3502.docs.md").write_text("- Same stem docs\n", encoding="utf-8")
    (d / "3503.fixed.md").write_text("- Duplicate bullet text (#3503).\n", encoding="utf-8")
    (d / "3504.fixed.md").write_text("- Duplicate bullet text (#3503).\n", encoding="utf-8")
    (d / "3505.fixed.md").write_text("- Existing released fix (#3242).\n", encoding="utf-8")

    res = cl.check_repo(repo, d, repo / "CHANGELOG.md")
    joined = "\n".join(res.errors)
    assert "invalid fragment filename" in joined
    assert "unknown category" in joined
    assert "stem collision for '3502'" in joined
    assert "duplicate changelog bullet text" in joined
    assert "already exists in a released section" in joined


def test_release_replay_manual_merge_correction_revert_hotfix_and_exclusions(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    _git(repo, ["checkout", "-b", "master", "0.63.3"])
    (repo / "hotfix.txt").write_text("hotfix v1\n", encoding="utf-8")
    _git(repo, ["add", "hotfix.txt"])
    _git(repo, ["commit", "-m", "fix(hotfix): urgent patch (#3604)"])
    hotfix_sha = _git(repo, ["rev-parse", "HEAD"]).stdout.strip()

    _git(repo, ["checkout", "develop"])

    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    (repo / "changelog.d" / "3601-feature-a.added.md").write_text("- **Feature A** (#3601): added A.\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "feat: add feature A (#3601)"])

    (repo / "changelog.d" / "3601-feature-a.added.md").write_text(
        "- **Feature A** (#3601): added A with corrected wording.\n", encoding="utf-8"
    )
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "docs: clarify feature A changelog note (#3601)"])

    _git(repo, ["checkout", "-b", "feat-b"])
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    (repo / "changelog.d" / "3602-feature-b.fixed.md").write_text("- **Bug B** (#3602): fixed B.\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "fix: bug B"])
    _git(repo, ["checkout", "develop"])
    _git(repo, ["merge", "--no-ff", "feat-b", "-m", "Merge pull request #3602 from user/feat-b"])

    (repo / "c.txt").write_text("c\n", encoding="utf-8")
    (repo / "changelog.d" / "3603-temp.fixed.md").write_text("- **Temp C** (#3603): temporary fix.\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "fix: temp C (#3603)"])
    c_sha = _git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    _git(repo, ["revert", "--no-edit", c_sha])
    (repo / "changelog.d" / "3603-temp.fixed.md").write_text("- **Temp C** (#3603): stale.\n", encoding="utf-8")

    _git(repo, ["cherry-pick", hotfix_sha])

    (repo / "internal.txt").write_text("internal\n", encoding="utf-8")
    (repo / "changelog.d" / "3605-ci.ignore.md").write_text("Internal CI maintenance.\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "chore(ci): tidy runner (#3605)"])

    (repo / "internal2.txt").write_text("internal2\n", encoding="utf-8")
    _git(repo, ["add", "internal2.txt"])
    _git(repo, ["commit", "-m", "chore: internal trailer (#3606)\n\nChangelog-skip: internal lint tweak"])

    (repo / "missing.txt").write_text("missing\n", encoding="utf-8")
    _git(repo, ["add", "missing.txt"])
    _git(repo, ["commit", "-m", "fix: forgot changelog note (#3607)"])

    bad_rep = cl.audit_release(
        repo, "0.63.3", "HEAD", repo / "changelog.d", repo / "CHANGELOG.md", hotfix_ref="master"
    )
    assert not bad_rep.ok()
    assert any(s["fragment"] == "3603-temp.fixed.md" for s in bad_rep.stale)
    assert any(m["pr"] == 3607 for m in bad_rep.missing)
    assert len(bad_rep.reverted_pairs) == 1
    assert len(bad_rep.hotfix_deduped) == 1

    (repo / "changelog.d" / "3603-temp.fixed.md").unlink()
    (repo / "changelog.d" / "3607-missing.fixed.md").write_text("- **Fix 3607** (#3607): fixed.\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "docs: add note for missing fix"])

    good_rep = cl.audit_release(
        repo, "0.63.3", "HEAD", repo / "changelog.d", repo / "CHANGELOG.md", hotfix_ref="master"
    )
    assert good_rep.ok(), good_rep
    assert len(good_rep.accounted_exclusions) == 2
    assert len(good_rep.reverted_pairs) == 1
    assert len(good_rep.hotfix_deduped) == 1

    _, _, tail_before = cl.split_changelog((repo / "CHANGELOG.md").read_bytes())
    rc = cl.main(["release", "--version", "0.63.4", "--date", "2026-12-31", "--repo-root", str(repo), "--apply"])
    assert rc == 0
    assert (repo / "changelog.d" / "README.md").exists()
    assert [p.name for p in (repo / "changelog.d").iterdir()] == ["README.md"]
    cl_after = (repo / "CHANGELOG.md").read_bytes()
    assert cl_after.endswith(tail_before)
    cl_text = cl_after.decode("utf-8")
    assert "## [0.63.4] - 2026-12-31" in cl_text
    assert "Feature A" in cl_text and "Bug B" in cl_text and "Fix 3607" in cl_text
    assert "Temp C" not in cl_text


def test_concurrent_pr_conflict_reduction_measurement(tmp_path: Path) -> None:
    """Measure real git merge conflicts for shared CHANGELOG.md vs changelog.d/ across 15 concurrent PRs."""
    repo_shared = _init_repo(tmp_path / "shared")
    shared_branches: List[str] = []
    for idx in range(1, 16):
        b = f"pr-{idx}"
        shared_branches.append(b)
        _git(repo_shared, ["checkout", "-b", b, "0.63.3"])
        cur = (repo_shared / "CHANGELOG.md").read_text(encoding="utf-8")
        updated = cur.replace(
            "<!-- Do Not Erase This Section - Used for tracking unreleased changes -->\n",
            f"<!-- Do Not Erase This Section - Used for tracking unreleased changes -->\n\n### Fixed\n\n- Fix #{3700 + idx}.\n",
        )
        (repo_shared / "CHANGELOG.md").write_text(updated, encoding="utf-8")
        _git(repo_shared, ["add", "CHANGELOG.md"])
        _git(repo_shared, ["commit", "-m", f"fix: PR {idx} (#{3700 + idx})"])

    _git(repo_shared, ["checkout", "develop"])
    shared_conflicts = 0
    for b in shared_branches:
        m = _git(repo_shared, ["merge", "--no-edit", b], check=False)
        if m.returncode != 0:
            shared_conflicts += 1
            _git(repo_shared, ["merge", "--abort"])

    repo_frags = _init_repo(tmp_path / "frags")
    frag_branches: List[str] = []
    for idx in range(1, 16):
        b = f"pr-{idx}"
        frag_branches.append(b)
        _git(repo_frags, ["checkout", "-b", b, "0.63.3"])
        (repo_frags / "changelog.d" / f"{3700 + idx}-fix-{idx}.fixed.md").write_text(
            f"- Fix #{3700 + idx}.\n", encoding="utf-8"
        )
        _git(repo_frags, ["add", "."])
        _git(repo_frags, ["commit", "-m", f"fix: PR {idx} (#{3700 + idx})"])

    _git(repo_frags, ["checkout", "develop"])
    frag_conflicts = 0
    for b in frag_branches:
        m = _git(repo_frags, ["merge", "--no-edit", b], check=False)
        if m.returncode != 0:
            frag_conflicts += 1
            _git(repo_frags, ["merge", "--abort"])

    assert shared_conflicts == 14
    assert frag_conflicts == 0
    res = cl.load_fragments(repo_frags / "changelog.d")
    assert res.errors == []
    assert len(res.fragments) == 15


def test_cross_pythonhashseed_determinism_and_round_trip(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "changelog.d" / "3801-z.fixed.md").write_text("- **Z fix** (#3801): details.\n", encoding="utf-8")
    (repo / "changelog.d" / "3802-a.fixed.md").write_text("- **A fix** (#3802): details.\n", encoding="utf-8")
    (repo / "changelog.d" / "unnumbered-b.docs.md").write_text("- **Docs B**: details.\n", encoding="utf-8")
    (repo / "changelog.d" / "unnumbered-a.docs.md").write_text("- **Docs A**: details.\n", encoding="utf-8")

    outputs: List[bytes] = []
    for seed in ("1", "42", "99999"):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "render",
                "--version",
                "0.63.4",
                "--date",
                "2026-12-31",
                "--repo-root",
                str(repo),
            ],
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
            capture_output=True,
        )
        outputs.append(proc.stdout)

    assert outputs[0] == outputs[1] == outputs[2]
    prefix, dev_body, released_tail = cl.split_changelog(outputs[0])
    assert cl.DEV_HEADING in prefix
    assert dev_body.strip() == ""
    assert released_tail.startswith(b"## [0.63.4] - 2026-12-31\n")


def test_hotfix_duplicate_fragment_flagged_and_cleared(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, ["checkout", "-b", "master", "0.63.3"])
    (repo / "hf.txt").write_text("hotfix\n", encoding="utf-8")
    _git(repo, ["add", "hf.txt"])
    _git(repo, ["commit", "-m", "fix: hotfix (#3901)"])
    hf_sha = _git(repo, ["rev-parse", "HEAD"]).stdout.strip()

    _git(repo, ["checkout", "develop"])
    _git(repo, ["cherry-pick", hf_sha])
    (repo / "changelog.d" / "3901-hotfix.fixed.md").write_text("- **Hotfix** (#3901): already shipped.\n", encoding="utf-8")
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "docs: stray hotfix fragment"])

    rep_dup = cl.audit_release(repo, "0.63.3", "HEAD", repo / "changelog.d", repo / "CHANGELOG.md", hotfix_ref="master")
    assert not rep_dup.ok()
    assert any(d.get("pr") == 3901 for d in rep_dup.duplicates)

    (repo / "changelog.d" / "3901-hotfix.fixed.md").unlink()
    _git(repo, ["add", "-A"])
    _git(repo, ["commit", "-m", "docs: remove duplicate hotfix fragment"])
    rep_clean = cl.audit_release(repo, "0.63.3", "HEAD", repo / "changelog.d", repo / "CHANGELOG.md", hotfix_ref="master")
    assert rep_clean.ok(), rep_clean
