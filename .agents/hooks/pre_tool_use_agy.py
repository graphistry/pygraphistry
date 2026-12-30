#!/usr/bin/env python3
"""Antigravity PreToolUse hook guarding unsandboxed run_command invocations.

Keeps autonomous maintainer workflows prompt-free by rejecting unsandboxed
command shapes that defeat prefix auto-approval (per-wake shell wrappers,
chained shell operators, unquoted variable expansion, routine tmux send-keys)
with actionable pointers, and normalizing screen_untrusted.py to one canonical
relative command prefix.
"""
from __future__ import annotations

import json
import re
import shlex
import sys
from typing import Any, Dict, List, Optional, Tuple

CANONICAL_SCREEN_CMD = "python3 .agents/skills/screen-untrusted/scripts/screen_untrusted.py"
WRAPPER_BINARIES = frozenset({"bash", "sh", "zsh", "dash", "env", "timeout", "xargs", "eval", "sudo"})
SCRIPT_RUNNERS = frozenset({"node", "python", "python3"})
SCREEN_SUFFIX = ".agents/skills/screen-untrusted/scripts/screen_untrusted.py"


def _find_unquoted_shell_construct(cmd: str) -> Optional[str]:
    """Return the first unquoted shell chaining or expansion construct, or None."""
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single:
            if ch == "`":
                return "backtick command substitution"
            if ch == "$" and i + 1 < n:
                nxt = cmd[i + 1]
                if nxt == "(":
                    return "$(...) command substitution"
                if nxt == "{" or nxt.isalpha() or nxt == "_":
                    return "$VAR expansion"
        if not in_single and not in_double:
            two = cmd[i : i + 2]
            if two in ("&&", "||"):
                return f"shell operator '{two}'"
            if ch in (";", "|", "&", "\n", ">", "<"):
                return f"shell operator '{ch}'"
            if ch == "{":
                close = cmd.find("}", i + 1)
                if close != -1 and "," in cmd[i + 1 : close]:
                    return "brace expansion"
        i += 1
    return None


def _normalize_screen_invocation(tokens: List[str]) -> Optional[Tuple[str, bool]]:
    """Return (canonical_command, changed) if tokens invoke screen_untrusted.py."""
    if len(tokens) < 2 or tokens[0] not in ("python", "python3"):
        return None
    script = tokens[1]
    if not (script == SCREEN_SUFFIX or script.endswith("/" + SCREEN_SUFFIX)):
        return None
    rebuilt = " ".join([CANONICAL_SCREEN_CMD] + [shlex.quote(tok) for tok in tokens[2:]])
    original = " ".join(shlex.quote(tok) for tok in tokens)
    return rebuilt, (tokens[0] != "python3" or script != SCREEN_SUFFIX or original != rebuilt)


def evaluate_pre_tool_use(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a PreToolUse hook payload and return a strict protojson decision."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict) or tool_call.get("name") != "run_command":
        return {"decision": "allow"}
    args = tool_call.get("args")
    if not isinstance(args, dict) or not args.get("BypassSandbox"):
        return {"decision": "allow"}
    cmd = args.get("CommandLine")
    if not isinstance(cmd, str) or not cmd.strip():
        return {"decision": "allow"}

    construct = _find_unquoted_shell_construct(cmd)
    if construct is not None:
        return {
            "decision": "deny",
            "reason": (
                f"Unsandboxed command contains {construct}, which disables Antigravity prefix "
                "auto-approval. Split into a single direct literal `gh` or `git` invocation with "
                "no shell operators, and run local parsing/verification inside the sandbox "
                "(BypassSandbox: false)."
            ),
        }

    try:
        tokens = shlex.split(cmd)
    except ValueError as exc:
        return {
            "decision": "deny",
            "reason": f"Malformed shell quoting in unsandboxed command ({exc}). Use plain literal arguments.",
        }
    if not tokens:
        return {"decision": "allow"}

    head = tokens[0].rsplit("/", 1)[-1]

    if head == "tmux" and len(tokens) >= 2 and tokens[1] == "send-keys":
        return {
            "decision": "deny",
            "reason": (
                "Avoid unsandboxed `tmux send-keys` for cross-pane coordination in Antigravity "
                "(it triggers interactive approvals on external panes). Append to peer file "
                "mailboxes via native write_file(Append=True) and run a sandboxed "
                "(BypassSandbox: false) file waiter instead."
            ),
        }

    normalized = _normalize_screen_invocation(tokens)
    if normalized is not None:
        canonical_cmd, changed = normalized
        result: Dict[str, Any] = {
            "decision": "allow",
            "permissionOverrides": [f"command({CANONICAL_SCREEN_CMD})"],
        }
        if changed:
            result["overwrite"] = {"CommandLine": canonical_cmd}
        return result

    if head in WRAPPER_BINARIES:
        return {
            "decision": "deny",
            "reason": (
                f"Do not run `{head}` with BypassSandbox: true (shell wrappers defeat prefix "
                "auto-approval). Run local guard scripts inside the sandbox (BypassSandbox: false) "
                "using `.agents/skills/external-pr-queue/scripts/check_ci_approval_guard.py` or "
                "`check_release_boundary.py`, and call `gh` or `git` directly for network steps."
            ),
        }

    if head == "git" and len(tokens) >= 2:
        if tokens[1] in ("-c", "-C") or tokens[1].startswith("--git-dir") or tokens[1].startswith("--work-tree"):
            return {
                "decision": "deny",
                "reason": (
                    f"Do not pass `{tokens[1]}` before the git subcommand with BypassSandbox: true: "
                    "a leading git flag breaks Antigravity's `(binary, subcommand)` prefix auto-approval "
                    "and triggers interactive user prompts on every new fork URL or refspec. "
                    "Do local git work inside the sandbox (BypassSandbox: false), and use direct "
                    "`gh api` calls for fork syncs (`PUT pulls/<N>/update-branch` or Git Data API "
                    "`git/blobs` + `git/trees` + `git/commits` + `PATCH git/refs/heads/<branch>`) and "
                    "PR diffs (`gh api repos/.../pulls/<N> -H 'Accept: application/vnd.github.v3.diff'`)."
                ),
            }
        if tokens[1] == "push" and any("://" in tok or "@" in tok for tok in tokens[2:]):
            return {
                "decision": "deny",
                "reason": (
                    "Do not run unsandboxed `git push` with per-contributor fork URLs: changing remote "
                    "URLs/refspecs can trigger interactive user prompts. Use pure `gh api` (`PUT "
                    "pulls/<N>/update-branch` or Git Data API `git/blobs`/`git/trees`/`git/commits`/"
                    "`PATCH git/refs/heads/<branch>`) instead."
                ),
            }

    if head in SCRIPT_RUNNERS and len(tokens) >= 2:
        target = tokens[1]
        if re.search(r"(^|/)plans/", target):
            return {
                "decision": "deny",
                "reason": (
                    f"Do not run gitignored script `{target}` with BypassSandbox: true. "
                    "Keep local scripts inside the sandbox (BypassSandbox: false), or use the "
                    "checked-in repo scripts under `.agents/skills/` plus direct `gh`/`git` calls."
                ),
            }

    return {"decision": "allow"}


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}
    decision = evaluate_pre_tool_use(payload if isinstance(payload, dict) else {})
    sys.stdout.write(json.dumps(decision) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
