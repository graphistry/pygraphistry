import importlib.util
from pathlib import Path


def _load_guard():
    guard_path = Path(__file__).resolve().parents[2] / "bin" / "ci" / "ci_secret_scan_guard.py"
    spec = importlib.util.spec_from_file_location("ci_secret_scan_guard", guard_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_detects_high_signal_secrets():
    guard = _load_guard()
    gh_tok = "ghp_" + "A1b2C3d4E5" * 4
    aws_tok = "AKIA" + "0123456789ABCDEF"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0NTYifQ" + "." + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6y"
    pem_hdr = "-----BEGIN " + "RSA PRIVATE KEY-----"
    uri = "mongodb+srv://" + "svcuser:" + "Sup3rS3cret!" + "@cluster.example.net/db"
    reg = 'graphistry.register(api=3, username="alice", password="' + 'K9mPq2xL7vR4wZ!' + '")'

    assert "github_token" in guard.scan_line(f'TOKEN = "{gh_tok}"')
    assert "aws_access_key" in guard.scan_line(f'KEY = "{aws_tok}"')
    assert "jwt_token" in guard.scan_line(f'JWT = "{jwt_tok}"')
    assert "private_key_header" in guard.scan_line(pem_hdr)
    assert "connection_uri_creds" in guard.scan_line(uri)
    assert "graphistry_register_literal_secret" in guard.scan_line(reg)


def test_allows_placeholders_and_explicit_allowlist():
    guard = _load_guard()
    gh_tok = "ghp_" + "A1b2C3d4E5" * 4

    assert guard.scan_line('graphistry.register(api=3, username="u", password="your_password_here")') == []
    assert guard.scan_line('graphistry.register(api=3, username="u", password="***")') == []
    assert guard.scan_line(f'TOKEN = "{gh_tok}"  # pragma: allowlist secret') == []


def test_scan_unified_diff_tracks_file_and_line_without_echoing_secret():
    guard = _load_guard()
    tok = "ghp_" + "Z9y8X7w6V5" * 4
    diff = (
        "diff --git a/demo.py b/demo.py\n"
        "--- a/demo.py\n"
        "+++ b/demo.py\n"
        "@@ -10,0 +11,2 @@\n"
        "+x = 1\n"
        f'+TOKEN = "{tok}"\n'
    )
    findings = guard.scan_unified_diff(diff)
    assert findings == [("demo.py", 12, "github_token")]
    assert tok not in repr(findings)
