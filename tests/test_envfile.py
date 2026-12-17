"""The .env loader behind pmpe daemon and pmpe reconcile: what it reads, that it never overrides the environment,
the encodings Windows editors write, and that both commands use it before any request (values never logged)."""
import logging
import os

import pytest

from pmpe.cli import main as cli_main
from pmpe.execution import daemon as dmod
from pmpe.execution.envfile import EnvFileError, load_env_file, parse_env_text

KALSHI = ("KALSHI_ENV", "KALSHI_KEY_ID", "KALSHI_PRIVATE_KEY_PATH")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """PMPE_HOME in a temporary directory, the loader switched on, and no KALSHI_* variable before or after."""
    monkeypatch.setenv("PMPE_HOME", str(tmp_path))
    monkeypatch.delenv("PMPE_NO_DOTENV")
    for k in KALSHI:                       # set, then delete: teardown also removes whatever the loader sets
        monkeypatch.setenv(k, "placeholder")
        monkeypatch.delenv(k)
    monkeypatch.setattr(dmod, "_setup_logging", lambda *a, **k: None)
    return tmp_path


def test_parse_rules():
    text = "\n".join([
        "# a comment", "; another", "", "export KALSHI_ENV=demo",
        "KALSHI_KEY_ID = 'abc-123'",
        r'KALSHI_PRIVATE_KEY_PATH="C:\Users\me\Desktop\kalshi demo.pem"',
        "KALSHI_NOTE=value   # trailing comment", "KALSHI_HASH=a#b", "KALSHI_EMPTY=",
        'KALSHI_QUOTED_NOTE="a b"  # note', "KALSHI_HASH_INSIDE='x # y'",
        "no equals sign", "1BAD=x", "=no-name", "KALSHI_ENV=demo",
    ])
    assert parse_env_text(text) == {
        "KALSHI_ENV": "demo", "KALSHI_KEY_ID": "abc-123",
        "KALSHI_PRIVATE_KEY_PATH": r"C:\Users\me\Desktop\kalshi demo.pem",
        "KALSHI_NOTE": "value", "KALSHI_HASH": "a#b", "KALSHI_EMPTY": "",
        "KALSHI_QUOTED_NOTE": "a b", "KALSHI_HASH_INSIDE": "x # y"}


def test_only_kalshi_names_and_the_environment_wins(tmp_path):
    f = tmp_path / ".env"
    f.write_text("KALSHI_ENV=live\nKALSHI_KEY_ID=kid\nPATH=/elsewhere\nPMPE_HOME=/elsewhere\n", encoding="utf-8")
    env = {"KALSHI_ENV": "demo", "PATH": "/usr/bin"}
    assert load_env_file(f, env) == ["KALSHI_KEY_ID"]
    assert env == {"KALSHI_ENV": "demo", "PATH": "/usr/bin", "KALSHI_KEY_ID": "kid"}


def test_missing_file_and_the_switch(tmp_path):
    f = tmp_path / ".env"
    assert load_env_file(f, {}) == []
    f.write_text("KALSHI_KEY_ID=kid\n", encoding="utf-8")
    off = {"PMPE_NO_DOTENV": "1"}
    assert load_env_file(f, off) == [] and "KALSHI_KEY_ID" not in off
    on = {"PMPE_NO_DOTENV": "0"}
    assert load_env_file(f, on) == ["KALSHI_KEY_ID"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-be"])
def test_windows_encodings_and_line_ends(tmp_path, encoding):
    f = tmp_path / ".env"
    text = "KALSHI_KEY_ID=kid\r\nKALSHI_PRIVATE_KEY_PATH=C:\\Users\\me\\Desktop\\k.pem\r\n"
    raw = text.encode(encoding)
    f.write_bytes(b"\xfe\xff" + raw if encoding == "utf-16-be" else raw)    # utf-16-be does not add the mark
    env = {}
    assert load_env_file(f, env) == ["KALSHI_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"]
    assert env == {"KALSHI_KEY_ID": "kid", "KALSHI_PRIVATE_KEY_PATH": "C:\\Users\\me\\Desktop\\k.pem"}


def test_text_that_is_not_utf8_is_refused(tmp_path):
    f = tmp_path / ".env"
    f.write_bytes(b"KALSHI_KEY_ID=\xe9t\xe9\n")
    with pytest.raises(EnvFileError, match="UTF-8"):
        load_env_file(f, {})


def test_default_file_is_in_the_pmpe_home(home):
    (home / ".env").write_text("KALSHI_KEY_ID=kid\n", encoding="utf-8")
    assert load_env_file() == ["KALSHI_KEY_ID"] and os.environ["KALSHI_KEY_ID"] == "kid"


def test_reconcile_reads_env_file_first_and_logs_names_only(home, caplog, capsys):
    (home / ".env").write_text("KALSHI_KEY_ID=kid-value-123\nKALSHI_ENV=staging\n", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="pmpe.execution.daemon"):
        assert cli_main(["reconcile"]) == 2                  # KALSHI_ENV refused before any request
    assert "read KALSHI_KEY_ID, KALSHI_ENV from" in caplog.text and "KALSHI_ENV must be" in caplog.text
    assert "kid-value-123" not in caplog.text + capsys.readouterr().out
    assert not (home / "data").exists()                       # nothing opened, nothing sent


def test_daemon_reads_env_file_first(home, caplog):
    (home / ".env").write_text("KALSHI_ENV=live\n", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="pmpe.execution.daemon"):
        assert cli_main(["daemon", "--mode", "semi", "--once"]) == 2
    assert "read KALSHI_ENV from" in caplog.text and "needs --live-confirm" in caplog.text
    assert not (home / "data").exists()


def test_the_shell_beats_the_file_at_the_command_line(home, monkeypatch, caplog):
    (home / ".env").write_text("KALSHI_ENV=staging\n", encoding="utf-8")
    monkeypatch.setenv("KALSHI_ENV", "live")
    with caplog.at_level(logging.INFO, logger="pmpe.execution.daemon"):
        assert cli_main(["daemon", "--mode", "auto", "--once"]) == 2
    assert "needs --live-confirm" in caplog.text and "staging" not in caplog.text


def test_an_unreadable_env_file_stops_both_commands(home, caplog):
    (home / ".env").write_bytes(b"KALSHI_KEY_ID=\xe9\n")
    with caplog.at_level(logging.ERROR, logger="pmpe.execution.daemon"):
        assert cli_main(["reconcile"]) == 2
        assert cli_main(["daemon", "--once"]) == 2
    assert caplog.text.count("not UTF-8 or UTF-16") == 2
