from click.testing import CliRunner

from rallycv.cli import main

COMMANDS = ("ingest", "calib", "players", "shuttle", "hits", "rallies", "attribute",
            "analyze", "export", "eval", "run")


def test_help_lists_all_commands():
    r = CliRunner().invoke(main, ["--help"])
    assert r.exit_code == 0
    for c in COMMANDS:
        assert f"  {c} " in r.output or f"  {c}\n" in r.output, c


def test_pending_command_fails_loudly():
    r = CliRunner().invoke(main, ["attribute", "x.mp4"])
    assert r.exit_code != 0
    assert "M9" in r.output
