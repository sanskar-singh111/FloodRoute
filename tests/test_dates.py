import pytest

from floodroute.flood import parse_args
from floodroute.selection import ms_to_date, parse_date, parse_window

GOLAGHAT = [
    "--state", "Assam", "--district", "Golaghat",
    "--before", "2026-07-15", "2026-07-31",
    "--after", "2026-08-10", "2026-08-11",
]


def test_parse_date_valid():
    assert parse_date("2026-08-10").isoformat() == "2026-08-10"


@pytest.mark.parametrize("bad", ["2026-8-10", "10-08-2026", "2026/08/10", "2026-02-30", "", "tomorrow"])
def test_parse_date_rejects_bad_input(bad):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        parse_date(bad)


def test_window_end_is_exclusive_so_one_day_window_is_allowed():
    w = parse_window("2026-08-10", "2026-08-11", "after")
    assert (w.start_str, w.end_str) == ("2026-08-10", "2026-08-11")


@pytest.mark.parametrize("start,end", [("2026-08-10", "2026-08-10"), ("2026-08-11", "2026-08-10")])
def test_window_end_must_be_after_start(start, end):
    with pytest.raises(ValueError, match="end date is excluded"):
        parse_window(start, end, "after")


def test_cli_parses_golaghat_example():
    args = parse_args(GOLAGHAT)
    assert args.before_window.start_str == "2026-07-15"
    assert args.before_window.end_str == "2026-07-31"
    assert args.after_window.start_str == "2026-08-10"


def test_cli_rejects_empty_window(capsys):
    argv = GOLAGHAT[:-2] + ["2026-08-10", "2026-08-10"]
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)
    assert exc.value.code == 2
    assert "end date is excluded" in capsys.readouterr().err


def test_ms_to_date_is_utc():
    # 2026-08-09T23:59:59Z and 2026-08-10T00:00:00Z
    assert ms_to_date(1_786_319_999_000) == "2026-08-09"
    assert ms_to_date(1_786_320_000_000) == "2026-08-10"
