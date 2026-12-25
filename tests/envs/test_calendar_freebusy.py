"""calendar_env free/busy queries must report the events that are in range."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("sqlalchemy")

CALENDAR_SERVER = (
    Path(__file__).resolve().parents[2] / "envs" / "calendar_env" / "server"
)
if str(CALENDAR_SERVER) not in sys.path:
    sys.path.insert(0, str(CALENDAR_SERVER))

from data.multi_user_sample import get_multi_user_sql  # noqa: E402
from database.managers.freebusy_manager import FreeBusyManager  # noqa: E402
from database.session_manager import CalendarSessionManager  # noqa: E402
from schemas.freebusy import FreeBusyQueryRequest  # noqa: E402

# A fixed day far from the sample data, which is seeded relative to today.
ADD_EVENT = """
UPDATE events SET calendar_id = 'alice-primary', user_id = 'alice_manager',
    start_datetime = '2031-03-02 20:00:00.000000',
    end_datetime = '2031-03-02 21:00:00.000000',
    status = 'confirmed', transparency = 'opaque'
WHERE event_id = (SELECT event_id FROM events LIMIT 1)
"""


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # databases live in ./mcp_databases
    sessions = CalendarSessionManager()
    sessions.init_database("freebusy", create_tables=True)
    conn = sessions.get_engine("freebusy").raw_connection()
    conn.executescript(get_multi_user_sql())
    conn.execute(ADD_EVENT)
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        "database.managers.freebusy_manager.get_session", sessions.get_session
    )
    return FreeBusyManager("freebusy")


@pytest.mark.parametrize(
    ("time_min", "time_max"),
    [
        ("2031-03-02T00:00:00Z", "2031-03-03T00:00:00Z"),
        # The same window written as New York time.
        ("2031-03-02T14:00:00-05:00", "2031-03-02T17:00:00-05:00"),
        # No offset at all.
        ("2031-03-02T00:00:00", "2031-03-03T00:00:00"),
    ],
)
def test_event_in_range_is_busy(manager, time_min, time_max):
    request = FreeBusyQueryRequest(
        timeMin=time_min, timeMax=time_max, items=[{"id": "alice-primary"}]
    )

    result = manager.query_freebusy("alice_manager", request).calendars["alice-primary"]

    assert result.errors is None
    assert [(p.start, p.end) for p in result.busy] == [
        ("2031-03-02T20:00:00Z", "2031-03-02T21:00:00Z")
    ]


def test_busy_period_is_clipped_to_the_query(manager):
    request = FreeBusyQueryRequest(
        timeMin="2031-03-02T15:30:00-05:00",
        timeMax="2031-03-02T23:00:00Z",
        items=[{"id": "alice-primary"}],
    )

    result = manager.query_freebusy("alice_manager", request).calendars["alice-primary"]

    assert [(p.start, p.end) for p in result.busy] == [
        ("2031-03-02T20:30:00Z", "2031-03-02T21:00:00Z")
    ]
