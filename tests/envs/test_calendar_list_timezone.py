"""calendar_env list_events: timeZone picks the response zone, not the calendar."""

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
from database.managers.event_manager import EventManager  # noqa: E402
from database.session_manager import CalendarSessionManager  # noqa: E402


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # databases live in ./mcp_databases
    sessions = CalendarSessionManager()
    sessions.init_database("zones", create_tables=True)
    conn = sessions.get_engine("zones").raw_connection()
    conn.executescript(get_multi_user_sql())
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        "database.managers.event_manager.get_session", sessions.get_session
    )
    return EventManager("zones")


def test_time_zone_other_than_the_calendars_own(manager):
    plain = manager.list_events("alice_manager", "alice-primary")
    assert plain.timeZone != "Asia/Tokyo"

    zoned = manager.list_events(
        "alice_manager", "alice-primary", time_zone="Asia/Tokyo"
    )

    assert zoned.timeZone == "Asia/Tokyo"
    assert [e.id for e in zoned.items] == [e.id for e in plain.items]


def test_unknown_time_zone_is_still_rejected(manager):
    with pytest.raises(ValueError):
        manager.list_events("alice_manager", "alice-primary", time_zone="Mars/Olympus")
