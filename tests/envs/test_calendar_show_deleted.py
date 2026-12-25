"""calendar_env list_events: showDeleted adds cancelled events to the results."""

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

# One live and one cancelled event on the same calendar.
TWO_EVENTS = """
UPDATE events SET calendar_id = 'alice-primary', user_id = 'alice_manager',
    status = 'confirmed', visibility = 'default'
WHERE event_id = (SELECT event_id FROM events ORDER BY event_id LIMIT 1);
UPDATE events SET calendar_id = 'alice-primary', user_id = 'alice_manager',
    status = 'cancelled', visibility = 'default'
WHERE event_id = (SELECT event_id FROM events ORDER BY event_id LIMIT 1 OFFSET 1);
"""


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # databases live in ./mcp_databases
    sessions = CalendarSessionManager()
    sessions.init_database("deleted", create_tables=True)
    conn = sessions.get_engine("deleted").raw_connection()
    conn.executescript(get_multi_user_sql())
    conn.executescript(TWO_EVENTS)
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        "database.managers.event_manager.get_session", sessions.get_session
    )
    return EventManager("deleted")


@pytest.mark.parametrize(
    ("show_deleted", "statuses"),
    [(False, ["confirmed"]), (True, ["cancelled", "confirmed"])],
)
def test_show_deleted(manager, show_deleted, statuses):
    response = manager.list_events(
        "alice_manager", "alice-primary", show_deleted=show_deleted
    )

    assert sorted(event.status for event in response.items) == statuses
