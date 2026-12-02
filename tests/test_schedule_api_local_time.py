"""Tests for the team-schedule API payload used by the /schedule page.

The page renders dates and puck-drop times in the *viewer's* time zone, so the API
has to pass the raw UTC start time through untouched. Only the server's own
``date`` field may be normalized (the NHL's official game date), and the UTC
instant must never be shifted into the server's local zone.
"""

import os

import pytest

from app import create_app
import app.routes as routes


SEASON = 20262027

PAYLOAD = {
    'games': [
        {
            'id': 2026020001,
            'gameType': 2,
            'gameState': 'FUT',
            'gameDate': '2026-12-18',
            'startTimeUTC': '2026-12-19T01:00:00Z',
            'awayTeam': {'abbrev': 'NYR'},
            'homeTeam': {'abbrev': 'STL'},
        },
        {
            'id': 2026020002,
            'gameType': 2,
            'gameState': 'FINAL',
            'gameDate': '2026-12-20',
            'startTimeUTC': '2026-12-20T17:30:00Z',
            'awayTeam': {'abbrev': 'NYR'},
            'homeTeam': {'abbrev': 'STL', 'score': 5},
        },
    ]
}


class _Resp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


@pytest.fixture(scope='module')
def app_instance():
    os.environ['XG_PRELOAD'] = '0'
    os.environ['PRESTART_LOGGER'] = '0'
    os.environ['PRELOAD_GM_CACHES'] = '0'
    app = create_app()
    app.config.update(TESTING=True)
    return app


@pytest.fixture()
def client(app_instance, monkeypatch):
    monkeypatch.setattr(
        routes.requests,
        'get',
        lambda url, timeout=None, **kwargs: _Resp(200, PAYLOAD),
    )
    return app_instance.test_client()


def test_schedule_payload_keeps_utc_puck_drop(client):
    response = client.get(f'/api/team/NYR/{SEASON}/schedule')
    assert response.status_code == 200

    games = response.get_json()
    assert len(games) == 2
    assert [g['startTimeUTC'] for g in games] == [
        '2026-12-19T01:00:00Z',
        '2026-12-20T17:30:00Z',
    ]
    # The official game date is still what the NHL published.
    assert [str(g['date'])[:10] for g in games] == ['2026-12-18', '2026-12-20']


def test_schedule_alias_matches_team_route(client):
    team_games = client.get(f'/api/team/NYR/{SEASON}/schedule').get_json()
    alias_games = client.get(f'/api/schedule/NYR/{SEASON}').get_json()
    assert alias_games == team_games


def test_schedule_route_is_not_timezone_shifted(client):
    """A UTC instant is server-zone independent: the raw string must survive."""
    games = client.get(f'/api/schedule/NYR/{SEASON}').get_json()
    assert games[0]['startTimeUTC'].endswith('Z')
    assert games[0]['date'].startswith('2026-12-18')
