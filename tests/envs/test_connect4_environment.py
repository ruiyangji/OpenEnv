# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Connect4 environment."""

import asyncio

from connect4_env import Connect4Action, Connect4Env
from connect4_env.server.app import app
from connect4_env.server.connect4_environment import Connect4Environment
from fastapi.testclient import TestClient


class TestResetSeed:
    """reset(seed=..., episode_id=...) must be accepted.

    Connect4 has no randomness, so a seed changes nothing: the board always
    starts empty. The server only passes arguments that `reset` declares, so an
    environment that omits them silently drops the caller's seed and episode id.
    """

    def test_seeded_reset_gives_same_initial_board(self):
        env = Connect4Environment()
        unseeded = env.reset()
        for seed in (0, 1, 1234):
            obs = env.reset(seed=seed)
            assert obs.board == unseeded.board
            assert env.state.next_player == 1
            assert env.state.step_count == 0

    def test_episode_id_is_kept_or_generated(self):
        env = Connect4Environment()
        env.reset(episode_id="game-1")
        assert env.state.episode_id == "game-1"
        env.reset(seed=3, episode_id="game-2")
        assert env.state.episode_id == "game-2"
        env.reset()
        first = env.state.episode_id
        env.reset()
        assert first and env.state.episode_id != first

    def test_seeded_reset_starts_a_playable_game(self):
        env = Connect4Environment()
        env.step(Connect4Action(column=3))
        env.reset(seed=5)
        obs = env.step(Connect4Action(column=3))
        assert obs.board[-1][3] == 1
        assert env.state.step_count == 1

    def test_reset_async_forwards_seed_and_episode_id(self):
        env = Connect4Environment()
        asyncio.run(env.reset_async(seed=3, episode_id="async-1"))
        assert env.state.episode_id == "async-1"


def test_websocket_board_keeps_player_ids_across_turns():
    parser = Connect4Env(base_url="http://testserver")
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset", "data": {}})
        initial = parser._parse_result(ws.receive_json()["data"])
        assert initial.metadata["next_player"] == 1

        for column in (0, 1, 0, 1, 2, 1, 2):
            ws.send_json({"type": "step", "data": {"column": column}})
            result = parser._parse_result(ws.receive_json()["data"])

        assert result.metadata["next_player"] == -1
        assert result.observation.board[-1][:3] == [1, -1, 1]
        assert [row[1] for row in result.observation.board[-3:]] == [-1] * 3
        assert not result.done

        ws.send_json({"type": "step", "data": {"column": 1}})
        win = parser._parse_result(ws.receive_json()["data"])
        assert win.done
        assert win.reward == 1.0
