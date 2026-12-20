"""Tests for tennis_ml.data. Run from the repo root with:  pytest tests/

These use a tiny made-up table, so they run in a second and need no download.
"""
import pandas as pd
import pytest

from tennis_ml.data import clean_matches, higher_rank_baseline, to_player_perspective


def make_raw(n=200):
    rows = []
    for i in range(n):
        rows.append({
            "tourney_id": f"2020-{i // 10}", "tourney_name": "Test Open", "surface": "Hard",
            "tourney_level": "A", "tourney_date": 20200101 + (i // 10), "match_num": i,
            "round": "R32", "best_of": 3, "score": "6-4 6-4",
            "winner_id": f"W{i}", "winner_name": f"Winner {i}", "winner_rank": 10,
            "winner_rank_points": 3000, "winner_age": 25.0, "winner_ht": 185, "winner_hand": "R",
            "loser_id": f"L{i}", "loser_name": f"Loser {i}", "loser_rank": 50,
            "loser_rank_points": 800, "loser_age": 27.0, "loser_ht": 180, "loser_hand": "L",
            "w_ace": 5, "l_ace": 2,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def players():
    return to_player_perspective(clean_matches(make_raw()), seed=0)


def test_same_number_of_rows(players):
    assert len(players) == 200


def test_label_is_balanced(players):
    # About half the rows should have player 1 as the winner.
    assert 0.35 < players["p1_won"].mean() < 0.65


def test_no_answer_leaking_columns(players):
    leaky = [c for c in players.columns if c.startswith(("winner_", "loser_", "w_", "l_"))]
    assert leaky == [], f"These columns give away the result: {leaky}"


def test_label_matches_who_won(players):
    # In the fake data, winners have ids starting with "W".
    p1_is_winner = players["p1_id"].str.startswith("W").astype(int)
    assert (p1_is_winner == players["p1_won"]).all()


def test_same_seed_same_result():
    df = clean_matches(make_raw())
    a = to_player_perspective(df, seed=1)
    b = to_player_perspective(df, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_baseline_on_fake_data(players):
    # In the fake data the better-ranked player (rank 10) always wins.
    assert higher_rank_baseline(players) == pytest.approx(1.0)
