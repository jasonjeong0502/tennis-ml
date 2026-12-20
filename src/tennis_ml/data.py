"""Loading and cleaning ATP match data.

The raw data has one row per match, written from the WINNER's point of view
(columns like winner_name, loser_name, w_ace, l_ace). That is great for record
keeping but a trap for machine learning, because the "answer" is baked into
the column names. This module turns it into something a model can learn from.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Rounds in the order they are played. We need this so that, inside one
# tournament (where every match shares the same tourney_date), a final is
# sorted AFTER the semi-finals that produced its players.
ROUND_ORDER = {
    "RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4,
    "QF": 5, "SF": 6, "BR": 7, "3rd/4th": 7, "F": 8,
}


def load_raw_matches(data_dir="data/raw", start_year=2000, end_year=2026):
    """Read one CSV per year (e.g. data/raw/2015.csv) and stack them into one table."""
    frames = []
    for year in range(start_year, end_year + 1):
        path = Path(data_dir) / f"{year}.csv"
        if path.exists():
            frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        raise FileNotFoundError(f"No yearly CSVs in {data_dir}. Run scripts/download_data.sh first.")
    return pd.concat(frames, ignore_index=True)


def clean_matches(raw):
    """Fix types, drop matches that were never played, and sort by time.

    Choices made here (each is worth being able to defend in a writeup):
      * Walkovers ("W/O") are dropped: no tennis was played, so they say nothing
        about who is better.
      * Retirements ("RET") are kept but flagged, since a real match was played.
      * Davis Cup ("D") is dropped: team format, odd scheduling, dead rubbers.
      * Rows with no surface are dropped (a handful of exhibition-like events).
    """
    df = raw.copy()
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d")

    score = df["score"].fillna("")
    df = df[~score.str.contains("W/O|Walkover", case=False)]
    df = df[df["tourney_level"] != "D"]
    df = df[df["surface"].notna()]
    df["retired"] = df["score"].fillna("").str.contains("RET|DEF", case=False)

    # Chronological order: date, then tournament, then round, then match number.
    # Later features (Elo, recent form) walk through matches in this order,
    # so getting it right is what keeps the future from leaking into the past.
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(0).astype(int)
    df = df.sort_values(["tourney_date", "tourney_id", "round_order", "match_num"])
    return df.reset_index(drop=True)


def to_player_perspective(df, seed=42):
    """Turn winner/loser rows into player-1/player-2 rows with a 0/1 label.

    Input: cleaned matches (one row per match, winner_* and loser_* columns).
    Output: same number of rows, with columns
        p1_id, p1_name, p1_rank, p1_rank_points, p1_age, p1_ht, p1_hand,
        p2_id, p2_name, p2_rank, p2_rank_points, p2_age, p2_ht, p2_hand,
        p1_won   (1 if player 1 won, else 0)
    plus the match-level columns we still need:
        tourney_id, tourney_name, tourney_date, tourney_level, surface,
        best_of, round, round_order, match_num, retired

    and NO winner_* / loser_* / w_* / l_* columns (those give away the answer).
    """
    # TODO(human): write this function.
    #
    # Why it matters: if player 1 were always the winner, every label would be 1
    # and a "model" that always says "player 1 wins" would score 100%. We need
    # the winner to be player 1 in about half the rows and player 2 in the rest,
    # chosen at random, so the label carries real information.
    #
    # Hints:
    #   1. rng = np.random.default_rng(seed)
    #      flip = rng.random(len(df)) < 0.5     # True/False per row, ~50% True
    #   2. For each attribute in ["id", "name", "rank", "rank_points", "age", "ht", "hand"]:
    #        p1 gets the WINNER's value where flip is False, the LOSER's where True.
    #        np.where(condition, value_if_true, value_if_false) does exactly this.
    #   3. p1_won is 1 where flip is False (p1 is the winner), else 0.
    #      (~flip).astype(int) turns True/False into 1/0.
    #   4. Build a new DataFrame from the match-level columns listed above plus
    #      your new p1_/p2_ columns. Keep the original row order.
    #   5. Check yourself: out["p1_won"].mean() should be very close to 0.5.
    #      The tests in tests/test_data.py check this and more:  pytest tests/
    raise NotImplementedError("TODO(human): to_player_perspective")


def higher_rank_baseline(players):
    """Accuracy of the simplest possible rule: "the better-ranked player wins".

    Input: the output of to_player_perspective.
    Returns: a float between 0 and 1.

    This is our first BASELINE. Every model we build later has to beat it,
    otherwise it is not learning anything the ATP ranking does not already know.
    """
    # TODO(human): write this function.
    #
    # Hints:
    #   * A LOWER rank number is better (rank 1 is the best player).
    #   * Some players have no rank (NaN), e.g. wildcards or players returning
    #     from injury. Decide what to do: fill missing ranks with a big number
    #     like 2000 (treat them as weak) is a common, simple choice.
    #   * prediction = 1 if p1's rank is better than p2's, else 0.
    #   * accuracy = fraction of rows where prediction == p1_won.
    #     (preds == labels).mean() computes that in one line.
    raise NotImplementedError("TODO(human): higher_rank_baseline")
