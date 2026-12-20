# Tennis match winner predictor

Predicting the winner of ATP tour-level matches from information available **before** the match is played, using ~25 years of match results (2000–2026).

> Status: work in progress. Sections marked _(to do)_ get filled in as each step is finished.

## Question

Given two players about to meet, what is the probability that player 1 wins? And can a model beat the simplest rule, "the better-ranked player wins"?

## Data

ATP tour-level results (Grand Slams, Masters, 500s, 250s, Finals) from the [TML-Database](https://github.com/Tennismylife/TML-Database), which follows the column format of Jeff Sackmann's `tennis_atp` dataset. One row per match with players, ranks, surface, round, score and serve stats.

Cleaning choices (see `src/tennis_ml/data.py`): walkovers and Davis Cup removed, retirements kept and flagged, rows sorted by date, tournament and round.

## Method

1. **Reshape** each match from winner/loser to a neutral player 1 / player 2 view with a random flip, so the label `p1_won` is ~50/50 and nothing in the columns gives away the result.
2. **Baseline**: "better-ranked player wins".
3. **Leakage-safe features** _(to do)_: Elo ratings (overall and per surface), recent form, head-to-head, each computed using only matches played earlier.
4. **Time-based split** _(to do)_: train on older seasons, test on the most recent ones, as a real forecaster would have to.
5. **Models** _(to do)_: logistic regression, then a gradient-boosted tree model.
6. **Evaluation** _(to do)_: accuracy, log loss, calibration curve, and comparison with bookmaker odds where available.

## Results

| Method | Test accuracy | Log loss |
|---|---|---|
| Better-ranked player wins (all 2000–2026 matches) | _(fill in after step 1)_ | n/a |
| Logistic regression | _(to do)_ | _(to do)_ |
| Tree model | _(to do)_ | _(to do)_ |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/download_data.sh
pytest tests/
jupyter notebook notebooks/
```

## Repo layout

```
src/tennis_ml/   reusable code (loading, cleaning, features, models)
notebooks/       numbered notebooks that tell the story step by step
tests/           small fast tests for the code in src/
scripts/         data download
```
