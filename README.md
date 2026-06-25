# EPL Match Outcome Prediction

This project predicts English Premier League full-time match outcomes using only pre-match historical information.

Labels:

- `0`: Home win
- `1`: Draw
- `2`: Away win

## Project Structure

```text
data/
  raw/          # Original season, standings, and Understat game-level files
  processed/    # Generated matrices and folds used by models
outputs/
  feature_selection/
  figures/
  metrics/
src/
  read_data.py
  feature_selection.py
  runner.py
  models/
    logistic_regression.py
    xgboost_model.py
    mlp.py
```

## Run

Run the full pipeline:

```bash
python3 -m src.runner all
```

Run selected steps:

```bash
python3 -m src.runner data feature-selection logistic
python3 -m src.runner xgboost
python3 -m src.runner mlp
```

## Notes

Feature construction follows the no-leakage rule: for a target match at date `t`, only matches before `t` are used.
