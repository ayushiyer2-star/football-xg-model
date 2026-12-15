# Football Expected Goals (xG) Model: FIFA World Cup 2022

An end-to-end expected goals model built from raw StatsBomb event data for all **64 matches** of the 2022 FIFA World Cup. It estimates the probability that a shot becomes a goal, benchmarks itself against StatsBomb's professional xG model, and uses the result to rate player finishing and team chance quality.

![Shot map](reports/figures/shot_map.png)

## Results

Match-grouped 5-fold cross-validation (shots from the same match never appear in both train and test) on **1,430 non-penalty shots** and 152 goals:

| Model | ROC AUC | Log loss | Brier score |
|---|---|---|---|
| Baseline logistic (distance + angle) | 0.748 | 0.300 | 0.087 |
| **Logistic regression (all features)** | **0.784** | **0.287** | **0.082** |
| Gradient boosting (all features) | 0.741 | 0.312 | 0.086 |
| StatsBomb xG (industry benchmark) | 0.815 | 0.267 | 0.076 |

- Adding shot context and freeze-frame features lifted AUC from **0.748 to 0.784**, closing more than half the gap to StatsBomb's commercial model, which is trained on many seasons of data.
- On a dataset this size, regularised logistic regression beat gradient boosting, which overfit. The simpler model was kept.
- Distance to goal matters most, followed by **goalkeeper position** and shot angle, then the number of defenders blocking the shooting cone.

| Calibration | Feature importance |
|---|---|
| ![Calibration](reports/figures/calibration.png) | ![Feature importance](reports/figures/feature_importance.png) |

### Player finishing (non-penalty goals minus xG, 10+ shots)

![Player finishing](reports/figures/player_finishing.png)

Kylian Mbappé scored **6 non-penalty goals from 3.4 xG (+2.6)**, the best finishing of the tournament, while Lautaro Martínez scored 0 from 2.1 xG. Full tables are in [`reports/`](reports/), including team xG for and against per match (Brazil had the best xG difference at +1.65 per match).

## Features engineered

| Feature | Source |
|---|---|
| Distance and angle to goal | Shot location (StatsBomb 120 x 80 pitch) |
| Defenders inside the shooting cone | Freeze frame: opponents inside the ball-to-posts triangle |
| Goalkeeper distance and distance off the line | Freeze frame |
| Header vs foot, shot type, technique, play pattern | Event attributes |
| First time, one-on-one, open goal, under pressure | Event flags |

Penalties (23, 73.9% converted) are excluded from the model and handled as a fixed-probability event, as is standard.

## Run it

```bash
pip install -r requirements.txt
python src/download_data.py   # ~190 MB of event JSON into data/raw/
python src/xg_pipeline.py     # trains, evaluates, writes reports/ and figures
```

## Project structure

```
src/download_data.py   download match and event JSON from StatsBomb Open Data
src/xg_pipeline.py     shot extraction, feature engineering, modelling, evaluation, plots
reports/               model comparison, feature importance, player and team tables, figures
```

## Data

Event data from [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its non-commercial licence. Raw data is not stored in this repo.
