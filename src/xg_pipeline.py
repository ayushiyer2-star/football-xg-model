"""Expected Goals (xG) model for the FIFA World Cup 2022 (StatsBomb Open Data).

Steps
1. Extract every non-penalty shot from the raw event files.
2. Engineer geometric and contextual features, including defenders in the
   shooting cone and goalkeeper position from the 360-style freeze frame.
3. Train a distance/angle baseline, a full logistic regression and a gradient
   boosting model, evaluated with match-grouped 5-fold cross-validation.
4. Benchmark against StatsBomb's own xG and analyse players and teams.

Run from the repo root:  python src/xg_pipeline.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW = Path("data/raw")
OUT = Path("reports")
FIG = OUT / "figures"
GOAL_X, POST_L, POST_R = 120.0, 36.0, 44.0  # StatsBomb pitch is 120 x 80
SEED = 42


# ---------------------------------------------------------------- extraction
def in_triangle(p, a, b, c) -> bool:
    """True if point p lies inside triangle abc (shot cone: ball -> both posts)."""
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def shot_row(ev: dict, match_id: int) -> dict:
    s = ev["shot"]
    x, y = ev["location"][:2]
    dx, dy = GOAL_X - x, 40.0 - y
    distance = float(np.hypot(dx, dy))
    a = np.array([POST_L - y, GOAL_X - x]); b = np.array([POST_R - y, GOAL_X - x])
    angle = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))

    defenders_in_cone, gk_dist, gk_off_line = 0, np.nan, np.nan
    for p in s.get("freeze_frame", []) or []:
        loc = p["location"]
        if p.get("teammate"):
            continue
        if p.get("position", {}).get("name") == "Goalkeeper":
            gk_dist = float(np.hypot(loc[0] - x, loc[1] - y))
            gk_off_line = GOAL_X - loc[0]
        elif in_triangle(loc, (x, y), (GOAL_X, POST_L), (GOAL_X, POST_R)):
            defenders_in_cone += 1

    return {
        "match_id": match_id,
        "team": ev["team"]["name"],
        "player": ev["player"]["name"],
        "minute": ev["minute"],
        "x": x, "y": y,
        "distance": distance,
        "angle": angle,
        "body_part": "Head" if s["body_part"]["name"] == "Head" else "Foot/Other",
        "shot_type": s["type"]["name"],
        "technique": s["technique"]["name"],
        "play_pattern": ev["play_pattern"]["name"],
        "first_time": int(bool(s.get("first_time"))),
        "one_on_one": int(bool(s.get("one_on_one"))),
        "open_goal": int(bool(s.get("open_goal"))),
        "under_pressure": int(bool(ev.get("under_pressure"))),
        "defenders_in_cone": defenders_in_cone,
        "gk_distance": gk_dist,
        "gk_off_line": gk_off_line,
        "statsbomb_xg": s["statsbomb_xg"],
        "goal": int(s["outcome"]["name"] == "Goal"),
    }


def load_shots() -> pd.DataFrame:
    matches = json.loads((RAW / "matches.json").read_text(encoding="utf-8"))
    rows = []
    for m in matches:
        events = json.loads((RAW / "events" / f"{m['match_id']}.json").read_text(encoding="utf-8"))
        for ev in events:
            if ev["type"]["name"] == "Shot" and ev["period"] <= 4:  # exclude shootouts
                rows.append(shot_row(ev, m["match_id"]))
    df = pd.DataFrame(rows)
    for c in ["gk_distance", "gk_off_line"]:
        df[c] = df[c].fillna(df[c].median())
    return df


# ---------------------------------------------------------------- modelling
NUM = ["distance", "angle", "defenders_in_cone", "gk_distance", "gk_off_line",
       "first_time", "one_on_one", "open_goal", "under_pressure"]
CAT = ["body_part", "shot_type", "technique", "play_pattern"]


def models() -> dict:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CAT),
    ])
    base = ColumnTransformer([("num", StandardScaler(), ["distance", "angle"])])
    return {
        "Baseline logistic (distance + angle)": Pipeline([("pre", base), ("clf", LogisticRegression(max_iter=1000))]),
        "Logistic regression (all features)": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))]),
        "Gradient boosting (all features)": Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=30, l2_regularization=1.0, random_state=SEED))]),
    }


def scores(y, p) -> dict:
    return {"ROC AUC": roc_auc_score(y, p), "Log loss": log_loss(y, p), "Brier score": brier_score_loss(y, p)}


# ---------------------------------------------------------------- plots
def draw_half_pitch(ax):
    ax.set_xlim(60, 121); ax.set_ylim(-1, 81); ax.set_aspect("equal"); ax.axis("off")
    lw, c = 1.2, "#4b5563"
    for xs, ys in [([60, 120], [0, 0]), ([60, 120], [80, 80]), ([120, 120], [0, 80]), ([60, 60], [0, 80]),
                   ([102, 120], [18, 18]), ([102, 120], [62, 62]), ([102, 102], [18, 62]),
                   ([114, 120], [30, 30]), ([114, 120], [50, 50]), ([114, 114], [30, 50])]:
        ax.plot(xs, ys, color=c, lw=lw)
    ax.plot([120, 120], [36, 44], color="#111827", lw=4)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_shots()
    pens = df[df.shot_type == "Penalty"]
    npdf = df[df.shot_type != "Penalty"].reset_index(drop=True)
    X, y, groups = npdf[NUM + CAT], npdf["goal"], npdf["match_id"]
    cv = GroupKFold(n_splits=5)

    results, preds = {}, {}
    for name, model in models().items():
        p = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        preds[name] = p
        results[name] = scores(y, p)
    results["StatsBomb xG (industry benchmark)"] = scores(y, npdf["statsbomb_xg"])
    res = pd.DataFrame(results).T.round(4)
    res.to_csv(OUT / "model_comparison.csv")

    best = "Gradient boosting (all features)" if results["Gradient boosting (all features)"]["Log loss"] < \
        results["Logistic regression (all features)"]["Log loss"] else "Logistic regression (all features)"
    npdf["xg"] = preds[best]

    # Feature importance on the final model (fit on all data)
    final = models()[best].fit(X, y)
    imp = permutation_importance(final, X, y, scoring="neg_log_loss", n_repeats=20, random_state=SEED)
    importance = pd.Series(imp.importances_mean, index=NUM + CAT).sort_values(ascending=False)
    importance.round(5).to_csv(OUT / "feature_importance.csv", header=["log_loss_increase"])

    # Player finishing: goals vs out-of-fold xG (non-penalty)
    players = npdf.groupby(["player", "team"]).agg(shots=("goal", "size"), goals=("goal", "sum"), xG=("xg", "sum")).reset_index()
    players["goals_minus_xG"] = players.goals - players.xG
    players["xG_per_shot"] = players.xG / players.shots
    top_players = players[players.shots >= 10].sort_values("goals_minus_xG", ascending=False)
    top_players.round(2).to_csv(OUT / "player_finishing.csv", index=False)

    # Team attacking and defensive xG
    matches = json.loads((RAW / "matches.json").read_text(encoding="utf-8"))
    games = {}
    for m in matches:
        games.setdefault(m["home_team"]["home_team_name"], set()).add(m["match_id"])
        games.setdefault(m["away_team"]["away_team_name"], set()).add(m["match_id"])
    team_for = npdf.groupby("team").agg(np_goals=("goal", "sum"), np_xG=("xg", "sum"), shots=("goal", "size"))
    team_against = pd.Series({t: npdf[(npdf.match_id.isin(ids)) & (npdf.team != t)].xg.sum() for t, ids in games.items()}, name="np_xG_against")
    teams = team_for.join(team_against)
    teams["matches"] = [len(games[t]) for t in teams.index]
    teams["xG_per_match"] = teams.np_xG / teams.matches
    teams["xGA_per_match"] = teams.np_xG_against / teams.matches
    teams["xG_diff_per_match"] = teams.xG_per_match - teams.xGA_per_match
    teams = teams.sort_values("xG_diff_per_match", ascending=False)
    teams.round(2).to_csv(OUT / "team_xg.csv")

    # Figures ---------------------------------------------------------
    plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

    fig, ax = plt.subplots(figsize=(7, 5.6))
    draw_half_pitch(ax)
    miss = npdf[npdf.goal == 0]; goal = npdf[npdf.goal == 1]
    ax.scatter(miss.x, miss.y, s=miss.xg * 400 + 6, c="#94a3b8", alpha=.45, edgecolors="none", label="No goal")
    ax.scatter(goal.x, goal.y, s=goal.xg * 400 + 6, c="#059669", alpha=.85, edgecolors="white", lw=.5, label="Goal")
    ax.set_title(f"World Cup 2022: {len(npdf):,} non-penalty shots (size = model xG)")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "shot_map.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 5))
    for name, p, col in [(best, npdf.xg, "#2563eb"), ("StatsBomb xG", npdf.statsbomb_xg, "#f59e0b")]:
        frac, mean = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(mean, frac, "o-", color=col, label=name)
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", label="Perfect calibration")
    ax.set_xlabel("Predicted goal probability"); ax.set_ylabel("Observed goal rate")
    ax.set_title("Calibration (out-of-fold predictions)"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "calibration.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    importance.iloc[::-1].plot.barh(ax=ax, color="#2563eb")
    ax.set_xlabel("Increase in log loss when feature is shuffled"); ax.set_title(f"Permutation feature importance: {best}")
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    tp = pd.concat([top_players.head(6), top_players.tail(4)])
    colors = ["#059669" if v > 0 else "#dc2626" for v in tp.goals_minus_xG]
    ax.barh(tp.player.iloc[::-1], tp.goals_minus_xG.iloc[::-1], color=colors[::-1])
    ax.axvline(0, color="#374151", lw=.8)
    ax.set_xlabel("Non-penalty goals minus xG"); ax.set_title("Finishing over / under expectation (10+ shots)")
    fig.tight_layout(); fig.savefig(FIG / "player_finishing.png"); plt.close(fig)

    # Summary ----------------------------------------------------------
    summary = {
        "shots_total": int(len(df)), "non_penalty_shots": int(len(npdf)), "np_goals": int(npdf.goal.sum()),
        "penalties": int(len(pens)), "penalty_conversion": round(float(pens.goal.mean()), 3),
        "best_model": best, "matches": len(matches),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(res.to_string())
    print("\nTop features:\n", importance.head(6).round(4).to_string())
    print("\nPlayers:\n", top_players.head(5).round(2).to_string(index=False))
    print(top_players.tail(3).round(2).to_string(index=False))
    print("\nTeams:\n", teams.head(6).round(2).to_string())


if __name__ == "__main__":
    main()
