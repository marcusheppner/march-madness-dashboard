"""
Export the small data file the website reads: site/data/contenders.json

Usage:
    python scripts/export_site.py data/processed site

It holds the current season's D1 teams (key ratings + within-season percentiles),
the five "contender checks", and how often past champions / Final Four teams
passed each check, so the page needs no other data.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(sys.argv[1])
SITE = Path(sys.argv[2])
(SITE / "data").mkdir(parents=True, exist_ok=True)

g = pd.read_csv(D / "analysis" / "team_metrics.csv")
loc = (pd.read_parquet(D / "team_games", columns=["team_id", "team_location"])
       .drop_duplicates("team_id").set_index("team_id").team_location)
g["name"] = g.team_id.map(loc).fillna(g.team)
stamp = json.loads((D / "last_updated.json").read_text())


def in_trapezoid(season_rows):
    """Top 10% in adjusted net efficiency, inside a tempo band that widens toward the top."""
    s = season_rows
    b, top = s.adj_net.quantile(0.9), s.adj_net.max() + 2
    bl, br = s.tempo.quantile(0.25), s.tempo.quantile(0.75)
    tl, tr = s.tempo.quantile(0.05), s.tempo.quantile(0.95)
    f = ((s.adj_net - b) / (top - b)).clip(0, 1)
    return (s.adj_net >= b) & (s.tempo >= bl + (tl - bl) * f) & (s.tempo <= br + (tr - br) * f)


g["trapezoid"] = False
for y, part in g.groupby("season"):
    g.loc[part.index, "trapezoid"] = in_trapezoid(part)

# The five checks, each drawn from the 2022-2026 analysis
CHECKS = [
    {"id": "elite", "label": "Elite overall", "rule": "Top 3% in adjusted net efficiency",
     "test": lambda d: d.adj_net_pctl >= 97},
    {"id": "balanced", "label": "Balanced", "rule": "Top 20% in both adjusted offense and defense",
     "test": lambda d: (d.adj_off_pctl >= 80) & (d.adj_def_pctl >= 80)},
    {"id": "tested", "label": "Battle-tested", "rule": "Top 10% in strength of schedule",
     "test": lambda d: d.adj_sos_pctl >= 90},
    {"id": "form", "label": "In form", "rule": "Top 10% in opponent-adjusted form over the last 10 games",
     "test": lambda d: d.last10_form_pctl >= 90},
    {"id": "trapezoid", "label": "In the trapezoid", "rule": "Inside the tempo-vs-efficiency contender zone",
     "test": lambda d: d.trapezoid.astype(bool)},
]
for c in CHECKS:
    g["chk_" + c["id"]] = c["test"](g).fillna(False).astype(bool)
g["checks_met"] = g[["chk_" + c["id"] for c in CHECKS]].sum(axis=1)

hist = g[g.made_ncaa == True]
champs, f4 = hist[hist.bracket_wins == 6], hist[hist.bracket_wins >= 4]
checks_out = []
for c in CHECKS:
    col = "chk_" + c["id"]
    checks_out.append({"id": c["id"], "label": c["label"], "rule": c["rule"],
                       "champions": int(champs[col].sum()), "champions_of": len(champs),
                       "final_four": int(f4[col].sum()), "final_four_of": len(f4),
                       "field_pct": round(100 * hist[col].mean())})
all5 = {"champions": int((champs.checks_met == 5).sum()), "final_four": int((f4.checks_met >= 4).sum())}

cur = g[g.season == stamp["current_season"]].copy().sort_values("adj_net", ascending=False)
cur["rank"] = range(1, len(cur) + 1)
r1 = lambda v: None if pd.isna(v) else round(float(v), 1)
teams = [{
    "rank": int(t["rank"]), "team": t["name"], "w": int(t.wins), "l": int(t.losses),
    "net": r1(t.adj_net), "net_p": r1(t.adj_net_pctl),
    "off": r1(t.adj_off), "off_p": r1(t.adj_off_pctl),
    "def": r1(t.adj_def), "def_p": r1(t.adj_def_pctl),
    "sos": r1(t.adj_sos), "sos_p": r1(t.adj_sos_pctl),
    "form": r1(t.last10_form), "form_p": r1(t.last10_form_pctl),
    "tempo": r1(t.tempo),
    "checks": [c["id"] for c in CHECKS if t["chk_" + c["id"]]],
} for _, t in cur.iterrows()]

out = {"updated": stamp["latest_game_date"], "season": stamp["current_season"],
       "games": stamp["current_season_games"], "history_seasons": sorted(int(s) for s in hist.season.unique()), "history_teams": int(len(hist)),
       "checks": checks_out, "history_all": all5, "teams": teams}
(SITE / "data" / "contenders.json").write_text(json.dumps(out, separators=(",", ":")))
print(f"{len(teams)} teams; checks:", [(c["label"], c["champions"], c["final_four"]) for c in checks_out], all5)
