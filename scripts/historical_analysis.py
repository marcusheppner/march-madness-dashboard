"""
Historical analysis: which pre-tournament metrics separated deep NCAA tournament runs
from early exits, 2022-2026 (plus the same metrics for the season in progress).

Usage:
    python scripts/historical_analysis.py data/processed

Writes to data/processed/analysis/:
    team_metrics.csv        every D1 team-season with adjusted ratings + within-season percentiles
    metric_signal.csv       how strongly each metric tracked tournament success
    finish_profiles.csv     median percentile on each metric, by tournament finish
    thresholds.csv          share of Final Four teams / champions above key percentile cutoffs
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(sys.argv[1])
OUT = D / "analysis"
OUT.mkdir(exist_ok=True)

g = pd.read_csv(D / "team_season_pre_tournament.csv")
tg = pd.read_parquet(D / "team_games")
ps = pd.read_csv(D / "player_season_pre_tournament.csv")

HOME_EDGE = 0.014   # home teams score ~1.4% more per possession; neutral = 0

# ---------- 1. opponent-adjusted efficiency (iterative, KenPom-style) ----------
def adjusted_ratings(games, n_iter=25):
    """games: one row per team-game (D1 vs D1, regular season) with ppp/opp ppp and venue."""
    avg = games.pts.sum() / games.poss.sum() * 100
    off = games.groupby("team_id").apply(lambda x: x.pts.sum() / x.poss.sum() * 100)
    dfn = games.groupby("team_id").apply(lambda x: x.opp_pts.sum() / x.opp_poss.sum() * 100)
    loc = np.select([games.neutral_site == True, games.home_away == "home"], [0, 1], -1)
    gw = games.assign(loc=loc, oe=games.pts / games.poss * 100, de=games.opp_pts / games.opp_poss * 100)
    for _ in range(n_iter):
        o_def = gw.opponent_id.map(dfn)
        o_off = gw.opponent_id.map(off)
        venue = 1 + HOME_EDGE * gw["loc"]
        adj_o = gw.oe / venue * avg / o_def           # scoring vs an average defense, neutral floor
        adj_d = gw.de * venue * avg / o_off            # allowing vs an average offense, neutral floor
        new_off = (adj_o * gw.poss).groupby(gw.team_id).sum() / gw.poss.groupby(gw.team_id).sum()
        new_def = (adj_d * gw.opp_poss).groupby(gw.team_id).sum() / gw.opp_poss.groupby(gw.team_id).sum()
        off, dfn = new_off, new_def
    return pd.DataFrame({"adj_off": off, "adj_def": dfn, "adj_net": off - dfn})


d1_ids = g[["season", "team_id"]]
reg = tg[(tg.game_type == "regular_season") & tg.is_d1].merge(
    d1_ids.rename(columns={"team_id": "opponent_id"}), on=["season", "opponent_id"])
reg = reg[(reg.poss > 0) & (reg.opp_poss > 0)]

adj = []
for y, part in reg.groupby("season"):
    a = adjusted_ratings(part).reset_index().rename(columns={"index": "team_id"})
    a["season"] = y
    adj.append(a)
adj = pd.concat(adj)
g = g.merge(adj, on=["season", "team_id"], how="left")

# adjusted strength of schedule: average adj_net of opponents
opp_net = reg[["season", "team_id", "opponent_id"]].merge(
    adj.rename(columns={"team_id": "opponent_id", "adj_net": "opp_adj_net"})[["season", "opponent_id", "opp_adj_net"]],
    on=["season", "opponent_id"])
g = g.merge(opp_net.groupby(["season", "team_id"]).opp_adj_net.mean().rename("adj_sos").reset_index(),
            on=["season", "team_id"], how="left")

# ---------- 2. late-season form: opponent-adjusted margin over the last 10 games ----------
r = reg.merge(adj.rename(columns={"team_id": "opponent_id", "adj_net": "opp_adj_net"})[["season", "opponent_id", "opp_adj_net"]],
              on=["season", "opponent_id"])
r["game_net"] = r.pts / r.poss * 100 - r.opp_pts / r.opp_poss * 100 + r.opp_adj_net
r = r.sort_values("game_date")
last10 = r.groupby(["season", "team_id"]).tail(10).groupby(["season", "team_id"]).game_net.mean()
g = g.merge(last10.rename("last10_form").reset_index(), on=["season", "team_id"], how="left")
g["form_vs_season"] = g.last10_form - g.adj_net

# ---------- 3. roster shape ----------
p = ps.merge(d1_ids, on=["season", "team_id"])
p = p.sort_values(["season", "team_id", "minutes"], ascending=[True, True, False])
team_pts = p.groupby(["season", "team_id"]).points.sum()
team_min = p.groupby(["season", "team_id"]).minutes.sum()
roster = pd.DataFrame({
    "top_scorer_pts_share": p.groupby(["season", "team_id"]).points.max() / team_pts,
    "top5_min_share": p.groupby(["season", "team_id"]).head(5).groupby(["season", "team_id"]).minutes.sum() / team_min,
    "best_player_ts": p[p.minutes >= p.groupby(["season", "team_id"]).minutes.transform("max") * 0.6]
                       .sort_values("points", ascending=False).groupby(["season", "team_id"]).ts_pct.first(),
}).reset_index()
g = g.merge(roster, on=["season", "team_id"], how="left")

# ---------- 4. within-season percentiles (100 = best in D1 that season) ----------
METRICS = {  # metric: (label, higher_is_better)
    "adj_net": ("Adjusted net efficiency", True),
    "adj_off": ("Adjusted offense", True),
    "adj_def": ("Adjusted defense", False),
    "adj_sos": ("Strength of schedule", True),
    "win_pct": ("Win %", True),
    "last10_form": ("Last-10-game form", True),
    "form_vs_season": ("Form vs. season average", True),
    "tempo": ("Tempo", True),
    "efg_pct": ("Effective FG%", True),
    "tov_pct": ("Turnover rate", False),
    "oreb_pct": ("Offensive rebound %", True),
    "ft_rate": ("Free throw rate", True),
    "opp_efg_pct": ("Opponent eFG% (defense)", False),
    "opp_tov_pct": ("Forced turnover rate", True),
    "dreb_pct": ("Defensive rebound %", True),
    "opp_ft_rate": ("Opponent FT rate", False),
    "fg3_rate": ("3-point attempt rate", True),
    "fg3_pct": ("3-point %", True),
    "opp_fg3_pct": ("Opponent 3-point %", False),
    "ft_pct": ("Free throw %", True),
    "ast_rate": ("Assist rate", True),
    "top_scorer_pts_share": ("Top scorer's share of points", True),
    "top5_min_share": ("Top-5 players' share of minutes", True),
    "best_player_ts": ("Best player's true shooting %", True),
}
for m, (_, hib) in METRICS.items():
    g[m + "_pctl"] = g.groupby("season")[m].rank(pct=True, ascending=hib).mul(100).round(1)
g.round(4).to_csv(OUT / "team_metrics.csv", index=False)

# ---------- 4b. seeds and wins vs. seed expectation ----------
# Expected bracket wins per appearance by seed, 1985 onward (NCAA.com, Mar 2022). First Four wins excluded.
EXPECTED_WINS = {1: 3.36, 2: 2.37, 3: 1.83, 4: 1.51, 5: 1.12, 6: 1.07, 7: 0.90, 8: 0.71,
                 9: 0.59, 10: 0.62, 11: 0.64, 12: 0.52, 13: 0.26, 14: 0.17, 15: 0.08, 16: 0.007}
seeds_file = D.parent / "manual" / "seeds.csv"
if seeds_file.exists():
    sd = pd.read_csv(seeds_file)[["season", "team_id", "seed", "region"]].dropna(subset=["seed"])
    g = g.merge(sd, on=["season", "team_id"], how="left")
    g["expected_wins"] = g.seed.map(EXPECTED_WINS)
    g["wins_vs_seed"] = (g.bracket_wins - g.expected_wins).round(3)
else:
    g["seed"] = g["region"] = g["expected_wins"] = g["wins_vs_seed"] = np.nan
g.round(4).to_csv(OUT / "team_metrics.csv", index=False)

# ---------- 5. which metrics tracked success? (completed seasons, tournament teams) ----------
t = g[g.made_ncaa == True].copy()
t["sweet16"] = t.bracket_wins >= 2
t["elite8"] = t.bracket_wins >= 3
t["final4"] = t.bracket_wins >= 4


def auc(score, label):
    """Probability a random team that reached the bar outranks a random team that didn't."""
    r_ = score.rank()
    n1, n0 = label.sum(), (~label).sum()
    return (r_[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


rows = []
for m, (label, _) in METRICS.items():
    s = t[m + "_pctl"]
    rows.append({"metric": m, "label": label,
                 "corr_with_wins": round(s.rank().corr(t.bracket_wins.rank()), 3),   # Spearman, without scipy
                 "auc_sweet16": round(auc(s, t.sweet16), 3),
                 "auc_elite8": round(auc(s, t.elite8), 3),
                 "auc_final4": round(auc(s, t.final4), 3),
                 "median_pctl_final4": t.loc[t.final4, m + "_pctl"].median(),
                 "median_pctl_r64_exit": t.loc[t.bracket_wins == 0, m + "_pctl"].median(),
                 # signal beyond seeding: does the metric explain who beat their seed's expectation?
                 "corr_with_wins_vs_seed": round(s.rank().corr(t.wins_vs_seed.rank()), 3) if t.wins_vs_seed.notna().any() else None})
signal = pd.DataFrame(rows).sort_values("auc_elite8", ascending=False)
signal.to_csv(OUT / "metric_signal.csv", index=False)

# ---------- 6. median percentile by finish ----------
finish_order = ["Champion", "Lost Championship", "Lost Final Four", "Lost Elite 8",
                "Lost Sweet 16", "Lost Round of 32", "Lost Round of 64", "Lost First Four"]
prof = t.groupby("finish")[[m + "_pctl" for m in METRICS]].median().reindex(finish_order)
prof.insert(0, "teams", t.finish.value_counts().reindex(finish_order))
prof.round(1).to_csv(OUT / "finish_profiles.csv")

# ---------- 7. thresholds ----------
groups = {"Champions": t[t.bracket_wins == 6], "Final Four": t[t.final4], "Elite 8+": t[t.elite8],
          "All tournament teams": t}
thr = []
for name, grp in groups.items():
    row = {"group": name, "teams": len(grp)}
    for cut in (90, 95, 97):
        row[f"adj_net_top{100-cut}pct"] = round((grp.adj_net_pctl >= cut).mean(), 2)
    for cut in (80, 90):
        row[f"off_and_def_both_top{100-cut}pct"] = round(((grp.adj_off_pctl >= cut) & (grp.adj_def_pctl >= cut)).mean(), 2)
    thr.append(row)
pd.DataFrame(thr).to_csv(OUT / "thresholds.csv", index=False)

print(signal.to_string(index=False))
