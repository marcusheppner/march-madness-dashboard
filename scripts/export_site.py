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

# conference
cf_file = D / "team_conferences.csv"
if cf_file.exists():
    cf = pd.read_csv(cf_file)
    cf = cf[cf.season == stamp["current_season"]].set_index("team_id")
    cur["conf"] = cur.team_id.map(cf.conf)
    cur["conference"] = cur.team_id.map(cf.conference)
else:
    cur["conf"] = cur["conference"] = None

# 7-day movement: re-rate the season using only games played at least a week before the latest game
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ratings import adjusted_ratings, d1_regular_games  # noqa: E402
MOVE_DAYS = 7
latest = pd.Timestamp(stamp["latest_game_date"])
cutoff = latest - pd.Timedelta(days=MOVE_DAYS)
tg_cur = pd.read_parquet(D / "team_games" / f"team_games_{stamp['current_season']}.parquet")
reg_cur = d1_regular_games(tg_cur, cur[["season", "team_id"]])
before = reg_cur[pd.to_datetime(reg_cur.game_date).dt.tz_localize(None) <= cutoff]
move_from = None
if len(before) and before.team_id.nunique() > 0.9 * len(cur):
    then = adjusted_ratings(before)
    then = then[then.index.isin(cur.team_id)].sort_values("adj_net", ascending=False)
    then["rank_then"] = range(1, len(then) + 1)
    cur["rank_then"] = cur.team_id.map(then.rank_then)
    cur["net_then"] = cur.team_id.map(then.adj_net)
    move_from = str(pd.to_datetime(before.game_date).max())[:10]
else:
    cur["rank_then"] = cur["net_then"] = np.nan
r1 = lambda v: None if pd.isna(v) else round(float(v), 1)
teams = [{
    "id": int(t.team_id), "rank": int(t["rank"]), "team": t["name"], "w": int(t.wins), "l": int(t.losses),
    "net": r1(t.adj_net), "net_p": r1(t.adj_net_pctl),
    "off": r1(t.adj_off), "off_p": r1(t.adj_off_pctl),
    "def": r1(t.adj_def), "def_p": r1(t.adj_def_pctl),
    "sos": r1(t.adj_sos), "sos_p": r1(t.adj_sos_pctl),
    "form": r1(t.last10_form), "form_p": r1(t.last10_form_pctl),
    "tempo": r1(t.tempo), "conf": None if pd.isna(t.get("conf")) else t.conf,
    "move": None if pd.isna(t.rank_then) else int(t.rank_then) - int(t["rank"]),
    "rank_then": None if pd.isna(t.rank_then) else int(t.rank_then), "net_then": r1(t.net_then),
    "checks": [c["id"] for c in CHECKS if t["chk_" + c["id"]]],
} for _, t in cur.iterrows()]

out = {"updated": stamp["latest_game_date"], "move_from": move_from, "move_days": MOVE_DAYS, "season": stamp["current_season"],
       "games": stamp["current_season_games"], "history_seasons": sorted(int(s) for s in hist.season.unique()), "history_teams": int(len(hist)),
       "checks": checks_out, "history_all": all5, "teams": teams}
(SITE / "data" / "contenders.json").write_text(json.dumps(out, separators=(",", ":")))
print(f"{len(teams)} teams; checks:", [(c["label"], c["champions"], c["final_four"]) for c in checks_out], all5)


# ---------- "Looks like": most similar past tournament teams ----------
# Compared on standardized scores within each season (z-scores among D1 teams), which keep
# elite-vs-good gaps that percentiles squeeze together at the top and line up different eras.
SIM = {"adj_net": 4, "adj_off": 2, "adj_def": 2, "adj_sos": 1, "tempo": 1, "efg_pct": 1, "tov_pct": 1, "oreb_pct": 1,
       "ft_rate": .5, "opp_efg_pct": 1, "opp_tov_pct": 1, "dreb_pct": .5, "fg3_rate": 1}
FLIP = {"adj_def", "tov_pct", "opp_efg_pct"}   # lower is better: flip so higher z = better everywhere
for k in SIM:
    z = g.groupby("season")[k].transform(lambda x: (x - x.mean()) / x.std())
    g[k + "_z"] = -z if k in FLIP else z
hist = g[g.made_ncaa == True]
cur = cur.join(g[[k + "_z" for k in SIM]])
hp = hist[[k + "_z" for k in SIM]].to_numpy(float)
w = np.array(list(SIM.values()))
hist_meta = hist[["season", "name", "finish", "bracket_wins"]].copy()
hist_meta["seed"] = hist["seed"] if "seed" in hist else np.nan


def matches(row, k=3):
    v = row[[m + "_z" for m in SIM]].to_numpy(float)
    d = np.sqrt((((hp - v) ** 2) * w).sum(axis=1) / w.sum())   # weighted RMS distance, in standard deviations
    idx = np.argsort(d)[:k]
    return [{"team": hist_meta.iloc[i]["name"], "season": int(hist_meta.iloc[i].season),
             "finish": hist_meta.iloc[i].finish, "wins": int(hist_meta.iloc[i].bracket_wins),
             "seed": None if pd.isna(hist_meta.iloc[i].seed) else int(hist_meta.iloc[i].seed),
             "sim": round(max(0.0, 100 - 40 * float(d[i])), 1)} for i in idx]


cur_matches = {int(r.team_id): matches(r) for _, r in cur.iterrows()}
for t in teams:
    t["like"] = cur_matches[t["id"]][0]
out["teams"] = teams
(SITE / "data" / "contenders.json").write_text(json.dumps(out, separators=(",", ":")))

# ---------- per-team profile files ----------
PROFILE_GROUPS = [
    ("Overall", [("adj_net", "Adjusted net efficiency", "+"), ("adj_off", "Adjusted offense", ""), ("adj_def", "Adjusted defense", ""),
                 ("adj_sos", "Strength of schedule", "+"), ("last10_form", "Last-10-game form", "+"), ("win_pct", "Win %", "%")]),
    ("Shooting", [("efg_pct", "Effective FG%", "%"), ("fg3_pct", "3-point %", "%"), ("fg3_rate", "3-point attempt rate", "%"),
                  ("ft_pct", "Free throw %", "%"), ("ft_rate", "Free throw rate", "%"), ("ast_rate", "Assist rate", "%")]),
    ("Possessions", [("tov_pct", "Turnover rate", "%"), ("opp_tov_pct", "Forced turnover rate", "%"), ("oreb_pct", "Offensive rebound %", "%"),
                     ("dreb_pct", "Defensive rebound %", "%")]),
    ("Defense", [("opp_efg_pct", "Opponent eFG%", "%"), ("opp_fg3_pct", "Opponent 3-point %", "%"), ("opp_ft_rate", "Opponent FT rate", "%")]),
    ("Style", [("tempo", "Tempo (possessions/game)", ""), ("top5_min_share", "Top-5 minutes share", "%"),
               ("top_scorer_pts_share", "Top scorer's share of points", "%")]),
]
season = stamp["current_season"]
ranks = cur.set_index("team_id")["rank"]
adj_net = cur.set_index("team_id").adj_net

tg = pd.read_parquet(D / "team_games" / f"team_games_{season}.parquet")
tg = tg[(tg.game_type != "other_postseason") | True].sort_values("game_date")

# --- close games and record luck (context only: our clutch test found close-game results don't repeat) ---
from math import erf, sqrt
_ci = cur.set_index("team_id")
_reg = d1_regular_games(tg, cur[["season", "team_id"]])
_eff = float(_reg.pts.sum() / _reg.poss.sum() * 100); _tmp = float(((_reg.poss + _reg.opp_poss) / 2).mean())
def _pwin(a, b, loc):
    h = 1 + 0.014 * loc; t = _ci.tempo[a] * _ci.tempo[b] / _tmp
    pa = _ci.adj_off[a] * _ci.adj_def[b] / _eff * h * t / 100; pb = _ci.adj_off[b] * _ci.adj_def[a] / _eff / h * t / 100
    return 0.5 * (1 + erf(0.83 * (pa - pb) / 11.3 / sqrt(2)))
close_by_team, recent_by_team = {}, {}
for tid, gms in tg[tg.team_id.isin(_ci.index)].groupby("team_id"):
    d1g = gms[gms.opponent_id.isin(_ci.index)]
    loc = np.where(d1g.neutral_site == True, 0, np.where(d1g.home_away == "home", 1, -1))
    exp_w = sum(_pwin(tid, int(o), l) for o, l in zip(d1g.opponent_id, loc))
    cl = gms[(gms.pts - gms.opp_pts).abs() <= 5]
    close_by_team[int(tid)] = {"w": int(cl.win.sum()), "l": int((~cl.win.astype(bool)).sum()),
                               "luck": round(float(d1g.win.sum() - exp_w), 1), "n_d1": int(len(d1g))}
opp_name = (pd.read_parquet(D / "team_games", columns=["team_id", "team_location"])
            .drop_duplicates("team_id").set_index("team_id").team_location)

pg = pd.read_parquet(D / "player_games" / f"player_games_{season}.parquet")
num_cols = ["minutes", "points", "field_goals_made", "field_goals_attempted", "three_point_field_goals_made",
            "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted", "rebounds", "assists",
            "steals", "blocks", "turnovers"]
for c in num_cols:
    pg[c] = pd.to_numeric(pg[c], errors="coerce").fillna(0)
pg = pg[(pg.game_type == "regular_season") & (pg.did_not_play != True) & (pg.minutes > 0)]
pl = pg.groupby(["team_id", "athlete_id"]).agg(
    player=("player", "last"), pos=("pos", "last"), gp=("game_id", "nunique"),
    **{c: (c, "sum") for c in num_cols}).reset_index()
team_min = pg.groupby("team_id").minutes.sum() / 5          # minutes the team played
pl["pct_min"] = 100 * pl.minutes / pl.team_id.map(team_min)
pl["mpg"] = pl.minutes / pl.gp
pl["ppg"], pl["rpg"], pl["apg"] = pl.points / pl.gp, pl.rebounds / pl.gp, pl.assists / pl.gp
pl["spg"], pl["bpg"] = pl.steals / pl.gp, pl.blocks / pl.gp
pl["ts_pct"] = 100 * pl.points / (2 * (pl.field_goals_attempted + 0.44 * pl.free_throws_attempted)).replace(0, np.nan)
pl["fg3_pct"] = 100 * pl.three_point_field_goals_made / pl.three_point_field_goals_attempted.replace(0, np.nan)
pl["fg_pct"] = 100 * pl.field_goals_made / pl.field_goals_attempted.replace(0, np.nan)
pl["ft_pct"] = 100 * pl.free_throws_made / pl.free_throws_attempted.replace(0, np.nan)
pl["d1"] = pl.team_id.isin(cur.team_id)
QUALIFY = 35.0   # % of team minutes needed for a player percentile
pl["qualified"] = pl.d1 & (pl.pct_min >= QUALIFY)
q = pl[pl.qualified]
PSTATS = ["ppg", "rpg", "apg", "spg", "bpg", "ts_pct", "fg_pct", "fg3_pct", "ft_pct"]
MIN_ATT = {"fg3_pct": q.three_point_field_goals_attempted >= q.gp,     # 1+ three per game
           "ft_pct": q.free_throws_attempted >= q.gp}                  # 1+ free throw per game
for c in PSTATS:
    base = q[MIN_ATT[c]] if c in MIN_ATT else q
    pl[c + "_p"] = np.nan
    pl.loc[base.index, c + "_p"] = base[c].rank(pct=True).mul(100)
pl.loc[~pl.qualified, [c + "_p" for c in PSTATS]] = np.nan

(SITE / "data" / "teams").mkdir(exist_ok=True)
for _, r in cur.iterrows():
    tid = int(r.team_id)
    groups = [{"name": gname, "stats": [{"key": k, "label": lab, "fmt": f,
                                          "v": None if pd.isna(r.get(k)) else round(float(r[k]) * (100 if f == "%" and k not in ("win_pct",) and abs(r[k]) <= 1.5 else 1), 1),
                                          "p": r1(r.get(k + "_pctl"))} for k, lab, f in stats]} for gname, stats in PROFILE_GROUPS]
    for gr in groups:
        for st in gr["stats"]:
            if st["key"] == "win_pct" and st["v"] is not None:
                st["v"] = round(float(r.win_pct) * 100, 1)
    games = []
    for _, gm in tg[tg.team_id == tid].iterrows():
        oid = int(gm.opponent_id) if not pd.isna(gm.opponent_id) else None
        d1opp = oid in adj_net.index
        margin = 100 * (gm.pts / gm.poss - gm.opp_pts / gm.opp_poss) if gm.poss and gm.opp_poss else None
        games.append({"date": str(gm.game_date)[:10], "opp": opp_name.get(oid, gm.opponent),
                      "opp_rank": int(ranks[oid]) if d1opp else None,
                      "site": "N" if gm.neutral_site == True else ("H" if gm.home_away == "home" else "A"),
                      "pts": int(gm.pts), "opp_pts": int(gm.opp_pts), "win": bool(gm.win),
                      "adj": round(margin + float(adj_net[oid]), 1) if (margin is not None and d1opp) else None,
                      "type": gm.game_type})
    roster = []
    for _, pr in pl[pl.team_id == tid].sort_values("minutes", ascending=False).iterrows():
        roster.append({"name": pr.player, "pos": None if pd.isna(pr.pos) else pr.pos, "gp": int(pr.gp),
                       "pct_min": round(pr.pct_min, 1), "mpg": round(pr.mpg, 1), "q": bool(pr.qualified),
                       **{c: (None if pd.isna(pr[c]) else round(float(pr[c]), 1)) for c in PSTATS},
                       **{c + "_p": (None if pd.isna(pr[c + "_p"]) else round(float(pr[c + "_p"]))) for c in PSTATS}})
    prof = {"id": tid, "team": r["name"], "rank": int(r["rank"]), "conference": None if pd.isna(r.get("conference")) else r.conference, "w": int(r.wins), "l": int(r.losses),
            "checks": [c["id"] for c in CHECKS if r["chk_" + c["id"]]], "groups": groups,
            "games": games, "roster": roster, "qualify": QUALIFY, "like": cur_matches[tid], "close": close_by_team.get(tid),
            "updated": stamp["latest_game_date"], "season": season}
    (SITE / "data" / "teams" / f"{tid}.json").write_text(json.dumps(prof, separators=(",", ":")))
print("profiles written:", len(cur), "| qualified players:", int(pl.qualified.sum()))


# ---------- scatterplots tab: site/data/scatter.json ----------
# Shot quality (opponent-adjusted eFG%) and shot volume (shot attempts per 100 possessions,
# which equals 100 + offensive rebounds minus turnovers per 100 possessions, almost exactly).
tg_all = pd.read_parquet(D / "team_games")
d1_all = g[["season", "team_id"]]
rg = d1_regular_games(tg_all, d1_all)
def_efg = (rg.groupby(["season", "team_id"])[["opp_fgm", "opp_fg3m", "opp_fga"]].sum()
           .pipe(lambda x: (x.opp_fgm + 0.5 * x.opp_fg3m) / x.opp_fga).rename("def_efg").reset_index())
lg_efg = rg.groupby("season")[["fgm", "fg3m", "fga"]].sum().pipe(lambda x: (x.fgm + 0.5 * x.fg3m) / x.fga)
rg = rg.merge(def_efg.rename(columns={"team_id": "opponent_id", "def_efg": "opp_def_efg"}), on=["season", "opponent_id"])
sq = rg.groupby(["season", "team_id"]).agg(fgm=("fgm", "sum"), fg3m=("fg3m", "sum"), fga=("fga", "sum"), fta=("fta", "sum"),
                                         poss=("poss", "sum"), opp_poss=("opp_poss", "sum"), oreb=("oreb", "sum"),
                                         opp_tov=("opp_tov", "sum"), opp_def=("opp_def_efg", "mean")).reset_index()
# extra chances created: offensive rebounds plus turnovers forced, per 100 possessions
sq["extra100"] = 100 * (sq.oreb + sq.opp_tov) / ((sq.poss + sq.opp_poss) / 2)
sq["adj_efg"] = 100 * ((sq.fgm + 0.5 * sq.fg3m) / sq.fga - (sq.opp_def - sq.season.map(lg_efg)))
sq["shots100"] = 100 * (sq.fga + 0.44 * sq.fta) / sq.poss
for c in ("adj_efg", "shots100", "extra100"):
    sq[c + "_p"] = sq.groupby("season")[c].rank(pct=True).mul(100)
g2 = g.merge(sq[["season", "team_id", "adj_efg", "shots100", "extra100", "adj_efg_p", "shots100_p", "extra100_p"]], on=["season", "team_id"], how="left")
h2 = g2[g2.made_ncaa == True]
c2 = g2[g2.season == stamp["current_season"]].merge(cur[["team_id", "rank", "conf"]], on="team_id")

f1 = lambda v: None if pd.isna(v) else round(float(v), 1)
HIST_KEYS = ["adj_net", "adj_off", "adj_def", "adj_sos", "last10_form", "adj_efg", "shots100", "extra100"]
hist_rows = [{"team": r["name"], "season": int(r.season), "seed": None if pd.isna(r.seed) else int(r.seed),
              "finish": r.finish, "wins": int(r.bracket_wins),
              **{k: f1(r[k]) for k in HIST_KEYS}, **{k + "_p": f1(r[k + "_pctl"] if k + "_pctl" in r else r[k + "_p"]) for k in HIST_KEYS}}
             for _, r in h2.iterrows()]
cur_rows = [{"id": int(r.team_id), "team": r["name"], "conf": None if pd.isna(r.conf) else r.conf, "rank": int(r["rank"]),
             "w": int(r.wins), "l": int(r.losses), "tempo": f1(r.tempo), "adj_net": f1(r.adj_net),
             "adj_efg": f1(r.adj_efg), "shots100": f1(r.shots100), "extra100": f1(r.extra100),
             "adj_efg_p": f1(r.adj_efg_p), "shots100_p": f1(r.shots100_p), "extra100_p": f1(r.extra100_p),
             "trap": bool(r.trapezoid)} for _, r in c2.iterrows()]
s_cur = g[g.season == stamp["current_season"]]
zone = {"bottom": f1(s_cur.adj_net.quantile(0.9)), "top": f1(s_cur.adj_net.max() + 2),
        "bl": f1(s_cur.tempo.quantile(0.25)), "br": f1(s_cur.tempo.quantile(0.75)),
        "tl": f1(s_cur.tempo.quantile(0.05)), "tr": f1(s_cur.tempo.quantile(0.95))}
e8 = h2.bracket_wins >= 3
# split the tournament field at its own medians (most tournament teams are above the D1 median)
med_q = float(h2.adj_efg_p.median())
quad, quad_split = {}, {"quality_p": round(med_q, 1)}
for xk in ("extra100", "shots100"):
    med_x = float(h2[xk + "_p"].median())
    hiq, hiv = h2.adj_efg_p >= med_q, h2[xk + "_p"] >= med_x
    quad[xk] = {name: {"teams": int(m.sum()), "elite8_pct": round(100 * float(e8[m].mean()), 1) if m.sum() else None}
                for name, m in {"both": hiq & hiv, "quality": hiq & ~hiv, "volume": ~hiq & hiv, "neither": ~hiq & ~hiv}.items()}
    quad_split[xk + "_p"] = round(med_x, 1)
trap_hist = {"champions": int(champs.trapezoid.sum()), "final_four": int(f4.trapezoid.sum()),
             "field_pct": round(100 * float(hist.trapezoid.mean()))}
(SITE / "data" / "scatter.json").write_text(json.dumps(
    {"updated": stamp["latest_game_date"], "season": stamp["current_season"], "hist": hist_rows, "cur": cur_rows,
     "zone": zone, "quadrants": quad, "quad_split": quad_split,
     "trap_hist": trap_hist}, separators=(",", ":")))
print("scatter.json:", len(hist_rows), "tournament teams,", len(cur_rows), "current teams | quadrants", quad, "| trapezoid", trap_hist)


# ---------- matchups tab: site/data/matchup.json ----------
# Projection calibrated on 9,813 Feb-March games (2022-2026) predicted from ratings built before Feb 1:
# win probabilities matched actual results within a few points in every 10% band.
MATCHUP_MODEL = {"margin_shrink": 0.83, "extra_coef": 0.083, "sigma": 11.3, "home_edge": 0.014}
season = stamp["current_season"]
reg_now = d1_regular_games(tg_all[tg_all.season == season], cur[["season", "team_id"]])
avg_eff = float(reg_now.pts.sum() / reg_now.poss.sum() * 100)
avg_tempo = float(((reg_now.poss + reg_now.opp_poss) / 2).mean())
gv = reg_now.groupby("team_id")[["opp_oreb", "tov", "poss", "opp_poss"]].sum()
given100 = 100 * (gv.opp_oreb + gv.tov) / ((gv.poss + gv.opp_poss) / 2)
MSTATS = ["adj_net", "adj_off", "adj_def", "adj_sos", "last10_form", "tempo", "efg_pct", "fg3_pct", "fg3_rate", "tov_pct",
          "oreb_pct", "dreb_pct", "opp_efg_pct", "opp_tov_pct", "opp_fg3_pct", "ft_pct", "ft_rate", "opp_ft_rate"]
PCT_STATS = {"efg_pct", "fg3_pct", "fg3_rate", "tov_pct", "oreb_pct", "dreb_pct", "opp_efg_pct", "opp_tov_pct", "opp_fg3_pct", "ft_pct", "ft_rate", "opp_ft_rate"}
sq_now = c2.set_index("team_id")
mrows = []
for _, r in cur.iterrows():
    tid = int(r.team_id)
    row = {"id": tid, "team": r["name"], "conf": None if pd.isna(r.get("conf")) else r.conf, "rank": int(r["rank"]),
           "w": int(r.wins), "l": int(r.losses), "checks": [c["id"] for c in CHECKS if r["chk_" + c["id"]]],
           "like": cur_matches[tid][0],
           "extra100": f1(sq_now.extra100.get(tid)), "extra100_p": f1(sq_now.extra100_p.get(tid)), "given100": f1(given100.get(tid))}
    last = tg[tg.team_id == tid].sort_values("game_date").tail(10)
    row["recent"] = [{"d": str(gm.game_date)[:10], "o": opp_name.get(int(gm.opponent_id), gm.opponent) if not pd.isna(gm.opponent_id) else gm.opponent,
                      "s": "N" if gm.neutral_site == True else ("H" if gm.home_away == "home" else "A"),
                      "p": int(gm.pts), "op": int(gm.opp_pts), "w": bool(gm.win),
                      "a": (round(100 * (gm.pts / gm.poss - gm.opp_pts / gm.opp_poss) + float(adj_net[int(gm.opponent_id)]), 1)
                            if (gm.poss and gm.opp_poss and not pd.isna(gm.opponent_id) and int(gm.opponent_id) in adj_net.index) else None)}
                     for gm in last.itertuples()]
    for k in MSTATS:
        v = r.get(k)
        row[k] = None if pd.isna(v) else round(float(v) * (100 if k in PCT_STATS else 1), 1)
        row[k + "_p"] = f1(r.get(k + "_pctl"))
    mrows.append(row)
# shot zones: where each team shoots / lets opponents shoot, and how well (current season)
ZONES = ["rim", "short", "long", "corner3", "above3"]
FG_RELIABLE = {"off": {"rim"}, "def": {"rim"}}   # split-half test: only rim FG% (both sides) is a stable trait this early
SHRINK = 60                                      # pull FG% toward the D1 average by this many league-average attempts
zf = D / "shot_zones.csv"
if zf.exists():
    z = pd.read_csv(zf)
    z = z[z.team_id.isin(cur.team_id)]
    tot_o = z.groupby("team_id").att_off.transform("sum"); tot_d = z.groupby("team_id").att_def.transform("sum")
    z["share_off"], z["share_def"] = 100 * z.att_off / tot_o, 100 * z.att_def / tot_d
    lg = z.groupby("zone")[["made_off", "att_off"]].sum().pipe(lambda x: x.made_off / x.att_off)
    z["fg_off"] = 100 * (z.made_off + SHRINK * z.zone.map(lg)) / (z.att_off + SHRINK)
    z["fg_def"] = 100 * (z.made_def + SHRINK * z.zone.map(lg)) / (z.att_def + SHRINK)
    for c in ("share_off", "share_def", "fg_off"):
        z[c + "_p"] = z.groupby("zone")[c].rank(pct=True).mul(100)
    z["fg_def_p"] = z.groupby("zone").fg_def.rank(pct=True, ascending=False).mul(100)   # lower FG% allowed = better
    zone_by_team = {int(tid): {r.zone: {"att_off": int(r.att_off), "share_off": f1(r.share_off), "share_off_p": f1(r.share_off_p),
                                        "fg_off": f1(r.fg_off), "fg_off_p": f1(r.fg_off_p),
                                        "att_def": int(r.att_def), "share_def": f1(r.share_def), "share_def_p": f1(r.share_def_p),
                                        "fg_def": f1(r.fg_def), "fg_def_p": f1(r.fg_def_p)} for r in grp.itertuples()}
                    for tid, grp in z.groupby("team_id")}
    zone_meta = {"zones": ZONES, "lg_fg": {k: f1(100 * v) for k, v in lg.items()},
                 "lg_share": {k: f1(v) for k, v in (100 * z.groupby("zone").att_off.sum() / z.att_off.sum()).items()},
                 "fg_reliable": {k: sorted(v) for k, v in FG_RELIABLE.items()}, "shrink": SHRINK}
    for row in mrows:
        row["zones"] = zone_by_team.get(row["id"])
else:
    zone_meta = None

(SITE / "data" / "matchup.json").write_text(json.dumps(
    {"updated": stamp["latest_game_date"], "season": season, "avg_eff": round(avg_eff, 2), "avg_tempo": round(avg_tempo, 2),
     "model": MATCHUP_MODEL, "zone_meta": zone_meta, "teams": mrows}, separators=(",", ":")))
print("matchup.json:", len(mrows), "teams | avg eff %.1f, avg tempo %.1f" % (avg_eff, avg_tempo))
