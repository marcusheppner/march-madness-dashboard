"""Exports the Players tab: every D1 player-season from 2016-17 on, with Savant-style percentiles.

site/data/players/index.json            search list: id, name, position, seasons and teams
site/data/players/meta.json             stat definitions, D1 shooting averages, pooled distributions for career percentiles
site/data/players/s<season>/<k>.json    that season's players whose id % SHARDS == k (stats, percentiles, shot types)
site/data/players/shots/s<season>/<k>.json  heatmap cells and zone splits (seasons with full shot locations only)

Season stats cover every game a player played for a D1 team that season, postseason included.
Percentiles rank a player among qualified players that season (35%+ of team minutes, the same rule as team rosters);
career totals and percentiles are computed in the browser from the season rows: career averages are compared
with every qualified season since 2016-17 (meta.json "pool").

Usage: python scripts/export_players.py <processed_dir> <site_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D, SITE = Path(sys.argv[1]), Path(sys.argv[2])
OUT = SITE / "data" / "players"
SHARDS = 32
QUALIFY = 35.0

NUM = ["minutes", "points", "field_goals_made", "field_goals_attempted", "three_point_field_goals_made",
       "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted", "offensive_rebounds",
       "defensive_rebounds", "rebounds", "assists", "steals", "blocks", "turnovers", "fouls"]
SHORT = {"minutes": "min", "points": "pts", "field_goals_made": "fgm", "field_goals_attempted": "fga",
         "three_point_field_goals_made": "fg3m", "three_point_field_goals_attempted": "fg3a",
         "free_throws_made": "ftm", "free_throws_attempted": "fta", "offensive_rebounds": "orb",
         "defensive_rebounds": "drb", "rebounds": "reb", "assists": "ast", "steals": "stl", "blocks": "blk",
         "turnovers": "tov", "fouls": "pf"}

# key, label, format, higher_is_better, min-attempt rule (column, per game), definition
STATS = [
    ("Scoring", [
        ("ppg", "Points per game", "1", True, None, "Points per game."),
        ("ts_pct", "True shooting %", "%", True, None, "Points per shooting chance, counting threes and free throws: PTS / (2 × (FGA + 0.44 × FTA))."),
        ("efg_pct", "Effective FG%", "%", True, None, "Field goal % with threes counted as 1.5 makes."),
        ("fg_pct", "Field goal %", "%", True, None, "Share of field goal attempts made."),
        ("fg3_pct", "3-point %", "%", True, ("fg3a", 1), "Share of threes made. Ranked only among players taking 1+ three per game."),
        ("ft_pct", "Free throw %", "%", True, ("fta", 1), "Share of free throws made. Ranked only among players taking 1+ free throw per game."),
        ("usg", "Usage rate", "%", True, None, "Share of team possessions a player finishes with a shot, free throws or a turnover while on the floor."),
    ]),
    ("Playmaking", [
        ("apg", "Assists per game", "1", True, None, "Assists per game."),
        ("ast_pct", "Assist rate", "%", True, None, "Share of teammates' made baskets a player assisted while on the floor."),
        ("tov_pct", "Turnover rate", "%", False, None, "Turnovers per 100 plays (shots, free-throw trips and turnovers). Lower is better, so a low rate ranks high."),
    ]),
    ("Rebounding & defense", [
        ("rpg", "Rebounds per game", "1", True, None, "Rebounds per game."),
        ("orb_pct", "Offensive rebound %", "%", True, None, "Share of available offensive rebounds a player grabbed while on the floor."),
        ("drb_pct", "Defensive rebound %", "%", True, None, "Share of available defensive rebounds a player grabbed while on the floor."),
        ("spg", "Steals per game", "1", True, None, "Steals per game."),
        ("bpg", "Blocks per game", "1", True, None, "Blocks per game."),
    ]),
    ("Shot profile", [
        ("rim_share", "Shots at the rim", "%", True, ("rim_a", 0), "Share of shots that are layups, dunks or tip-ins."),
        ("rim_fg", "FG% at the rim", "%", True, ("rim_a", 1), "Share of layups, dunks and tip-ins made. Ranked only among players taking 1+ per game."),
        ("j2_fg", "Other two-point FG%", "%", True, ("j2_a", 1), "Share of other two-pointers made: jumpers, hooks and floaters. Ranked only among players taking 1+ per game."),
        ("fg3_rate", "3-point attempt rate", "%", True, None, "Share of field goal attempts that are threes. Shown for style, not quality."),
        ("ft_rate", "Free throw rate", "%", True, None, "Free throw attempts per field goal attempt."),
    ]),
]
FLAT = [s for _, g in STATS for s in g]
STYLE_ONLY = {"fg3_rate", "rim_share"}   # percentile shown in neutral grey: style, not good or bad


def rnd(v, n=1):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else round(float(v), n)


def add_rates(df):
    """Rate stats from counting totals (works for one season or a career)."""
    nz = lambda s: s.replace(0, np.nan)
    gp = nz(df.gp)
    df["mpg"] = df["min"] / gp
    for k, c in [("ppg", "pts"), ("rpg", "reb"), ("apg", "ast"), ("spg", "stl"), ("bpg", "blk"), ("topg", "tov")]:
        df[k] = df[c] / gp
    df["fg_pct"] = 100 * df.fgm / nz(df.fga)
    df["fg3_pct"] = 100 * df.fg3m / nz(df.fg3a)
    df["ft_pct"] = 100 * df.ftm / nz(df.fta)
    df["efg_pct"] = 100 * (df.fgm + 0.5 * df.fg3m) / nz(df.fga)
    df["ts_pct"] = 100 * df.pts / nz(2 * (df.fga + 0.44 * df.fta))
    df["tov_pct"] = 100 * df.tov / nz(df.fga + 0.44 * df.fta + df.tov)
    df["fg3_rate"] = 100 * df.fg3a / nz(df.fga)
    df["ft_rate"] = 100 * df.fta / nz(df.fga)
    typed = nz(df.rim_a + df.j2_a + df.three_a)
    df["rim_share"] = 100 * df.rim_a / typed
    df["rim_fg"] = 100 * df.rim_m / nz(df.rim_a)
    df["j2_fg"] = 100 * df.j2_m / nz(df.j2_a)
    return df


# ---------- player seasons ----------
teams = pd.read_csv(D / "team_season_pre_tournament.csv", usecols=["season", "team_id"])
d1 = set(zip(teams.season, teams.team_id))
tg = pd.read_parquet(D / "team_games")
team_name = tg.drop_duplicates("team_id", keep="last").set_index("team_id").team_location
tt = tg.groupby(["season", "team_id"])[["fgm", "fga", "fta", "tov", "oreb", "dreb", "opp_oreb", "opp_dreb"]].sum()

pg = pd.read_parquet(D / "player_games")
for c in NUM:
    pg[c] = pd.to_numeric(pg[c], errors="coerce").fillna(0)
pg = pg[(pg.did_not_play != True) & (pg.minutes > 0) & pg.athlete_id.notna()].copy()
pg["athlete_id"] = pg.athlete_id.astype("int64")
pg = pg[[k in d1 for k in zip(pg.season, pg.team_id)]]
pg["starter"] = pg.starter.fillna(False).astype(bool)
team_min = pg.groupby(["season", "team_id"]).minutes.sum() / 5

ps = (pg.sort_values("game_date").groupby(["season", "athlete_id", "team_id"])
      .agg(name=("player", "last"), pos=("pos", "last"), gp=("game_id", "nunique"), gs=("starter", "sum"),
           **{SHORT[c]: (c, "sum") for c in NUM}).reset_index())

types = pd.concat([pd.read_parquet(f) for f in sorted((D / "player_shots").glob("player_shot_types_*.parquet"))])
tw = types.pivot_table(index=["season", "athlete_id", "team_id"], columns="cat", values=["att", "made"],
                       aggfunc="sum", fill_value=0)
tw.columns = [f"{cat}_{'a' if v == 'att' else 'm'}" for v, cat in tw.columns]
ps = ps.merge(tw.reset_index(), on=["season", "athlete_id", "team_id"], how="left")
for c in ["rim_a", "rim_m", "j2_a", "j2_m", "three_a", "three_m"]:
    ps[c] = ps.get(c, 0)
    ps[c] = ps[c].fillna(0)

key = pd.MultiIndex.from_arrays([ps.season, ps.team_id])
T = tt.reindex(key)
tmin = team_min.reindex(key).values                         # team game minutes
ps["pct_min"] = 100 * ps["min"] / tmin
on = ps["min"] / tmin                                       # share of team minutes on the floor
ps["usg"] = 100 * (ps.fga + 0.44 * ps.fta + ps.tov) / (on * (T.fga.values + 0.44 * T.fta.values + T.tov.values))
ps["ast_pct"] = 100 * ps.ast / (on * T.fgm.values - ps.fgm).where(lambda s: s > 0)
ps["orb_pct"] = 100 * ps.orb / (on * (T.oreb.values + T.opp_dreb.values))
ps["drb_pct"] = 100 * ps.drb / (on * (T.dreb.values + T.opp_oreb.values))
ps = add_rates(ps)
ps["qualified"] = ps.pct_min >= QUALIFY


def eligible(df, rule):
    if rule is None:
        return df.qualified
    col, per_game = rule
    need = (per_game * df.gp).clip(lower=1) if per_game else 1     # rim share needs at least one typed shot
    return df.qualified & (df[col] >= need)


for k, _, _, hib, rule, _ in FLAT:
    ps[k + "_p"] = np.nan
    for s, part in ps.groupby("season"):
        ok = part[eligible(part, rule) & part[k].notna()]
        r = ok[k].rank(pct=True) * 100
        ps.loc[ok.index, k + "_p"] = r if hib else 100 - r + 100 / len(ok)

# pooled distributions (qualified seasons, all years) for career percentiles
pool = {}
for k, _, _, hib, rule, _ in FLAT:
    v = ps.loc[eligible(ps, rule), k].dropna()
    pool[k] = [rnd(x, 2) for x in np.percentile(v, np.arange(0, 101))]

def row(r, extra=None):
    d = {"gp": int(r.gp), "gs": int(r.gs), "mpg": rnd(r.mpg), "pct_min": rnd(r.pct_min, 0), "q": bool(r.qualified),
         "tot": {k: int(r[k]) for k in ["min", "pts", "reb", "orb", "drb", "ast", "stl", "blk", "tov", "pf",
                                          "fgm", "fga", "fg3m", "fg3a", "ftm", "fta"]},
         "types": {c: [int(r[c + "_a"]), int(r[c + "_m"])] for c in ["rim", "j2", "three"]},
         "v": {k: rnd(r[k]) for k, *_ in FLAT}, "p": {k: rnd(r[k + "_p"], 0) for k, *_ in FLAT}}
    d["v"]["topg"] = rnd(r.topg)
    d["p"] = {k: (None if v is None else int(v)) for k, v in d["p"].items()}
    if extra:
        d.update(extra)
    return d


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), sort_keys=True))


ps["shard"] = ps.athlete_id % SHARDS
for (s, k), part in ps.groupby(["season", "shard"]):
    out = {}
    for _, r in part.iterrows():
        out.setdefault(str(r.athlete_id), []).append(row(r, {"team_id": int(r.team_id)}))
    write(OUT / f"s{s}" / f"{k}.json", out)

# ---------- heatmaps ----------
zone_avg, type_avg = {}, {}
for s, part in types.groupby("season"):
    g = part.groupby("cat")[["att", "made"]].sum()
    type_avg[int(s)] = {c: rnd(100 * g.made[c] / g.att[c]) for c in g.index}
    tot = g.att.sum()
    type_avg[int(s)].update({c + "_share": rnd(100 * g.att[c] / tot) for c in g.index})
shot_seasons = []
for f in sorted((D / "player_shots").glob("player_shot_cells_*.parquet")):
    c = pd.read_parquet(f)
    s = int(c.season.iloc[0])
    shot_seasons.append(s)
    z = c.groupby("zone")[["att", "made"]].sum()
    zone_avg[s] = {zz: [int(z.att[zz]), int(z.made[zz])] for zz in z.index if zz != "other"}
    c["shard"] = c.athlete_id % SHARDS
    for k, part in c.groupby("shard"):
        out = {}
        for aid, p in part.groupby("athlete_id"):
            cells = p.groupby(["bx", "by"])[["att", "made"]].sum().reset_index()
            zz = p[p.zone != "other"].groupby("zone")[["att", "made"]].sum()
            out[str(aid)] = {"cells": cells[["bx", "by", "att", "made"]].astype(int).values.tolist(),
                             "zones": {q: [int(zz.att[q]), int(zz.made[q])] for q in zz.index}}
        write(OUT / "shots" / f"s{s}" / f"{k}.json", out)

# ---------- index + meta ----------
idx = []
for aid, part in ps.sort_values("season").groupby("athlete_id"):
    idx.append([int(aid), part.name.iloc[-1], None if pd.isna(part.pos.iloc[-1]) else part.pos.iloc[-1],
                [[int(s), int(t)] for s, t in zip(part.season, part.team_id)], int(round(part["min"].sum(), -2))])
idx.sort(key=lambda r: -r[4])
used_teams = sorted({t for r in idx for _, t in r[3]})
write(OUT / "index.json", {"players": idx, "teams": {str(t): team_name.get(t, str(t)) for t in used_teams}})
write(OUT / "meta.json", {
    "shards": SHARDS, "qualify": QUALIFY, "seasons": sorted(int(s) for s in ps.season.unique()),
    "shot_seasons": shot_seasons, "cell": 2,
    "groups": [{"name": g, "stats": [{"key": k, "label": l, "fmt": f, "hib": h, "style": k in STYLE_ONLY, "def": d}
                                     for k, l, f, h, _, d in st]} for g, st in STATS],
    "pool": pool, "type_avg": type_avg, "zone_avg": zone_avg,
    "counts": {str(int(s)): int((ps.season == s).sum()) for s in ps.season.unique()},
    "qualified_counts": {str(int(s)): int(((ps.season == s) & ps.qualified).sum()) for s in ps.season.unique()},
})
n_files = sum(1 for _ in OUT.rglob("*.json"))
print(f"players: {len(idx):,} players, {len(ps):,} player-seasons ({int(ps.qualified.sum()):,} qualified), "
      f"heatmaps for {shot_seasons}, {n_files} files")
