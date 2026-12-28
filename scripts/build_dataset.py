"""
Build a men's college basketball dataset (2021-22 season onward, including the
season in progress) from the SportsDataverse hoopR-mbb-data repo (ESPN-sourced).

Usage:
    python scripts/build_dataset.py <path-to-hoopr-mbb-data-clone> <output-dir>

Every season from FIRST_SEASON up to the newest one in the source is included,
so the current season is picked up automatically each time this runs.
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

SRC = Path(sys.argv[1]) / "mbb"
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FIRST_SEASON = 2017              # season = year the tournament is played (2017 = 2016-17); 2020 had no tournament (COVID)

available = sorted(int(m.group(1)) for f in (SRC / "schedules/parquet").glob("mbb_schedule_*.parquet")
                   if (m := re.search(r"_(\d{4})\.parquet$", f.name)))
SEASONS = [y for y in available if y >= FIRST_SEASON]
MIN_D1_GAMES = 15                # teams with fewer regular-season games are treated as non-D1

ROUND_ORDER = {"First Four": 0, "1st Round": 1, "2nd Round": 2, "Sweet 16": 3,
               "Elite 8": 4, "Final Four": 5, "National Championship": 6}
ROUND_UPPER = {k.upper(): k for k in ROUND_ORDER}
ROUND_NAME = {0: "Lost First Four", 1: "Lost Round of 64", 2: "Lost Round of 32",
              3: "Lost Sweet 16", 4: "Lost Elite 8", 5: "Lost Final Four",
              6: "Lost Championship", 7: "Champion"}


def write_by_season(df, name):
    """Large tables go in one Parquet file per season, so a daily update only rewrites the current season."""
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    for y, part in df.groupby("season"):
        part.to_parquet(folder / f"{name}_{y}.parquet", index=False)


def game_type(headline, season_type):
    h = headline.upper() if isinstance(headline, str) else ""   # older seasons write headlines in capitals
    if "MEN'S BASKETBALL CHAMPIONSHIP" in h:
        return "ncaa_tournament"
    if season_type == 3:
        return "other_postseason"   # NIT, CBI, Crown, etc.
    return "regular_season"         # includes conference tournaments


def ncaa_round(headline):
    if not isinstance(headline, str) or "MEN'S BASKETBALL CHAMPIONSHIP" not in headline.upper():
        return None
    last = headline.split(" - ")[-1].strip().upper()
    return ROUND_UPPER.get(last)


games, team_games, player_games, confs, conf_names = [], [], [], [], []
for y in SEASONS:
    s = pd.read_parquet(SRC / f"schedules/parquet/mbb_schedule_{y}.parquet")
    s = s[s.status_type_completed == True].copy()
    s["game_type"] = [game_type(h, t) for h, t in zip(s.notes_headline, s.season_type)]
    s["ncaa_round"] = s.notes_headline.map(ncaa_round)
    for side in ("home", "away"):
        c = s[s[f"{side}_conference_id"].notna()][["season", f"{side}_id", f"{side}_conference_id"]]
        confs.append(c.set_axis(["season", "team_id", "conf_id"], axis=1))
    named = s[s.groups_is_conference == True][["groups_id", "groups_name", "groups_short_name"]].dropna(subset=["groups_id"])
    conf_names.append(named)
    games.append(s[["game_id", "season", "game_date", "neutral_site", "conference_competition",
                    "home_id", "home_display_name", "home_score",
                    "away_id", "away_display_name", "away_score",
                    "game_type", "ncaa_round", "notes_headline", "venue_full_name"]])

    tb = pd.read_parquet(SRC / f"team_box/parquet/team_box_{y}.parquet")
    tb = tb.merge(s[["game_id", "game_type", "ncaa_round", "neutral_site"]], on="game_id", how="inner")
    team_games.append(tb)

    pb = pd.read_parquet(SRC / f"player_box/parquet/player_box_{y}.parquet")
    pb = pb.merge(s[["game_id", "game_type", "ncaa_round"]], on="game_id", how="inner")
    player_games.append(pb)

games = pd.concat(games, ignore_index=True)
conf_all = pd.concat(confs, ignore_index=True)
conf_teams = conf_all[["season", "team_id"]].drop_duplicates()

# ---------- each team's conference, by season ----------
SHORT_FIX = {13: "MAAC", 1: "America East", 3: "A-10", 43: "Independent"}   # odd or missing ESPN short names
nm = pd.concat(conf_names, ignore_index=True).drop_duplicates("groups_id").astype({"groups_id": int})
names = nm.set_index("groups_id")
team_conf = (conf_all.astype({"conf_id": int}).groupby(["season", "team_id"]).conf_id
             .agg(lambda x: x.mode().iloc[0]).reset_index())
team_conf["conference"] = team_conf.conf_id.map(names.groups_name).fillna(team_conf.conf_id.map({43: "Independent"}))
team_conf["conf"] = [SHORT_FIX.get(i, names.groups_short_name.get(i)) for i in team_conf.conf_id]
team_conf.to_csv(OUT / "team_conferences.csv", index=False)
tg = pd.concat(team_games, ignore_index=True)
pg = pd.concat(player_games, ignore_index=True)

# ---------- Division I team list ----------
reg_counts = tg[tg.game_type == "regular_season"].groupby(["season", "team_id"]).size()
# early in a season nobody has 15 games yet, so scale the cutoff to the season so far
cutoff = reg_counts.groupby(level="season").quantile(0.9).mul(0.5).clip(upper=MIN_D1_GAMES)
d1 = reg_counts[reg_counts >= cutoff.reindex(reg_counts.index.get_level_values("season")).values]
# non-D1 schools have no conference ID in ESPN's data, so also require a conference
d1 = d1[d1.index.isin(pd.MultiIndex.from_frame(conf_teams))]
d1 = d1.reset_index()[["season", "team_id"]]
d1["is_d1"] = True
tg = tg.merge(d1, on=["season", "team_id"], how="left").fillna({"is_d1": False})

# ---------- team-game table (one row per team per game) ----------
num = lambda c: pd.to_numeric(tg[c], errors="coerce")
tg_out = pd.DataFrame({
    "season": tg.season, "game_id": tg.game_id, "game_date": tg.game_date,
    "game_type": tg.game_type, "ncaa_round": tg.ncaa_round,
    "team_id": tg.team_id, "team": tg.team_display_name, "team_location": tg.team_location,
    "is_d1": tg.is_d1, "home_away": tg.team_home_away, "neutral_site": tg.neutral_site,
    "opponent_id": tg.opponent_team_id, "opponent": tg.opponent_team_display_name,
    "pts": num("team_score"), "opp_pts": num("opponent_team_score"),
    "win": tg.team_winner.astype(bool),
    "fgm": num("field_goals_made"), "fga": num("field_goals_attempted"),
    "fg3m": num("three_point_field_goals_made"), "fg3a": num("three_point_field_goals_attempted"),
    "ftm": num("free_throws_made"), "fta": num("free_throws_attempted"),
    "oreb": num("offensive_rebounds"), "dreb": num("defensive_rebounds"),
    "ast": num("assists"), "stl": num("steals"), "blk": num("blocks"),
    "tov": num("total_turnovers"), "pf": num("fouls"),
})
tg_out["poss"] = tg_out.fga - tg_out.oreb + tg_out.tov + 0.475 * tg_out.fta

# attach the opponent's box score to each row so defense can be computed
opp_cols = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "poss"]
opp = tg_out[["game_id", "team_id"] + opp_cols].rename(
    columns={"team_id": "opponent_id", **{c: "opp_" + c for c in opp_cols}})
tg_out = tg_out.merge(opp, on=["game_id", "opponent_id"], how="left")
write_by_season(tg_out, "team_games")

# ---------- pre-tournament team season profile (regular season + conf tourneys only) ----------
r = tg_out[(tg_out.game_type == "regular_season") & tg_out.is_d1]
agg = r.groupby(["season", "team_id", "team"]).agg(
    games=("game_id", "count"), wins=("win", "sum"),
    pts=("pts", "sum"), opp_pts=("opp_pts", "sum"),
    poss=("poss", "sum"), opp_poss=("opp_poss", "sum"),
    fgm=("fgm", "sum"), fga=("fga", "sum"), fg3m=("fg3m", "sum"), fg3a=("fg3a", "sum"),
    ftm=("ftm", "sum"), fta=("fta", "sum"), oreb=("oreb", "sum"), dreb=("dreb", "sum"),
    ast=("ast", "sum"), tov=("tov", "sum"), stl=("stl", "sum"), blk=("blk", "sum"),
    opp_fgm=("opp_fgm", "sum"), opp_fga=("opp_fga", "sum"), opp_fg3m=("opp_fg3m", "sum"),
    opp_fg3a=("opp_fg3a", "sum"), opp_fta=("opp_fta", "sum"), opp_ftm=("opp_ftm", "sum"),
    opp_oreb=("opp_oreb", "sum"), opp_dreb=("opp_dreb", "sum"), opp_tov=("opp_tov", "sum"),
).reset_index()

g = pd.DataFrame({"season": agg.season, "team_id": agg.team_id, "team": agg.team,
                  "games": agg.games, "wins": agg.wins, "losses": agg.games - agg.wins})
g["win_pct"] = agg.wins / agg.games
g["tempo"] = (agg.poss + agg.opp_poss) / 2 / agg.games
g["off_eff"] = 100 * agg.pts / agg.poss                       # points per 100 possessions
g["def_eff"] = 100 * agg.opp_pts / agg.opp_poss
g["net_eff"] = g.off_eff - g.def_eff
# four factors - offense
g["efg_pct"] = (agg.fgm + 0.5 * agg.fg3m) / agg.fga
g["tov_pct"] = agg.tov / agg.poss
g["oreb_pct"] = agg.oreb / (agg.oreb + agg.opp_dreb)
g["ft_rate"] = agg.fta / agg.fga
# four factors - defense
g["opp_efg_pct"] = (agg.opp_fgm + 0.5 * agg.opp_fg3m) / agg.opp_fga
g["opp_tov_pct"] = agg.opp_tov / agg.opp_poss
g["dreb_pct"] = agg.dreb / (agg.dreb + agg.opp_oreb)
g["opp_ft_rate"] = agg.opp_fta / agg.opp_fga
# shooting profile
g["fg3_pct"] = agg.fg3m / agg.fg3a
g["fg3_rate"] = agg.fg3a / agg.fga
g["ft_pct"] = agg.ftm / agg.fta
g["ast_rate"] = agg.ast / agg.fgm
g["opp_fg3_pct"] = agg.opp_fg3m / agg.opp_fg3a

# simple strength of schedule: average net efficiency of opponents faced
net = g.set_index(["season", "team_id"]).net_eff
r2 = r[["season", "team_id", "opponent_id"]].copy()
r2["opp_net"] = [net.get((s_, o)) for s_, o in zip(r2.season, r2.opponent_id)]
sos = r2.groupby(["season", "team_id"]).opp_net.mean().rename("sos_opp_net_eff")
g = g.merge(sos, on=["season", "team_id"], how="left")
g["adj_net_eff_simple"] = g.net_eff + g.sos_opp_net_eff       # crude schedule adjustment

# ---------- NCAA tournament results (the outcome) ----------
t = tg_out[tg_out.game_type == "ncaa_tournament"].copy()
t["round_num"] = t.ncaa_round.map(ROUND_ORDER)
# Tournament games the source is missing (data/manual/missing_tournament_games.csv): results only, no box scores
miss_path = Path(__file__).resolve().parent.parent / "data/manual/missing_tournament_games.csv"
if miss_path.exists():
    miss = pd.read_csv(miss_path)
    miss = miss[miss.season.isin(SEASONS)]
    t = pd.concat([t, miss.assign(game_type="ncaa_tournament")[["season", "game_id", "team_id", "ncaa_round", "win", "game_type"]]
                   .assign(round_num=lambda d: d.ncaa_round.map(ROUND_ORDER))], ignore_index=True)
res = t.groupby(["season", "team_id"]).agg(
    ncaa_games=("game_id", "count"), ncaa_wins=("win", "sum"),
    last_round=("round_num", "max")).reset_index()
champs = t[(t.ncaa_round == "National Championship") & t.win][["season", "team_id"]]
champs["won_last"] = True
res = res.merge(champs, on=["season", "team_id"], how="left").fillna({"won_last": False})
# wins in the main bracket (First Four wins don't count as a round)
ff = t[t.ncaa_round == "First Four"].groupby(["season", "team_id"]).win.sum().rename("first_four_wins")
res = res.merge(ff, on=["season", "team_id"], how="left").fillna({"first_four_wins": 0})
res["bracket_wins"] = res.ncaa_wins - res.first_four_wins
res["finish"] = [ROUND_NAME[7] if (lr == 6 and w) else ROUND_NAME[lr]
                 for lr, w in zip(res.last_round, res.won_last)]
res = res[["season", "team_id", "ncaa_games", "ncaa_wins", "bracket_wins", "finish"]]
res.to_csv(OUT / "ncaa_tournament_results.csv", index=False)

g = g.merge(res, on=["season", "team_id"], how="left")
g["made_ncaa"] = g.ncaa_games.notna()
done_seasons = set(res.season)                       # seasons with a finished tournament (2020 had none)
g["season_status"] = ["complete" if y < max(SEASONS) or y in done_seasons else "in_progress" for y in g.season]
g["made_ncaa"] = g.made_ncaa.astype("object")
g.loc[g.season_status == "in_progress", "made_ncaa"] = None      # not known yet
g = g.round(4)
g.to_csv(OUT / "team_season_pre_tournament.csv", index=False)

# ---------- games table ----------
games.to_csv(OUT / "games.csv", index=False)

# ---------- player tables ----------
keep = ["season", "game_id", "game_date", "game_type", "ncaa_round", "athlete_id",
        "athlete_display_name", "athlete_position_abbreviation", "team_id", "team_display_name",
        "opponent_team_id", "opponent_team_display_name", "home_away", "starter", "did_not_play",
        "minutes", "points", "field_goals_made", "field_goals_attempted",
        "three_point_field_goals_made", "three_point_field_goals_attempted",
        "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds",
        "rebounds", "assists", "steals", "blocks", "turnovers", "fouls"]
pg = pg[keep].rename(columns={"athlete_display_name": "player", "athlete_position_abbreviation": "pos",
                              "team_display_name": "team", "opponent_team_display_name": "opponent"})
write_by_season(pg, "player_games")

stat = ["minutes", "points", "field_goals_made", "field_goals_attempted",
        "three_point_field_goals_made", "three_point_field_goals_attempted",
        "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds",
        "rebounds", "assists", "steals", "blocks", "turnovers", "fouls"]
for c in stat:
    pg[c] = pd.to_numeric(pg[c], errors="coerce")
played = pg[(pg.game_type == "regular_season") & (pg.did_not_play != True) & (pg.minutes > 0)]
ps = played.groupby(["season", "athlete_id", "player", "pos", "team_id", "team"]).agg(
    games=("game_id", "count"), starts=("starter", "sum"), **{c: (c, "sum") for c in stat}).reset_index()
ps["mpg"] = ps.minutes / ps.games
ps["ppg"] = ps.points / ps.games
ps["rpg"] = ps.rebounds / ps.games
ps["apg"] = ps.assists / ps.games
ps["ts_pct"] = ps.points / (2 * (ps.field_goals_attempted + 0.44 * ps.free_throws_attempted))
ps["fg3_pct"] = ps.three_point_field_goals_made / ps.three_point_field_goals_attempted
team_min = played.groupby(["season", "team_id"]).minutes.sum().rename("team_minutes")
ps = ps.merge(team_min, on=["season", "team_id"], how="left")
ps["share_of_team_minutes"] = ps.minutes / ps.team_minutes
ps = ps.drop(columns="team_minutes").round(4)
ps.to_csv(OUT / "player_season_pre_tournament.csv", index=False)

# ---------- freshness stamp ----------
latest = games[games.season == max(SEASONS)].game_date.max()
stamp = {"built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
         "seasons": SEASONS, "current_season": max(SEASONS),
         "latest_game_date": str(latest)[:10],
         "current_season_games": int((games.season == max(SEASONS)).sum())}
(OUT / "last_updated.json").write_text(json.dumps(stamp, indent=2))

# sanity checks: fail loudly (and fail the scheduled job) if the source format changes
for y in done_seasons:
    field = 67 if y == 2021 else 68                  # 2021: VCU-Oregon was a COVID no-contest, VCU never played
    assert (res.season == y).sum() == field, f"{y}: expected {field} tournament teams, got {(res.season == y).sum()}"
    assert ((g.season == y) & (g.finish == "Champion")).sum() == 1, f"{y}: expected 1 champion"
assert g[["off_eff", "def_eff", "tempo"]].notna().all().all(), "missing core team metrics"
print(json.dumps(stamp))
