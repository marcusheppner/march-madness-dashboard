"""
Opponent-adjusted efficiency ratings (iterative, KenPom-style), shared by the analysis and the site export
so both always use the same math.
"""
import numpy as np
import pandas as pd

HOME_EDGE = 0.014   # home teams score ~1.4% more per possession; neutral = 0


def adjusted_ratings(games, n_iter=25):
    """games: one row per team-game (D1 vs D1, regular season) with points, possessions and venue."""
    avg = games.pts.sum() / games.poss.sum() * 100
    by = games.groupby("team_id")
    off = by.pts.sum() / by.poss.sum() * 100
    dfn = by.opp_pts.sum() / by.opp_poss.sum() * 100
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


def d1_regular_games(team_games, d1_ids):
    """Regular-season games between two D1 teams, with possessions on both sides."""
    reg = team_games[(team_games.game_type == "regular_season") & team_games.is_d1].merge(
        d1_ids.rename(columns={"team_id": "opponent_id"}), on=["season", "opponent_id"])
    return reg[(reg.poss > 0) & (reg.opp_poss > 0)]
