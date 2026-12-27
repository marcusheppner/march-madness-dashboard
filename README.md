# March Madness Dashboard: Data Pipeline

Men's college basketball game, team and player data from the 2021-22 season through the
season in progress. A GitHub Action updates it every morning, so the current season keeps filling in.

Source: ESPN game data, collected by the open-source SportsDataverse project
(github.com/sportsdataverse/hoopr-mbb-data), which refreshes daily.

## Setup (one time)
1. Copy everything in this folder, including the hidden `.github` folder, into your repo and push it.
2. In the repo, open **Actions**, pick **Update college basketball data**, and click **Run workflow** to test it.
   It takes about 2 minutes. After that it runs on its own every day at 8:23 AM Pacific.
3. If the run fails with a permission error on `git push`: go to **Settings → Actions → General →
   Workflow permissions**, choose **Read and write permissions**, and save.

The job only commits when new games show up. `data/processed/last_updated.json` shows the latest game included.
If the source ever changes format, the build's sanity checks fail on purpose, and GitHub emails you about the failed run.

## Repo layout
```
.github/workflows/update-data.yml   daily schedule
scripts/build_dataset.py            builds the tables in data/processed
scripts/historical_analysis.py      adjusted ratings, percentiles, and the historical findings
data/processed/                     output tables (committed)
requirements.txt                    pandas, pyarrow
```

## Tables (data/processed)
"Season" = the year the tournament is played (2027 = the 2026-27 season, in progress).

| File | One row per | Use it for |
|---|---|---|
| `team_season_pre_tournament.csv` | D1 team per season | **Main analysis table.** Regular-season stats + NCAA tournament finish |
| `ncaa_tournament_results.csv` | tournament team per season | How far each of the 68 teams went |
| `games.csv` | game | Schedule, scores, site, game type, tournament round |
| `team_games/team_games_YYYY.parquet` | team per game | Box scores with the opponent's stats on the same row |
| `player_season_pre_tournament.csv` | player per team per season | Player totals and averages |
| `player_games/player_games_YYYY.parquet` | player per game | Full player box scores |
| `last_updated.json` | - | When it was built and the latest game date |
| `analysis/team_metrics.csv` | D1 team per season | Opponent-adjusted offense/defense/net ratings, adjusted SOS, last-10 form, roster shape, and a within-season percentile (100 = best) for every metric |
| `analysis/metric_signal.csv` | metric | How strongly each metric tracked tournament success, 2022-2026 |
| `analysis/finish_profiles.csv` | tournament finish | Median percentile on each metric for champions, Final Four teams, etc. |
| `analysis/thresholds.csv` | group | Share of champions / Final Four / Elite 8 teams above key cutoffs |

The game-level tables are Parquet files, one per season, which keeps them small and makes
daily updates touch only the current season. To load them in Python:
```python
import pandas as pd
team_games = pd.read_parquet("data/processed/team_games")      # reads all seasons at once
```

### Game types
- `regular_season`: includes conference tournaments (everything before Selection Sunday)
- `ncaa_tournament`: the NCAA tournament, including the First Four
- `other_postseason`: NIT, CBI, College Basketball Crown, etc.

Season profiles use regular-season games only. For the current season, that means games played so far.

### Team metrics (team_season_pre_tournament.csv)
- `season_status`: `complete` or `in_progress`. For in-progress seasons, `made_ncaa` is blank.
- `tempo`: possessions per game. Possessions = FGA − OREB + TOV + 0.475 × FTA
- `off_eff` / `def_eff`: points scored / allowed per 100 possessions. `net_eff` = off − def
- `sos_opp_net_eff`: average net efficiency of opponents (simple strength of schedule)
- `adj_net_eff_simple`: net_eff + sos. A rough schedule adjustment, not KenPom/Barttorvik-grade
- Four factors, offense: `efg_pct`, `tov_pct`, `oreb_pct`, `ft_rate`
- Four factors, defense: `opp_efg_pct`, `opp_tov_pct`, `dreb_pct`, `opp_ft_rate`
- Shooting profile: `fg3_pct`, `fg3_rate`, `ft_pct`, `ast_rate`, `opp_fg3_pct`
- Outcome: `made_ncaa`, `ncaa_wins`, `bracket_wins` (excludes the First Four), `finish`

### Player metrics (player_season_pre_tournament.csv)
Totals plus `mpg`, `ppg`, `rpg`, `apg`, `ts_pct`, `fg3_pct`, `share_of_team_minutes`.

## Seeds (filled in by hand)
`data/manual/seeds.csv` lists all 340 tournament teams from 2022-2026 with ESPN's `team_id` and region.
Fill in the `seed` column (1-16). Keep `team_id` as it is: it's what joins the seeds to everything else.
Regions come from each team's first tournament game, so check them as you go, especially for First Four teams.

## Known gaps
- **No tournament seeds** (ESPN doesn't include them). Add them from Kaggle's March Machine Learning Mania files or by hand.
- **Division I filter:** a team counts as D1 if it belongs to a conference in ESPN's data and has played at
  least half as many games as most teams so far (capped at 15). Non-D1 opponents still appear in the game tables with `is_d1 = False`.
- **Team names are ESPN's.** Join to other sources with a name lookup or ESPN's `team_id`.
- **Two schedule adjustments.** `adj_net_eff_simple` in the main table is rough. Use `adj_off` / `adj_def` / `adj_net` in `analysis/team_metrics.csv` (iterative, home-court adjusted).
