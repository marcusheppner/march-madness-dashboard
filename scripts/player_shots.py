"""Per-player shot data from ESPN play-by-play (via SportsDataverse), for the Players tab.

Writes one file per season to data/processed/player_shots/:
  player_shot_types_<season>.parquet  every season: attempts/makes by shot type
      rim = layups, dunks, tip-ins; j2 = two-point jumpers; three = three-pointers
  player_shot_cells_<season>.parquet  only seasons where ESPN logged a location for nearly every shot
      (2025-26 onward): attempts/makes in 2 ft x 2 ft cells of the half court, plus the five zones
      used on the Matchups shot map.

Usage: python scripts/player_shots.py <source_repo> <processed_dir> [--all]
  Without --all only the newest season is rebuilt (the daily job); older seasons are already committed.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]) / "mbb" / "pbp" / "parquet"
OUT = Path(sys.argv[2]) / "player_shots"
OUT.mkdir(parents=True, exist_ok=True)
FIRST_SEASON = 2017
CELL = 2                      # feet per heatmap cell
MAX_Y = 40                    # ignore heaves from beyond 40 ft
COORD_COVERAGE = 0.9          # share of shots that need a location before a season gets a heatmap

files = sorted((f for f in SRC.glob("play_by_play_*.parquet")
                if int(re.search(r"(\d{4})", f.name).group(1)) >= FIRST_SEASON),
               key=lambda f: int(re.search(r"(\d{4})", f.name).group(1)))
if not files:
    sys.exit("No play-by-play files found")
if "--all" not in sys.argv:
    files = files[-1:]

cols = ["game_id", "type_text", "text", "shooting_play", "scoring_play", "team_id", "athlete_id_1",
        "coordinate_x_raw", "coordinate_y_raw"]
for f in files:
    season = int(re.search(r"(\d{4})", f.name).group(1))
    p = pd.read_parquet(f, columns=cols)
    s = p[(p.shooting_play == True) & ~p.type_text.str.contains("FreeThrow", na=False)
          & p.athlete_id_1.notna()].copy()
    s["athlete_id"] = s.athlete_id_1.astype("int64")
    s["made"] = s.scoring_play == True
    s["three"] = (s.text.str.contains("Three Point", case=False, na=False)
                  | s.type_text.str.contains("Three Point", case=False, na=False))
    s["cat"] = np.select([s.three, s.type_text.isin(["LayUpShot", "DunkShot", "TipShot"]),
                          s.type_text.isin(["JumpShot", "Shot"])], ["three", "rim", "j2"], "unknown")
    types = (s[s.cat != "unknown"].groupby(["athlete_id", "team_id", "cat"])
             .agg(att=("made", "size"), made=("made", "sum")).reset_index())
    types.insert(0, "season", season)
    types.to_parquet(OUT / f"player_shot_types_{season}.parquet", index=False)
    msg = f"player shots {season}: {len(s):,} shots, {types.athlete_id.nunique():,} players"

    x, y = s.coordinate_x_raw, s.coordinate_y_raw
    has = x.between(0, 50) & y.between(-5, 94)
    if has.mean() >= COORD_COVERAGE:
        c = s[has & (y <= MAX_Y)].copy()
        dx, dy = c.coordinate_x_raw - 25, c.coordinate_y_raw.clip(lower=0)
        dist = np.hypot(dx, dy)
        corner = c.three & (dx.abs() >= 20) & (dy <= 9)
        c["zone"] = np.select([~c.three & (dist <= 6), ~c.three & (dist <= 15), ~c.three, corner, c.three],
                              ["rim", "short", "long", "corner3", "above3"], "other")
        c["bx"] = (c.coordinate_x_raw.clip(0, 49.99) // CELL).astype(int)
        c["by"] = (dy.clip(0, MAX_Y - 0.01) // CELL).astype(int)
        cells = (c.groupby(["athlete_id", "team_id", "zone", "bx", "by"])
                 .agg(att=("made", "size"), made=("made", "sum")).reset_index())
        cells.insert(0, "season", season)
        cells.to_parquet(OUT / f"player_shot_cells_{season}.parquet", index=False)
        msg += f" | heatmap from {has.mean():.0%} of shots with a location"
    else:
        msg += f" | no heatmap (only {has.mean():.0%} of shots have a location)"
    print(msg)
