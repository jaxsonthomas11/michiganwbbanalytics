"""Step 0: download free play-by-play and box scores (sportsdataverse). About 230 MB. Rerun to refresh the season."""
import os, urllib.request
os.makedirs("data",exist_ok=True); B="https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_womens_college_basketball_"
for y in (2025,2026,2027):                     # 2027 means the 2026-27 season
    for folder,name in (("pbp","play_by_play"),("player_boxscores","player_box"),("team_boxscores","team_box"),("schedules","wbb_schedule")):
        f=f"data/{name}_{y}.parquet"
        if y<2027 and os.path.exists(f): continue
        print("downloading",f); urllib.request.urlretrieve(f"{B}{folder}/{name}_{y}.parquet",f)
