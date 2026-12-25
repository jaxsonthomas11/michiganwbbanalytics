"""Michigan women's basketball ratings model: a simple text menu.   Run:  python main.py"""
import os, subprocess, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                   # so it works no matter where it is started from
PIPELINE = [("00_download.py", "Downloading games"), ("01_build_stints.py", "Building stints"),
            ("02_possessions.py", "Counting possessions"), ("04_player_stats.py", "Fitting ratings"),
            ("05_lineups.py", "Rating Michigan's lineups")]


def table(name):
    """Read a results file: fresh ones are in data/, the ones that came with the project in results/."""
    for folder in ("data", "results"):
        path = HERE / folder / name
        if path.exists():
            return pd.read_csv(path)
    print("\nNo results yet. Choose 1 to build them first.")
    return None


def ask(prompt):
    return input(prompt).strip()


def choose(df, column, prompt, default=None):
    """Let the user type part of a name, then pick if there are several matches."""
    text = ask(prompt) or default
    if not text:
        return None
    names = df[column].fillna("").astype(str)
    hits = df[names.str.lower() == text.lower()]
    if len(hits) != 1:
        hits = df[names.str.contains(text, case=False, regex=False)]
    if hits.empty:
        print(f'  Nothing found for "{text}".')
        return None
    if len(hits) == 1:
        return hits.iloc[0]
    hits = hits.head(15)
    for i, (_, row) in enumerate(hits.iterrows(), 1):
        extra = f" ({row['team']})" if column == "player" else ""
        print(f"  {i}. {row[column]}{extra}")
    pick = ask("  Which number? ")
    return hits.iloc[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(hits) else None


def teams():
    t = table("team_ratings.csv")
    return None if t is None else t.rename(columns={t.columns[0]: "team_id"})


def update():
    print("\nThis downloads the latest games and rebuilds every rating. It can take several minutes.")
    if ask("Continue? (y/n) ").lower() != "y":
        return
    for script, label in PIPELINE:
        print(f"  {label}...", flush=True)
        run = subprocess.run([sys.executable, script], capture_output=True, text=True)
        if run.returncode:
            print(f"  {script} failed:\n{run.stderr[-800:]}")
            return
    print("  Done. Ratings are up to date.")


def predict():
    if not (HERE / "data" / "rows.parquet").exists():
        print("\nPredictions need the full data. Choose 1 first.")
        return
    t = teams()
    if t is None:
        return
    home = choose(t, "team_location", "\nHome team: ")
    away = choose(t, "team_location", "Away team: ") if home is not None else None
    if away is None:
        return
    if home.team_id == away.team_id:
        print("  Pick two different teams.")
        return
    args = [sys.executable, "07_predict_game.py", str(int(home.team_id)), str(int(away.team_id))]
    if ask("Neutral court? (y/n) ").lower() == "y":
        args.append("neutral")
    print("  Working...\n", flush=True)
    run = subprocess.run(args, capture_output=True, text=True)
    print(run.stdout if run.returncode == 0 else f"  Something went wrong:\n{run.stderr[-800:]}")


STATS = [("impact", "Overall impact"), ("O_impact", "Offense impact"), ("D_impact", "Defense impact"), ("usage", "Usage %"),
         ("shot_making", "Shot making (pts per 100 shots over expected)"), ("steady_3P", "Steadied 3P %"), ("steady_rim", "Steadied rim %"),
         ("high_value_ast_per75", "Assists on threes and rim shots, per 75"), ("orb_pct", "Offensive rebound %"), ("drb_pct", "Defensive rebound %"),
         ("stl_per75", "Steals per 75"), ("blk_per75", "Blocks per 75"), ("rim_deterrence", "Rim deterrence"), ("forced_tov", "Forced turnovers")]


def player():
    p = table("player_stats_2026_27.csv")
    if p is None:
        return
    r = choose(p, "player", "\nPlayer name: ")
    if r is None:
        return
    print(f"\n{r.player}, {r.team} ({r.pos})   {r.poss:.0f} possessions, {r.mpg:.1f} minutes a game")
    print(f"  {'':46}{'Value':>8}{'Percentile':>12}")
    for key, label in STATS:
        pct = r.get(key + "_pct")
        value = "-" if pd.isna(r[key]) else f"{r[key]:.1f}"
        print(f"  {label:46}{value:>8}{'-' if pd.isna(pct) else f'{pct:.0f}':>12}")
    if pd.notna(r.get("impact_sd")):
        print(f"  Overall impact is uncertain by about +/- {2 * r.impact_sd:.0f}.")
    if r.poss < 300:
        print("  Under 300 possessions: small sample, so there are no percentiles.")


def roster():
    t, p = teams(), table("player_stats_2026_27.csv")
    if t is None or p is None:
        return
    r = choose(t, "team_location", "\nTeam (Enter for Michigan): ", default="Michigan")
    if r is None:
        return
    q = p[p.team_id == r.team_id].sort_values("impact", ascending=False)
    print(f"\n{r.team_location}: ranked {int(r['rank'])}, {r.net:+.1f} points per 100 vs an average D1 team")
    print(f"  {'Player':26}{'Poss':>6}{'Offense':>9}{'Defense':>9}{'Impact':>8}")
    for x in q.itertuples():
        print(f"  {x.player:26}{x.poss:6.0f}{x.O_impact:9.1f}{x.D_impact:9.1f}{x.impact:8.1f}")


def rankings():
    t = teams()
    if t is None:
        return
    print(f"\n  {'':5}{'Team':26}{'Offense':>9}{'Defense':>9}{'Net':>8}")
    for x in t.sort_values("rank").head(25).itertuples():
        print(f"  {x.rank:<5}{x.team_location:26}{x.O:9.1f}{x.D:9.1f}{x.net:8.1f}")


def lineups():
    l = table("michigan_lineups.csv")
    if l is None:
        return
    print("\nMichigan's most used lineups, points per 100 possessions vs an average D1 team")
    print(f"  {'Lineup':54}{'Poss':>6}{'Predicted':>11}{'Actual':>8}{'Noise':>8}")
    for x in l.head(10).itertuples():
        print(f"  {x.lineup:54}{x.poss:6.0f}{x.predicted:11.1f}{x.actual_adjusted:8.1f}{'+/-' + format(x.noise_95, '.0f'):>8}")
    print("  If the gap between predicted and actual is smaller than the noise, don't read into it.")


def explain():
    print("""
How it works
  1. Plays become stints: stretches with the same 10 players on the floor.
  2. Each player gets a starting guess from her box score and her team's strength.
  3. Ridge regression moves that guess using every stint, weighted by possessions.
     Players with few possessions stay close to the guess.
  4. For a game: ratings x expected minutes + home edge, scaled by pace.
Impact = points per 100 possessions better than an average D1 player.""")


MENU = [("Update the data and ratings", update), ("Predict a game", predict), ("Look up a player", player),
        ("See a team's players", roster), ("Top 25 teams", rankings), ("Michigan lineups", lineups), ("How it works", explain)]


def main():
    print("\nMichigan women's basketball ratings model")
    while True:
        print()
        for i, (label, _) in enumerate(MENU, 1):
            print(f"  {i}. {label}")
        print("  q. Quit")
        try:
            pick = ask("Choose: ").lower()
            if pick in ("q", "quit", "exit"):
                return
            if pick.isdigit() and 1 <= int(pick) <= len(MENU):
                MENU[int(pick) - 1][1]()
            else:
                print("  Type a number from the menu, or q.")
        except (EOFError, KeyboardInterrupt):
            print()
            return


if __name__ == "__main__":
    main()
