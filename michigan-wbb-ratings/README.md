# Michigan women's basketball ratings model

## Quick start

    pip install -r requirements.txt
    python main.py

Choose 1 the first time to download the data and build the ratings (about 230 MB, several minutes).
Player, team and lineup lookups work right away from `results/`. Predictions need step 1.

## The steps behind the menu

Python 3.10+. Run in order:

    pip install -r requirements.txt
    python 00_download.py        # get the data
    python 01_build_stints.py    # who was on the floor, for every stretch of every game
    python 02_possessions.py     # clean it, count shots per stint
    python 03_backtest.py test   # predict 2026-27 games using only earlier games (a few minutes)
    python 04_player_stats.py    # final ratings and stat sheet
    python 05_lineups.py         # Michigan lineups
    python 06_strong_opponents.py  # optional: count strong opponents more, and test whether it helps

    python 10_final_test.py      # the final model on this season's games, with and without pace

`pace.py` adjusts for how fast two teams play. `minutes.py` predicts minutes. `lab.py` is the shared test bench.
`rapm.py` is the ridge regression. `box.py` is the box score starting guess.
Results land in `data/`. Data: ESPN via sportsdataverse. Lineups exist from February 2025 on.

Main ratings weight every possession evenly. The strong-opponent versions did not reliably predict better, so treat them as a second view.

Game predictions: `python 07_predict_game.py HOME_ID AWAY_ID` (Michigan 130, USC 30, Ohio State 194).

Experiments behind the choices: `08_big_games.py` (do strong-opponent weights help in big games? no) and
`09_minutes_test.py` (does using minutes from similar games help? it predicts minutes better, final margins about the same).

Version notes (Dec 24, 2026)
- Fixed: 2024-25 threes were labeled only in the play text, so most were missed. Now counted.
- Added: game pace.
- `results/test_scores.csv` compares model types from before these two changes. `10_final_test.py` scores the current model.
- Known limit: teams are labeled Division I using the whole season's schedule. Effect not measured.
