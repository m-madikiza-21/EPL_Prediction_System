# EPL Over/Under Value Dashboard (100% free stack)

Phases 1-6: setup, DuckDB schema, fetchers, leakage-free features, goal-model + ML pipeline, value engine, backtest and the Streamlit dashboard.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 7 offline tests should pass
python -m scripts.init_db          # creates data/epl.duckdb
```

Optional (injuries/lineups, dashboard context only): get a free key at
https://dashboard.api-football.com/register and set it.

```bash
export API_FOOTBALL_KEY=your_key   # Windows PowerShell: $env:API_FOOTBALL_KEY="your_key"
```

## First run

```bash
python -m scripts.ingest_all --skip-shots     # fast: results, xG, weather, Elo (a few minutes)
python -m scripts.check_data                  # coverage report
python -m scripts.ingest_all --max-shots 400  # Understat shots in batches (~1.5 s per match)
```

Re-running is safe and cheap: responses are cached in `data/raw/`, finished seasons and finished
matches are cached for weeks/forever, and API-Football calls are counted per day (hard stop below
the free limit).

## Phase 3: features

```bash
python -m scripts.build_features   # writes the `features` table to DuckDB and prints a summary
python -m pytest -q                # includes the no-look-ahead test
```

`features` has one row per match (played and upcoming). Models may read only `f_*` columns and
predict `y_*` columns. Includes rolling goals for/against by half (1H, 2H, FT), shots, shots on
target, corners, cards, a shot-based xG *proxy* (not real xG), own Elo, rest days, weather.

## Phase 4: models and walk-forward evaluation

```bash
python -m scripts.train_evaluate --fast    # goal model + LR + LightGBM (quick)
python -m scripts.train_evaluate           # all models; a few minutes
python -m scripts.train_evaluate --all-targets
```

- **Approach A** (`epl/goal_model.py`): per-half time-decayed, ridge-penalised Poisson ratings with a
  Dixon-Coles correction and a 1H->2H game-state effect. FT totals are computed exactly (no sampling).
- **Approach B** (`epl/ml_models.py`): logistic regression, random forest, XGBoost, LightGBM, a soft vote
  and a stacked ensemble on a compact feature subset; trees are Platt-calibrated.
- **Blend** = 50/50 average of the goal model and the stack/vote.
- Evaluation is walk-forward in 28-day blocks (train strictly before each block). Out-of-sample
  predictions go to `oos_predictions`; upcoming-fixture probabilities go to `predictions`.
- Metrics: Brier (+ skill vs base rate), log-loss, ROC-AUC, normalised MCC, calibration error (ECE).

## Phase 5: value engine and backtest

```bash
python -m scripts.run_backtest                  # blend model, Bet365 price, EV >= 3%, quarter Kelly
python -m scripts.run_backtest --model goal_model --min-ev 0.05
```

- `epl/value.py`: margin removal (proportional and Shin), EV, fractional Kelly with a stake cap, and
  `evaluate_manual_odds(con)` which joins odds typed into the dashboard with model probabilities.
- `epl/backtest.py`: (1) model vs de-vigged market-average closing price, log-loss and Brier with a
  paired bootstrap CI; (2) flat-stake and Kelly simulation, bootstrap ROI interval, closing-line value.
- Only **FT Over/Under 2.5** has free historical odds, so ROI is tested there only. 1H/2H and the 0.5/1.5
  lines are judged on calibration/log-loss, and in the dashboard against odds you type in.
- Results are saved to `backtest_bets` and `backtest_summary` for the Phase 6 dashboard.

## Refreshing for the next fixtures

```powershell
python -m scripts.refresh            # ingest -> features -> predict upcoming -> export (a few minutes)
python -m scripts.refresh --full     # also redo the walk-forward backtest (slower)
```

Then reload the dashboard page. Note the app prefers `data/dashboard.duckdb` over `data/epl.duckdb`, which is why
the refresh re-exports it. The free fixtures file lists only the next round, so refresh once the round is posted.

## Phase 6: dashboard

```bash
python -m scripts.train_evaluate --fast      # makes predictions for upcoming fixtures
python -m scripts.export_dashboard_db        # optional: slim data/dashboard.duckdb for deployment
streamlit run app.py
```

Pages: **Matchday Value Finder** (probabilities, manual odds entry, margin-free probability, edge, EV, context),
**Team Half-Split Explorer** (1H vs 2H scoring, rolling trends, xG proxy), **Backtest & Calibration**
(model vs market, calibration curves, simulated flat/Kelly results). The app prefers `data/dashboard.duckdb` and
falls back to `data/epl.duckdb`. It reads everything into memory and closes the file, so you can refresh data
while it is running. Odds you type are saved to `data/manual_odds.csv` (local) or the download button (cloud).

### Free deployment (Streamlit Community Cloud + GitHub Actions)

1. Create a GitHub repo and push this project. `data/raw/` and the full database are git-ignored; the slim
   `data/dashboard.duckdb` is committed by the workflow. For the very first deploy run the export locally and commit it
   with `git add -f data/dashboard.duckdb` (it is git-ignored by default).
2. `.github/workflows/refresh.yml` re-ingests, retrains and commits a fresh dashboard database every Friday and
   Tuesday 06:00 UTC (before weekend and midweek fixtures). Trigger it by hand from the Actions tab
   ("Run workflow"). Optional secret: `API_FOOTBALL_KEY`. Public repos get free Actions minutes; private repos
   get 2,000 free minutes a month (each run is roughly 15-30 minutes).
3. At https://share.streamlit.io choose the repo, branch `main`, main file `app.py`. Each push (including the
   workflow's data commit) redeploys the app. Free apps sleep when idle and wake on the next visit.
4. Cloud disks are not persistent: use **Download saved odds** and **Restore saved odds** on the Value Finder page.
5. Each data commit adds a few MB to the repo history; if that grows, run the workflow less often.

## Folder structure

```
epl_value_dashboard/
  config.py                      seasons, paths, API limits
  requirements.txt
  epl/
    cache.py                     disk-cached HTTP with throttling + retries + budget hook
    db.py                        DuckDB schema, upsert helper
    teams.py                     name normalisation, stadium coordinates, ClubElo names
    fetchers/
      football_data.py           results, HT/FT goals, stats, O/U 2.5 odds, fixtures
      understat.py               match xG + shot-level xG (1H/2H split by minute)
      weather.py                 Open-Meteo kickoff weather
      clubelo.py                 Elo ratings history
      api_football.py            fixture ids, injuries, lineups (budget-guarded)
  scripts/
    init_db.py  ingest_all.py  check_data.py
  tests/test_phase1_2_offline.py
  data/                          epl.duckdb + raw cache (git-ignored)
```

## Design decisions

- **No leakage by construction**: odds live only in `market_odds_hist` / `manual_odds`; `matches`
  has none, so feature code reading `matches` cannot touch them.
- **match_id = `season|home|away`**, unique per league season, used to join every source.
- **Understat 1H xG** is derived from shot minutes (minute <= 45). First-half stoppage-time shots
  land in 2H; `check_data` quantifies the error.
- **Injuries/lineups** have no free history, so they are display-only context.
- **Weather**: history is observed, upcoming matches are forecasts (a small train/serve mismatch).
- 2H goals are derived (FT - HT) at ingest.

## Not verified from the build environment

The sandbox this was written in could not reach football-data.co.uk, Understat, Open-Meteo,
ClubElo or API-Football, so parsing was tested against synthetic data only. On your first real run,
check `python -m scripts.check_data` and the log for: unknown team-name warnings, empty ClubElo
results, Understat payload errors, and API-Football "errors" (free-plan season limits).
