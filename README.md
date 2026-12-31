# NBA Betting Data Collector

Automated pipeline that collects NBA box scores, pre-game cumulative team stats, multi-sportsbook odds and Kalshi game-total and spread markets, committed as CSVs to this repo by GitHub Actions. It follows the same pattern as the NFL and CFB collectors: idempotent runs, season-aware, with optional email summaries.

```
Pregame (8:47 AM ET)              Closing (3:17 PM ET)              Postgame (3:17 AM ET)
┌──────────────────────────┐      ┌──────────────────────────┐      ┌───────────────────────────┐
│ • NBA schedule (ESPN)    │      │ • Same as pregame, with  │      │ • NBA schedule (ESPN)     │
│ • Rebuild pre-game stats │ ──▶  │   the snapshot labeled   │ ──▶  │ • Box scores of finals    │
│ • Odds API snapshot      │      │   "closing" (for CLV)    │      │ • Rebuild pre-game stats  │
│ • Kalshi totals + spreads│      │                          │      │   (incl. today's games)   │
│ • Rebuild merged table   │      │                          │      │ • Rebuild merged table    │
└──────────────────────────┘      └──────────────────────────┘      └───────────────────────────┘
```

## NBAX app

**[Download NBAX.apk](https://github.com/vladk-III/NBA/releases/latest/download/NBAX.apk)** (Android 8 or newer). Open it on the phone and allow installs from your browser when asked. The same app runs in a browser from `docs/` once GitHub Pages is on (Settings → Pages → Deploy from a branch → `main`, `/docs`).

The app shows the Colab dashboard: `model/auto_pipeline.py` calls the dashboard's own render functions and publishes the result to the `app-data` branch, which the app reads each time it is opened. The 1/2/3 buttons open the workflow on GitHub, because the steps run there.

## Schedule

GitHub starts scheduled runs hours late and skips some, so the collector checks twice an hour (`13,43 * * * *`) and does whatever is due. A snapshot is only taken once a day per label.

| Due (ET) | Mode | Purpose |
|---|---|---|
| From 9:30 AM, or 2.5 hours before an earlier first tip | morning | Lines and Kalshi for the day |
| From 1h45 before the first-quartile tip | closing | Late lines and Kalshi, for closing line value |
| From 3 AM, while a past game isn't final or today's games have no stats row | postgame | Box scores, rebuild stats |

Snapshots only cover games that have not tipped off yet. A run fails (and GitHub emails you) if games remain today but the odds snapshot came back empty or errored; stats are still committed.

On top of that, a scheduled task in the owner's Claude account starts a `pregame` run one hour before each day's first tip: it takes the morning lines if GitHub hasn't yet, then always trains and predicts. The app shows under its header when data was last collected (`data/last_collected.json`) and when the models last ran.

### Automatic training and predictions

Every collection that saves something starts **NBA Train, Predict & Publish**: train Models A, B and C, fit BPS (2,000 particles, δ = β = 0.9), forecast, export the app's data. A game is forecast once, the first time it has a line and before it tips; that forecast is the one graded. Forecasts are appended to `data/predictions_history.csv`.

## Setup

1. **Repository secrets** (Settings → Secrets and variables → Actions):
   - `ODDS_API_KEY`: [The Odds API](https://the-odds-api.com) key. The free tier (500 credits/month) is enough on its own key: each snapshot is one call costing 3 credits, two snapshots a game day, so about 180 credits a month. If the key is shared with the NFL and CFB collectors, all three together use roughly 415 a month in October–November. Over the limit, odds requests fail until the monthly reset (nothing is charged).
   - Optional email: `EMAIL_USER`, `EMAIL_APP_PASSWORD`, `EMAIL_TO` (Gmail app password, same as the NFL repo).
2. ESPN and Kalshi need no keys.
3. Scheduled workflows only run from the default branch, so the workflow must be on `main`.
4. **Checks you can run any time** (Actions → NBA Betting Data Collector → Run workflow):
   - `probe` reports which data sources answer from GitHub's servers.
   - `validate` downloads ESPN box scores for ~40 games from the 2025-26 historical CSV and compares each stat with the values recovered from that CSV, writing a table to the run summary. All rows should be at or near 100%.

Manual runs (Actions → NBA Betting Data Collector → Run workflow) accept a mode, a date override and `force` to retake a snapshot.

Locally:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
ODDS_API_KEY=... python collect_nba.py --mode morning
```

## Data files (`data/`)

### `historical_nba_cumulative_stats.csv`
One row per game with each team's **season-to-date averages from before that game**, so a row never contains its own result. This is the original 2025-26 file (811 games, Oct 21 – Feb 11) with this season's games appended.

- The first 50 columns are unchanged from the original file. Shooting percentages are total makes over total attempts. `plus` is the average point margin.
- New columns at the end: `season`, `game_type` (regular / play-in / playoffs), `OREB/G`, `OPP_PTS/G` (points allowed), `POSS/G` (estimated possessions: FGA − OREB + TOV + 0.44·FTA), `rest_days` and `back_to_back`. They are blank for the 2025-26 rows, whose box scores were never collected.
- Today's games are added by the overnight run with blank `home_points`, `away_points` and `outcome`, which are filled in the next morning once the game is final.
- A team's first game of the season has 0 for every average, matching the original file; filter on `home_games`/`away_games` if needed.
- The current season is recomputed from `team_game_logs.csv` on every run, so a late box score or stat correction flows through automatically. Earlier seasons are never modified.

### `team_game_logs.csv`
One row per team per final game: the box score totals everything else is computed from.

### `games.csv`
The season schedule with tip-off times, status and final scores.

### `odds_snapshots.csv`
Append-only. One row per snapshot × game × sportsbook (every US book the Odds API returns), with moneyline, spread and total plus their prices. `snapshot_label` is `morning` or `closing`.

### `kalshi_snapshots.csv`
Append-only. Every open line in Kalshi's NBA game-total markets (`KXNBATOTAL`, "over X points") per snapshot: bid/ask, last price, price 24h ago, volume, open interest. For each game's highest-volume line, `open_price` (first trade) and `price_change` (last − open) are added.

### `kalshi_spread_snapshots.csv`
The same for Kalshi's spread markets (`KXNBASPREAD`, "TEAM wins by over X points"), with a `team` column naming whose margin each line is.

### `predictions_history.csv`
Every logged forecast: each model's mean and spread, the BPS blend, lines, prices, win/cover/over probabilities and 1,000 draws per market. Started from the Colab history (Oct 20 – Dec 29, 2026) and appended to by GitHub Actions. Colab keeps writing its own copy on Drive.

### `nba_merged_data.csv`
The model-ready table for the current season: the historical stats row, the morning lines with the original column names (`DraftKings - Over/Under Total`, …), the same for closing lines prefixed with `Close `, a `Consensus` median across all books, Kalshi's top-volume total line, Kalshi's top-volume spread line (`Kalshi Spread Team` wins by more than `Kalshi Spread Line`; plus `Kalshi Spread Covered` once the game is final), and the results `Total Score`, `Over Hit (...)` and `Home Covered (...)` (blank on a push or before the game is played).

## Modeling dashboard (`model/`)

A draft of the NBA version of the NFL dashboard. Three models each forecast **both** the total and the home margin, and Bayesian Predictive Synthesis (the same Rao-Blackwellized particle filter as the NFL dashboard, generalized from 2 to 3 inputs) blends them in each market.

| Model | What it uses |
|---|---|
| A · Pace × efficiency | Expected possessions × points per possession from both teams' shrunk pace, offensive and defensive ratings, plus rest and back-to-backs |
| B · Team strength | An offense and defense rating per team-season that carries over between seasons (AR(1) toward average), home court, and a shared game-level pace effect |
| C · Market-anchored | The morning line plus small learned adjustments, including how far Kalshi's implied total and home margin sit from the books' lines; uses only its priors (the line itself) until games with lines are graded |

- Kalshi's implied numbers: each "over X" line priced at p implies a median total of X + 18·z(p), and each "TEAM wins by over X" line a median margin for that team of X + 12.5·z(p). Lines are averaged, weighted toward liquid lines near 50/50, and the gap to the books' line is capped at ±6 points for totals and ±4 for the margin. Games without a Kalshi market get a gap of 0, so the books' line alone anchors them. The learned weight starts at 0 (prior N(0, 0.3), one weight per market), so Kalshi only moves the forecast once graded games show it adds something.
- Early-season stats are shrunk toward league average: weight = games / (games + 10), so opening night uses league averages instead of the CSV's zeros.
- Brier skill is measured against the market de-vigged from each game's own over/under (or spread) prices.
- Money Ball has two bet rules, chosen on its tab:
  - **Expected value (default):** bet a side only when P(win) × payout − P(loss), at the best price across books, is at least the threshold you set (3% by default). Pushes return the stake. A quarter-Kelly stake (capped at 5% of bankroll) is shown as a sizing guide.
  - **Credible interval (the NFL rule):** bet when the line falls outside the BPS interval. NBA game-to-game noise makes this interval wide, so it bets rarely.
- **Moneyline:** for each game, the side with the better expected value, the model's and the book's win %, and an adjusted win % that decides the bet. The adjustment moves the book's probability (vig removed) toward the model's by a learned trust weight between 0 and 1: prior N(0.5, 0.25), updated by how past disagreements turned out, using earlier dates only. *Bet at or better* is the worst price that still returns the EV threshold. In the first 285 games, betting the raw model win % lost about 19 units.
- **Picking winners (Skill tab):** the model's straight-up picks against the books' moneyline favorites: running lead, record when they disagree, win % skill, and whether the gap is bigger than luck.
- **Diagnostics tab:** sampler health for each model (max R̂, minimum bulk and tail ESS, divergences, E-BFMI), trace, density and rank plots for any parameter, a table of every parameter's posterior and convergence, and how the BPS weights on A, B and C moved game by game, with the particle filter's effective sample size.
- Bets are graded at the best price across books, with ROI and closing line value (morning line vs. closing line). A sweep chart shows selectivity, win rate and ROI across thresholds or interval widths.
- Files: `nba_model_core.py` (features, BPS, odds, grading; numpy/pandas only, unit-tested), `nba_models.py` (PyMC models), `nba_dashboard.py` (pipelines and Dash UI).
- **Single code block, like the NFL dashboard:** `nba_dashboard_colab.py` holds the theme, dashboard, model training, predictions and historical charts in one file, and `NBA_Dashboard.ipynb` is the same code as one notebook cell.

Run in Colab: open `model/NBA_Dashboard.ipynb` (File → Upload notebook, or File → Open notebook → GitHub tab) and run its one cell, or paste `model/nba_dashboard_colab.py` into a cell.

Both are generated from the module files. After editing those, rebuild with `python model/build_colab.py`; a test fails if either falls out of sync.

Daily, after the overnight data run: **1 Train → 2 Optimize BPS → 3 Predict**. Model state and `predictions_history.csv` are saved to Google Drive under `Stonks/Basketball/NBA/2026-27`.

## Scope

- Preseason, All-Star and the NBA Cup final are excluded. The Cup final doesn't count toward team records; the other Cup games are regular-season games and are included.
- Data sources: [ESPN's public site API](https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard) (schedule, box scores), [The Odds API](https://the-odds-api.com), [Kalshi](https://kalshi.com) series `KXNBATOTAL` and `KXNBASPREAD`.
- NBA.com's own feeds (stats.nba.com and cdn.nba.com) refuse requests from GitHub Actions servers with HTTP 403, so they are not used. ESPN's team box scores match the original CSV's source stat for stat (rebounds = `totalRebounds`, turnovers = `turnovers`, fouls = `fouls`).
- `game_id` is ESPN's event id for games collected by this pipeline (e.g. `401809243`); the original 2025-26 rows keep their NBA.com ids (e.g. `0022500001`).
