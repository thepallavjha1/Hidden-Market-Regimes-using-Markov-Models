# Detecting Hidden Financial Market Regimes (NIFTY 50, 2015–2025)

Code for the empirical study behind the manuscript *Detecting Hidden Financial Market
Regimes: A Comparative Study of Markov Switching Models, Hidden Markov Models, and
Machine Learning in the Indian Equity Market*. One command downloads the data and
produces every number, table and figure in `paper/main.tex`.

The study has two stages:

- **Stage 1: regime identification.** Markov Switching Regression (MSR), Gaussian HMM,
  Gaussian Mixture Model (GMM), K-Means and GARCH(1,1)-t are estimated in 28 rolling
  windows: train on 4 years, test on the next quarter, from 2019Q1 to 2025Q4. Only
  filtered (real-time) state probabilities are used. This stage tests **H1**
  (distinguishable regimes) and **H2** (Markov models capture persistence better).
- **Stage 2: transition forecasting.** Entry into the high-volatility regime within
  *h* = 5 days is forecast with benchmarks, logistic regression and XGBoost, on price
  history (F0) and on price history plus India VIX and turnover (F1). This stage tests
  **H3** (the indicators improve forecasts).

The design (parameters, tests and decision rules) is set out in the paper
(`paper/main.tex`). All parameters are in `config.yaml`.

---

## 1. Requirements

- Windows, macOS or Linux
- **Python 3.12**
- About 2–3 GB of free RAM with the current `n_jobs: 2`. If memory is short, lower
  `n_jobs` in `config.yaml` (see Section 6).
- An internet connection for the data download (NSE through `nselib`, plus Yahoo
  Finance for the cross-check)
- Optional: a LaTeX distribution with `pdflatex`, to compile the paper locally.
  Otherwise upload `paper/` to Overleaf.

## 2. Folder structure

```
config.yaml             every parameter (seeds, windows, grids, thresholds)
run.py                  single entry point: python run.py <stage> [--force]
requirements.txt        exact pinned package versions
src/data.py             download (NSE, Yahoo fallback), validation, cleaning
src/features.py         Table 1 features, descriptive statistics
src/models.py           MSR, HMM, GMM, K-Means, GARCH, Student-t EM, log-space forward filter
src/identification.py   rolling Stage 1, choice of K, H1 and H2
src/forecasting.py      target, purging, benchmarks, learners, H3
src/evaluation.py       metrics, Giacomini-White test, Holm, moving-block bootstrap
src/robustness.py       Section 6.4 robustness checks
src/reporting.py        all figures, tables and paper/numbers.tex
tests/                  pytest checks on simulated data (models, leakage, purging)
data/raw/               nifty50.csv, india_vix.csv (downloaded; never edited)
data/processed/         features.parquet and resumable caches
results/                machine-readable outputs (JSON / parquet)
paper/                  main.tex, numbers.tex, figures/, tables/  (self-contained for Overleaf)
```

## 3. Setup (one time)

Open a terminal in the project folder.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call the interpreter
directly as `.venv\Scripts\python.exe` instead of `python`.

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check the installation:

```bash
python run.py --help
```

## 4. Running the study

### Everything at once

```bash
python run.py all
```

This runs the stages in order: `data`, `features`, `test`, `identify`, `forecast`,
`robustness` and `report`. A finished stage loads its saved output instead of
recomputing. Add `--force` to recompute everything from scratch:

```bash
python run.py all --force
```

`--force` never overwrites the raw data: the data stage re-validates the files already in
`data/raw/`. To download the data again, delete `data/raw/nifty50.csv` and
`data/raw/india_vix.csv` first.

### Step by step (recommended for the first run)

| Step | Command | What it does | Main output | Approx. time* |
|---|---|---|---|---|
| 1 | `python run.py data` | Downloads NIFTY 50 (OHLC and turnover) and India VIX from NSE month by month, cross-checks closes against Yahoo `^NSEI`, and validates the data. It stops with a message if validation fails. | `data/raw/*.csv`, `results/data_validation.json` | 5–10 min |
| 2 | `python run.py features` | Builds the Table 1 features and descriptive statistics (moments, Jarque–Bera, Ljung–Box) | `data/processed/features.parquet`, `results/descriptive.json` | seconds |
| 3 | `python run.py test` | Runs the pytest suite on simulated data (parameter recovery, HMM = GMM with equal rows, implied entry probability, brute-force filter, label shuffling, leakage, purging) | console | < 1 min |
| 4 | `python run.py identify` | Chooses K on the first window, runs the 28 rolling Stage 1 fits, the 999-replication bootstrap LR test, H1 and H2 | `results/stage1_*.json/parquet`, `results/h1_lr_bootstrap.json` | 30–90 min |
| 5 | `python run.py forecast` | Builds the Stage 2 target, tunes and fits the learners in every block, runs H3 | `results/stage2_*.json/parquet` | 10–30 min |
| 6 | `python run.py robustness` | Other K, Student-t states, h = 10 and 20, 3-year and expanding windows, model-free target, 3-day minimum duration, subperiods, sample without 2020 | `results/robustness.json` | 2–5 h |
| 7 | `python run.py report` | Writes all figures (PDF), LaTeX tables and `paper/numbers.tex` | `paper/figures/`, `paper/tables/`, `paper/numbers.tex` | < 1 min |

\*Rough guide. On the 8 GB laptop used for this study, with 2 workers (`n_jobs: 2`), the two
999-replication bootstrap tests took about 3 hours each (in `identify` and in the Student-t robustness
row). Robustness is the longest step because it re-estimates Stage 1 four times.

**Interruptions are safe.** The rolling fits, the bootstrap replications (saved every 50) and the
robustness rows are cached in `data/processed/cache_*`. Re-running the same command resumes where
it stopped. `--force` deletes these caches (but not the raw data).

### Compiling the paper

With LaTeX installed locally:

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```

On Overleaf, upload the whole `paper/` folder (`main.tex`, `numbers.tex`, `figures/`,
`tables/`) and compile with pdfLaTeX. All paths are relative. Every number in the
paper comes from `numbers.tex` and the generated tables, so after a new run you only
re-upload these files.

## 5. Data sources

| Series | Fields | Source | Period |
|---|---|---|---|
| NIFTY 50 | date, open, high, low, close, turnover (Rs crore) | NSE via `nselib.capital_market.index_data` | 1 Sep 2014 – 31 Dec 2025 |
| India VIX | date, close | NSE via `nselib.capital_market.india_vix_data` | same |
| Cross-check only | NIFTY 50 close | Yahoo Finance `^NSEI` via `yfinance` | same |

The 2014 data only initialise the rolling features. The study sample runs from
January 2015 to December 2025.

**Download record** (update after each download; the run also writes source, date and
row counts to `results/data_validation.json`):

| File | Source | Download date | Rows | Status |
|---|---|---|---|---|
| `data/raw/nifty50.csv` | NSE (nselib `index_data`) | 2026-12-26 | 2,805 (2014-09-01 to 2025-12-31) | validated |
| `data/raw/india_vix.csv` | NSE (nselib `india_vix_data`) | 2026-12-27 | 2,805 (2014-09-01 to 2025-12-31) | validated |

**Validation result (2026-12-27).** All 2,787 NSE closes with a Yahoo `^NSEI` counterpart matched within 0.1%; 18 NSE dates have no Yahoo row. Four daily moves exceeded 7%, all in March–April 2020 and all confirmed by Yahoo; they stay in. There are 9 weekend special sessions (kept) and no trading day without VIX.

**Download method.** `nselib` truncates long responses (about 70 rows), so a request
for a whole year returned only January to mid-April. The code therefore loops over
calendar years and requests each month separately. It pauses 2 seconds between calls
and retries up to 3 times with waits of 5, 15 and 45 seconds.

**Fallbacks.**
- If the NSE **VIX** download fails, the code uses Yahoo `^INDIAVIX` and records this
  in `data_validation.json`. The source then appears in the paper automatically.
- **Turnover must come from NSE.** If the NSE index download fails, download the
  NIFTY 50 historical data from the Nifty Indices website (niftyindices.com, Reports →
  Historical Data) and combine it into `data/raw/nifty50.csv` with the columns
  `date,open,high,low,close,turnover` (date as `YYYY-MM-DD`). If needed, save India VIX
  from the NSE India VIX historical page as `data/raw/india_vix.csv` with the columns
  `date,close`. Then run `python run.py data`. Existing raw files are not downloaded
  again.

**Validation** (the run fails loudly if any check fails):
- dates unique and sorted
- no missing closes
- low ≤ open, close ≤ high
- 240–252 rows for each full year

**Reported for inspection, not removed:**
- every date on which NSE and Yahoo closes differ by more than 0.1%
- every daily move above 7%, with a Yahoo confirmation flag
- weekend sessions
- weekday sessions with unusually low turnover (for example Muhurat trading)
- trading days without a VIX value

Prices are never forward-filled. Days without VIX are dropped from Stage 2 only.

## 6. Configuration and memory

All parameters are in `config.yaml`. The design parameters (windows, K candidates,
thresholds, horizons, grids, bootstrap settings) are fixed. Do not change them to
obtain a different result.

`n_jobs` sets the number of parallel worker processes for the rolling fits and
bootstraps. Each worker holds its own copy of the data and models:

- `n_jobs: 2` (current setting): lower memory use; chosen because runs with 4 workers were
  stopped for low memory on an 8 GB laptop
- `n_jobs: 4`: about twice as fast, about 3–4 GB of RAM
- `n_jobs: -1`: all cores, fastest, but needs the most memory

The number of workers does not change any result: every replication and block has its own fixed seed.

All random seeds derive from `seed: 42`.

## 7. Outputs

| File | Content |
|---|---|
| `results/data_validation.json` | sources, download date, row counts and all validation listings |
| `results/descriptive.json` | descriptive statistics and the list of VIX gap days |
| `results/stage1_daily.parquet` | filtered probabilities, real-time labels and log scores for every block and day |
| `results/stage1_params.json` | choice of K, fitted parameters per block, failed or non-converged starts, degenerate states |
| `results/h1_lr_bootstrap.json` | bootstrap LR test of one against two regimes |
| `results/stage1_summary.json` | H1, H2, regime characteristics, ARI stability, detection delays |
| `results/stage2_predictions.parquet` | test-day predictions and alarms of every model |
| `results/stage2_summary.json` | forecast metrics with bootstrap CIs, H3, entries, fallbacks |
| `results/robustness.json` | every robustness row with its H1, H2 and H3 verdicts |

## 8. Implementation notes

- **No look-ahead.**
  - All real-time results use a log-space forward filter (`src/models.py`).
  - hmmlearn's `predict` (Viterbi) and `predict_proba` (smoothed) are never used.
  - Scaling, fitting, tuning and thresholds use training data only.
  - The GARCH variance recursion starts from the training-window mean squared
    residual. `arch`'s own `fix()` initialises from the whole series, which the leakage
    test caught, so it is not used.
- **Purging.** The last *h* + *d* − 1 training days are dropped (*d* = minimum duration,
  1 by default), and the same gap is applied between inner folds. `tests/test_leakage.py`
  checks this.
- **Units.** Returns are multiplied by 100 for fitting. Log scores are corrected back to
  decimal-return units (+ln 100 per day) before models are compared.
- **Student-t robustness.** statsmodels' MSR supports only Gaussian errors. In the
  Student-t check, the MSR is replaced by a Student-t HMM on returns (the MSR with φ = 0),
  fitted by a custom EM. This is stated in the paper.
- **Expanding window.** The Giacomini–White test is not valid there, so H2 and H3 use
  moving-block bootstrap intervals instead.

## 9. Reproducing from a clean state

```bash
python run.py all --force
```

Then compile `paper/main.tex` (or upload `paper/` to Overleaf). Re-running overwrites
the same filenames, and there are no timestamps in filenames.
