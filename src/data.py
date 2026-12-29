"""Download, validate and clean NIFTY 50 and India VIX daily data.

Primary source: NSE via nselib. Fallback for prices or VIX only: Yahoo Finance.
Turnover must come from NSE.
"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cfg_path(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True) if p.suffix == "" else p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- download
def _chunks(start: pd.Timestamp, end: pd.Timestamp, unit: str):
    """Calendar-year loop, split into monthly (or yearly) requests."""
    for year in range(start.year, end.year + 1):
        y0 = max(start, pd.Timestamp(year, 1, 1))
        y1 = min(end, pd.Timestamp(year, 12, 31))
        if unit == "year":
            yield y0, y1
            continue
        m = y0
        while m <= y1:
            m_end = min(y1, m + pd.offsets.MonthEnd(0))
            yield m, m_end
            m = m_end + pd.Timedelta(days=1)


def _retry(fn, cfg):
    waits = cfg["data"]["retry_wait_seconds"]
    last = None
    for attempt in range(cfg["data"]["max_retries"]):
        try:
            return fn()
        except Exception as e:  # network / parsing errors
            last = e
            print(f"    attempt {attempt + 1} failed: {e!r}; waiting {waits[attempt]}s")
            time.sleep(waits[attempt])
    raise RuntimeError(f"request failed after retries: {last!r}")


def _nse_download(kind: str, cfg: dict) -> pd.DataFrame:
    from nselib import capital_market as cm

    start = pd.Timestamp(cfg["data"]["download_start"])
    end = pd.Timestamp(cfg["data"]["download_end"])
    frames = []
    for a, b in _chunks(start, end, cfg["data"]["request_chunk"]):
        fa, fb = a.strftime("%d-%m-%Y"), b.strftime("%d-%m-%Y")
        if kind == "index":
            fn = lambda: cm.index_data(index=cfg["data"]["nse_index_name"], from_date=fa, to_date=fb)
        else:
            fn = lambda: cm.india_vix_data(from_date=fa, to_date=fb)
        df = _retry(fn, cfg)
        print(f"  {kind} {fa}..{fb}: {0 if df is None else len(df)} rows")
        if df is not None and len(df):
            frames.append(df)
        time.sleep(cfg["data"]["pause_seconds"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["TIMESTAMP"], format="mixed", dayfirst=True)
    return out


def _clean_nse_index(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({
        "date": raw["date"],
        "open": pd.to_numeric(raw["OPEN_INDEX_VAL"], errors="coerce"),
        "high": pd.to_numeric(raw["HIGH_INDEX_VAL"], errors="coerce"),
        "low": pd.to_numeric(raw["LOW_INDEX_VAL"], errors="coerce"),
        "close": pd.to_numeric(raw["CLOSE_INDEX_VAL"], errors="coerce"),
        "turnover": pd.to_numeric(raw["TURN_OVER"], errors="coerce"),
    })
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def _clean_nse_vix(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({"date": raw["date"], "close": pd.to_numeric(raw["CLOSE_INDEX_VAL"], errors="coerce")})
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def _yahoo(ticker: str, cfg: dict) -> pd.DataFrame:
    import yfinance as yf

    end = pd.Timestamp(cfg["data"]["download_end"]) + pd.Timedelta(days=1)
    df = yf.download(ticker, start=cfg["data"]["download_start"], end=end.strftime("%Y-%m-%d"),
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns=str.lower)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df[["date", "open", "high", "low", "close"]].dropna(subset=["close"])


# ----------------------------------------------------------------------------- validation
class ValidationError(RuntimeError):
    pass


def validate(nifty: pd.DataFrame, vix: pd.DataFrame, yahoo: pd.DataFrame, cfg: dict) -> dict:
    d = cfg["data"]
    rep: dict = {}
    for name, df in [("nifty", nifty), ("vix", vix)]:
        if not df["date"].is_unique or not df["date"].is_monotonic_increasing:
            raise ValidationError(f"{name}: dates not unique/sorted")
        if df["close"].isna().any():
            raise ValidationError(f"{name}: missing closes on {df.loc[df.close.isna(), 'date'].tolist()}")
    bad = nifty[(nifty.low > nifty[["open", "close"]].min(axis=1) + 1e-9) |
                (nifty.high < nifty[["open", "close"]].max(axis=1) - 1e-9)]
    if len(bad):
        raise ValidationError(f"OHLC inconsistent on {bad.date.dt.date.tolist()}")
    if nifty["turnover"].isna().any() or (nifty["turnover"] <= 0).any():
        raise ValidationError("missing or non-positive turnover")

    counts = nifty.groupby(nifty.date.dt.year).size()
    full_years = [y for y in counts.index if pd.Timestamp(d["study_start"]).year <= y <= pd.Timestamp(d["study_end"]).year]
    rep["rows_per_year"] = {int(k): int(v) for k, v in counts.items()}
    off = {int(y): int(counts[y]) for y in full_years if not d["rows_per_year_min"] <= counts[y] <= d["rows_per_year_max"]}
    if off:
        raise ValidationError(f"row counts outside [{d['rows_per_year_min']}, {d['rows_per_year_max']}]: {off}")
    vc = vix.groupby(vix.date.dt.year).size()
    rep["vix_rows_per_year"] = {int(k): int(v) for k, v in vc.items()}

    # cross-check closes against Yahoo
    m = nifty.merge(yahoo[["date", "close"]], on="date", how="left", suffixes=("", "_yahoo"))
    rel = (m.close / m.close_yahoo - 1).abs()
    diff = m[rel > d["crosscheck_tolerance"]]
    rep["yahoo_crosscheck"] = {
        "matched_days": int(m.close_yahoo.notna().sum()),
        "nse_days_missing_in_yahoo": int(m.close_yahoo.isna().sum()),
        "days_differing_gt_tol": [
            {"date": str(r.date.date()), "nse": float(r.close), "yahoo": float(r.close_yahoo),
             "rel_diff": float(abs(r.close / r.close_yahoo - 1))} for r in diff.itertuples()],
        "yahoo_days_missing_in_nse": [str(x.date()) for x in
                                      sorted(set(yahoo.date) - set(nifty.date))
                                      if pd.Timestamp(d["download_start"]) <= x <= pd.Timestamp(d["download_end"])],
    }

    # large moves
    ret = nifty.close.pct_change()
    big = nifty.loc[ret.abs() > d["large_move_threshold"]].copy()
    big["move"] = ret[big.index]
    rep["large_moves"] = [{"date": str(r.date.date()), "move": float(r.move), "close": float(r.close),
                           "yahoo_confirms": bool(abs(_yahoo_move(yahoo, r.date) - r.move) < 0.005)}
                          for r in big.itertuples()]

    # special sessions
    wk = nifty[nifty.date.dt.dayofweek >= 5]
    rep["special_sessions"] = [{"date": str(r.date.date()), "weekday": r.date.day_name(),
                                "turnover": float(r.turnover)} for r in wk.itertuples()]
    # weekday sessions with unusually low turnover (e.g. Muhurat trading): below 25% of the
    # median turnover of the surrounding 20 sessions. Listed for inspection; kept in the data.
    med = nifty["turnover"].rolling(21, center=True, min_periods=5).median()
    low = nifty[(nifty.turnover < 0.25 * med) & (nifty.date.dt.dayofweek < 5)]
    rep["low_turnover_sessions"] = [{"date": str(r.date.date()), "weekday": r.date.day_name(),
                                     "turnover": float(r.turnover)} for r in low.itertuples()]

    # VIX coverage on trading days
    missing_vix = sorted(set(nifty.date) - set(vix.date))
    rep["vix_missing_on_trading_days"] = [str(x.date()) for x in missing_vix]
    rep["vix_days_not_in_nifty"] = [str(x.date()) for x in sorted(set(vix.date) - set(nifty.date))]
    return rep


def _yahoo_move(yahoo: pd.DataFrame, dt) -> float:
    y = yahoo.set_index("date").close
    if dt not in y.index:
        return np.nan
    i = y.index.get_loc(dt)
    return float(y.iloc[i] / y.iloc[i - 1] - 1) if i > 0 else np.nan


# ----------------------------------------------------------------------------- entry point
def run(cfg: dict, force: bool = False) -> dict:
    raw = cfg_path(cfg, "raw")
    f_n, f_v = raw / "nifty50.csv", raw / "india_vix.csv"
    rep_path = cfg_path(cfg, "results") / "data_validation.json"
    sources = {"nifty": "NSE (nselib.capital_market.index_data)",
               "vix": "NSE (nselib.capital_market.india_vix_data)"}
    if f_n.exists() and f_v.exists() and rep_path.exists() and not force:
        print("data: raw files exist; loading saved validation report")
        return json.loads(rep_path.read_text(encoding="utf-8"))
    # Raw files are never overwritten: --force re-validates them. To download again, delete them first.
    if rep_path.exists():
        sources.update(json.loads(rep_path.read_text(encoding="utf-8")).get("sources", {}))
    if f_n.exists() and f_v.exists():
        print("data: raw files exist and are kept; re-validating")

    if not f_n.exists():
        print("downloading NIFTY 50 from NSE ...")
        try:
            nifty = _clean_nse_index(_nse_download("index", cfg))
        except Exception as e:
            raise SystemExit(
                f"NSE index download failed ({e!r}). Turnover must come from NSE: download the NIFTY 50 "
                "historical data CSVs from niftyindices.com into data/raw/ and name the combined file nifty50.csv "
                "with columns date,open,high,low,close,turnover.")
        nifty.assign(date=nifty.date.dt.strftime("%Y-%m-%d")).to_csv(f_n, index=False)
    if not f_v.exists():
        print("downloading India VIX from NSE ...")
        try:
            vix = _clean_nse_vix(_nse_download("vix", cfg))
        except Exception as e:
            print(f"NSE VIX failed ({e!r}); falling back to Yahoo {cfg['data']['yahoo_vix_ticker']}")
            vix = _yahoo(cfg["data"]["yahoo_vix_ticker"], cfg)[["date", "close"]]
            sources["vix"] = f"Yahoo Finance ({cfg['data']['yahoo_vix_ticker']})"
        vix.assign(date=vix.date.dt.strftime("%Y-%m-%d")).to_csv(f_v, index=False)

    nifty, vix = load_raw(cfg)
    print("downloading Yahoo ^NSEI for cross-check ...")
    yahoo = _yahoo(cfg["data"]["yahoo_price_ticker"], cfg)
    rep = validate(nifty, vix, yahoo, cfg)
    rep["sources"] = sources
    # raw files are never edited after download, so their modification time is the download time
    dl = {k: str(date.fromtimestamp(f.stat().st_mtime)) for k, f in (("nifty", f_n), ("vix", f_v))}
    rep["download_dates"] = dl
    rep["download_date"] = max(dl.values())
    rep["rows"] = {"nifty": int(len(nifty)), "vix": int(len(vix))}
    rep["range"] = {"nifty": [str(nifty.date.min().date()), str(nifty.date.max().date())],
                    "vix": [str(vix.date.min().date()), str(vix.date.max().date())]}
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"data validated: {rep['rows']}; {len(rep['yahoo_crosscheck']['days_differing_gt_tol'])} days differ "
          f"from Yahoo by >0.1%; {len(rep['large_moves'])} moves >7%; {len(rep['special_sessions'])} weekend sessions; "
          f"{len(rep['vix_missing_on_trading_days'])} trading days without VIX")
    return rep


def load_raw(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = cfg_path(cfg, "raw")
    nifty = pd.read_csv(raw / "nifty50.csv", parse_dates=["date"])
    vix = pd.read_csv(raw / "india_vix.csv", parse_dates=["date"])
    return nifty, vix
