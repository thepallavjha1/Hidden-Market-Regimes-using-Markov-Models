"""Section 6.4 robustness checks. Each row re-decides H1, H2 and H3."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import forecasting as F
from src import identification as I
from src.data import cfg_path
from src.features import run as load_features


def _verdicts(s1: dict | None, s2: dict | None, h1a: dict | None, note: str = "") -> dict:
    row = {"note": note}
    if s1 is not None:
        h1b = s1["h1b"]
        row["h1b_vr"], row["h1b_ci"] = h1b["vr"], h1b["ci"]
        row["h1"] = bool(h1a["p"] < 0.05 and h1b["supported"]) if h1a is not None else None
        row["h1a_p"] = h1a["p"] if h1a is not None else None
        row["h2"] = s1["h2"]["supported"]
        row["h2_ls_diff"] = s1["h2"]["ls_diff"]["mean"]
        row["h2_ls_p"] = s1["h2"]["ls_diff"]["p"]
        row["h2_short"] = s1["h2"]["short_spells_per_year"]
    if s2 is not None:
        row["h3"] = s2["h3"]["supported"]
        row["h3_tests"] = {k: {"mean": v["mean"], "p_holm": v["p_holm"]} for k, v in s2["h3"]["tests"].items()}
        row["n_entries"] = s2["n_entries"]
        row["n_at_risk"] = s2["n_at_risk"]
    return row


def _primary(cfg):
    feat = load_features(cfg)
    s1 = I.run(cfg, False)
    F.run(cfg, False)
    blocks = F.load_primary_blocks(cfg)
    lr = json.loads((cfg_path(cfg, "results") / "h1_lr_bootstrap.json").read_text(encoding="utf-8"))
    return feat, s1, blocks, lr


def run(cfg: dict, force: bool = False) -> dict:
    path = cfg_path(cfg, "results") / "robustness.json"
    if path.exists() and not force:
        print("robustness: loading saved results")
        return json.loads(path.read_text(encoding="utf-8"))
    feat, s1p, blocks_p, lr = _primary(cfg)
    proc = cfg_path(cfg, "processed")
    if force:
        for p in proc.glob("cache_rob_*"):
            p.unlink()
    K = s1p["K"]
    rows = {}
    part_path = proc / "cache_rob_rows.json"
    if part_path.exists():
        rows = json.loads(part_path.read_text(encoding="utf-8"))

    def save(name, row):
        rows[name] = row
        part_path.write_text(json.dumps(rows, indent=2, default=F._json_default), encoding="utf-8")
        print(f"robustness row done: {name}", flush=True)

    tgt0 = F.default_target(cfg)
    p_oos = None

    # ---- Stage 1 re-estimations: other K, Student-t, 3-year window, expanding window
    specs = {
        "other_K": dict(I.default_spec(cfg, [k for k in cfg["stage1"]["k_candidates"] if k != K][0])),
        "student_t": {**I.default_spec(cfg, K), "dist": "t"},
        "train_3y": {**I.default_spec(cfg, K), "train_years": cfg["rolling"]["short_train_years"]},
        "expanding": {**I.default_spec(cfg, K), "expanding": True},
    }
    for name, spec in specs.items():
        if name in rows:
            continue
        blocks = I.run_rolling(feat, spec, cfg, proc / f"cache_rob_{name}_s1.pkl")
        oos = I.oos_panel(blocks, feat)
        mode = "bootstrap" if spec["expanding"] else "gw"
        h1a, note = lr, ""
        if name == "student_t":
            lp = proc / "cache_rob_lr_t.json"
            if lp.exists():
                h1a = json.loads(lp.read_text(encoding="utf-8"))
            else:
                h1a = I.h1_lr_bootstrap(feat, cfg, dist="t")
                lp.write_text(json.dumps(h1a, indent=2, default=float), encoding="utf-8")
            note = "MSR replaced by a Student-t HMM on returns (phi = 0); H1(a) re-run with t states"
        elif name == "other_K":
            note = f"K = {spec['K']}; H1(a) is the one-versus-two-regime test, unchanged"
        else:
            note = "H1(a) is a full-sample test, unchanged"
        if mode == "bootstrap":
            note += "; H2 and H3 tested with block-bootstrap intervals (GW not valid)"
        s1 = I.stage1_tests(oos, blocks, feat, spec, cfg, h1a, ls_test=mode)
        out = F.run_all(blocks, feat, tgt0, cfg, proc / f"cache_rob_{name}_s2.pkl")
        s2 = F.evaluate(out, feat, tgt0, cfg, test_mode=mode)
        save(name, _verdicts(s1, s2, h1a, note))

    # ---- Stage 2 only: horizons, model-free target, minimum duration
    s2specs = {f"h{h}": {**tgt0, "h": h} for h in cfg["stage2"]["robustness_horizons"]}
    s2specs["model_free_target"] = {**tgt0, "source": "model_free"}
    s2specs["min_duration_3"] = {**tgt0, "min_duration": cfg["robustness"]["min_duration"]}
    for name, tgt in s2specs.items():
        if name in rows:
            continue
        out = F.run_all(blocks_p, feat, tgt, cfg, proc / f"cache_rob_{name}_s2.pkl")
        s2 = F.evaluate(out, feat, tgt, cfg)
        note = "Stage 1 unchanged"
        if name == "min_duration_3":
            note += f"; purge lengthened to {tgt['h'] + tgt['min_duration'] - 1} days"
        save(name, {**_verdicts(None, s2, None, note), "h1": s1p["h1_supported"], "h2": s1p["h2"]["supported"]})

    # ---- subperiods and the sample without 2020 (primary estimates, evaluated on subsets)
    out_p = F.run_all(blocks_p, feat, tgt0, cfg, proc / "cache_stage2_primary.pkl")
    oos_p = I.oos_panel({n: {"frame": b["frame"]} for n, b in blocks_p.items()}, feat)
    spec_p = I.default_spec(cfg, K)
    subs = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in cfg["robustness"]["subperiods"].items()}
    masks = {k: (lambda d, a=a, b=b: np.asarray((d >= a) & (d <= b))) for k, (a, b) in subs.items()}
    ex = cfg["robustness"]["exclude_year"]
    masks[f"excl_{ex}"] = lambda d: np.asarray(pd.DatetimeIndex(d).year != ex)
    for name, fn in masks.items():
        if name in rows:
            continue
        s1 = I.stage1_tests(oos_p, None, feat, spec_p, cfg, lr, subset=fn(oos_p["date"]))
        s2 = F.evaluate(out_p, feat, tgt0, cfg, subset=fn)
        save(name, _verdicts(s1, s2, lr, "primary estimates evaluated on the subperiod; H1(a) full sample"))

    order = list(specs) + list(s2specs) + list(masks)
    res = {"primary": {"h1": s1p["h1_supported"], "h2": s1p["h2"]["supported"],
                       "h3": json.loads((cfg_path(cfg, "results") / "stage2_summary.json").read_text(
                           encoding="utf-8"))["h3"]["supported"]},
           "rows": {k: rows[k] for k in order}}
    path.write_text(json.dumps(res, indent=2, default=F._json_default), encoding="utf-8")
    return res
