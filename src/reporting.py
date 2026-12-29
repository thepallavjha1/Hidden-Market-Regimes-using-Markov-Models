"""All figures, tables and paper numbers. Nothing in the paper is typed by hand."""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.data import cfg_path, load_raw  # noqa: E402
from src.features import run as load_features  # noqa: E402

# ============================================================================ shared style
# Okabe-Ito colour-blind-safe palette; every model keeps its colour and line style everywhere.
COL = {"msr": "#000000", "hmm": "#0072B2", "gmm": "#E69F00", "km": "#009E73", "garch": "#CC79A7",
       "hmm_r": "#0072B2", "gmm_r": "#E69F00", "km_r": "#009E73",
       "base": "#999999", "logit_rv": "#CC79A7", "hmm_implied": "#0072B2",
       "logit_F0": "#56B4E9", "logit_F1": "#D55E00", "xgb_F0": "#009E73", "xgb_F1": "#E69F00"}
LS = {"base": ":", "logit_rv": "-.", "hmm_implied": "--", "logit_F0": "-", "logit_F1": (0, (3, 1, 1, 1)),
      "xgb_F0": (0, (5, 1)), "xgb_F1": (0, (5, 1)), "hmm_r": "-", "gmm_r": "--", "km_r": ":"}
MK = {"logit_F0": "o", "logit_F1": "s", "xgb_F0": "^", "xgb_F1": "v", "hmm_implied": "D", "logit_rv": "x", "base": None}
NAME = {"msr": "MSR", "hmm": "HMM", "gmm": "GMM", "km": "K-Means", "garch": "GARCH(1,1)-$t$",
        "hmm_r": "HMM (returns)", "gmm_r": "GMM (returns)", "km_r": r"K-Means ($|r_t|$)",
        "base": "Event rate", "logit_rv": "Logit (RV)", "hmm_implied": "HMM-implied",
        "logit_F0": r"Logit $\mathcal{F}_0$", "logit_F1": r"Logit $\mathcal{F}_1$",
        "xgb_F0": r"XGBoost $\mathcal{F}_0$", "xgb_F1": r"XGBoost $\mathcal{F}_1$"}
TNAME = {k: v.replace("$\\mathcal{F}_0$", "$\\mathcal{F}_0$") for k, v in NAME.items()}
FULL_W = 16 / 2.54


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "lines.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.grid": False,
    })


def save(fig, cfg, name):
    fig.savefig(cfg_path(cfg, "figures") / f"{name}.pdf")
    plt.close(fig)


# ============================================================================ helpers
def jload(cfg, name):
    return json.loads((cfg_path(cfg, "results") / name).read_text(encoding="utf-8"))


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if isinstance(x, (bool, np.bool_)):
        return "Yes" if x else "No"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f"{x:.{d}f}"


def fp(p):
    if p is None or not np.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def prel(p):
    """p-value with its relation sign, for use after "$p" in the text, e.g. "=0.098" or "<0.001"."""
    if p is None or not np.isfinite(p):
        return "=\\text{--}"
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def ci(c, d=3):
    return f"[{fmt(c[0], d)}, {fmt(c[1], d)}]"


def verdict(b):
    return "supported" if b else "not supported"


def write_table(cfg, name, body: str):
    (cfg_path(cfg, "tables") / f"{name}.tex").write_text(body, encoding="utf-8")


def macro_name(key: str) -> str:
    words = re.split(r"[^A-Za-z0-9]+", key)
    num = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
           "7": "Seven", "8": "Eight", "9": "Nine"}
    out = "".join(w[:1].upper() + w[1:] for w in words if w)
    return "".join(num.get(c, c) for c in out)


# ============================================================================ figures
def fig_data(feat, cfg):
    fig, ax = plt.subplots(3, 1, figsize=(FULL_W, 4.6), sharex=True)
    ax[0].plot(feat.index, feat["close"], color="k", lw=0.8)
    ax[0].set_ylabel("NIFTY 50 (index points)")
    ax[1].plot(feat.index, feat["r"] * 100, color="k", lw=0.5)
    ax[1].set_ylabel("Log return (%)")
    ax[2].plot(feat.index, feat["vix"], color="k", lw=0.7)
    ax[2].set_ylabel("India VIX (points)")
    ax[2].set_xlabel("Date")
    fig.align_ylabels(ax)
    save(fig, cfg, "fig_data")


def _shade(ax, dates, flag, color="0.75"):
    flag = np.asarray(flag, bool)
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j + 1 < len(flag) and flag[j + 1]:
                j += 1
            ax.axvspan(dates[i], dates[min(j + 1, len(dates) - 1)], color=color, lw=0)
            i = j + 1
        else:
            i += 1


def fig_regimes(oos, feat, cfg, K):
    d = oos["date"].values
    hi = oos["p_hmm"].values > cfg["stage2"]["prob_threshold"]
    fig, ax = plt.subplots(2, 1, figsize=(FULL_W, 3.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    _shade(ax[0], d, hi)
    ax[0].plot(d, feat["close"].reindex(oos.date).values, color="k", lw=0.8)
    ax[0].set_ylabel("NIFTY 50 (index points)")
    ax[1].plot(d, oos["p_hmm"].values, color=COL["hmm"], lw=0.7)
    ax[1].axhline(cfg["stage2"]["prob_threshold"], color="k", ls=":", lw=0.7)
    ax[1].set_ylabel(f"Filtered Pr(regime {K})")
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("Date")
    fig.align_ylabels(ax)
    save(fig, cfg, "fig_regimes")


def fig_strips(oos, cfg, K):
    cmap = plt.get_cmap("Greys", K + 1)
    models = ["hmm", "gmm", "km"]
    fig, ax = plt.subplots(len(models), 1, figsize=(FULL_W, 1.9), sharex=True)
    d = matplotlib.dates.date2num(pd.to_datetime(oos["date"]))
    for a, m in zip(ax, models):
        lab = oos[f"lab_{m}"].values.astype(float)[None, :]
        a.imshow(lab + 1, aspect="auto", cmap=cmap, vmin=0, vmax=K, interpolation="nearest",
                 extent=[d[0], d[-1], 0, 1])
        a.set_yticks([0.5])
        a.set_yticklabels([NAME[m]])
        a.spines[["left", "bottom"]].set_visible(False)
        a.tick_params(left=False)
    ax[-1].xaxis_date()
    ax[-1].set_xlabel("Date (darker = higher-volatility regime)")
    save(fig, cfg, "fig_strips")


def fig_dist(oos, cfg, K):
    fig, ax = plt.subplots(1, 1, figsize=(FULL_W * 0.6, 2.4))
    r = oos["r"].values * 100
    bins = np.linspace(np.nanquantile(r, 0.001), np.nanquantile(r, 0.999), 80)
    styles = ["-", "--", ":"]
    for j in range(K):
        x = r[oos["lab_hmm"].values == j]
        ax.hist(x, bins=bins, density=True, histtype="step", color="k", ls=styles[j % 3],
                label=f"Regime {j + 1} (n = {len(x):,})")
    ax.set_xlabel("Daily log return (%)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    save(fig, cfg, "fig_dist")


def fig_logscore(oos, cfg):
    d = (oos["ls_hmm_r"] - oos["ls_gmm_r"]).cumsum()
    fig, ax = plt.subplots(figsize=(FULL_W * 0.6, 2.3))
    ax.plot(oos["date"], d, color=COL["hmm"])
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative log score,\nHMM $-$ GMM (nats)")
    save(fig, cfg, "fig_logscore")


def fig_entryprob(pred, entries, cfg):
    fig, ax = plt.subplots(figsize=(FULL_W, 2.6))
    for e in entries:
        ax.axvline(pd.Timestamp(e), color="0.55", lw=0.5, zorder=0)
    for m in ["hmm_implied", "logit_F0", "logit_F1"]:
        ax.plot(pred["date"], pred[m], color=COL[m], ls=LS[m], lw=0.7, label=NAME[m])
    ax.plot([], [], color="0.55", lw=0.5, label="Actual entry")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted entry probability")
    leg = ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for line in leg.get_lines():
        line.set_linewidth(1.5)
    save(fig, cfg, "fig_entryprob")


def fig_pr_rel(pred, summ, cfg):
    y = pred["y"].values.astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
    models = ["base", "logit_rv", "hmm_implied", "logit_F0", "logit_F1", "xgb_F0", "xgb_F1"]
    for m in models:
        if m != "base" and y.sum() > 0:
            pr, rc, _ = precision_recall_curve(y, pred[m].values)
            ax[0].plot(rc, pr, color=COL[m], ls=LS[m], label=NAME[m])
        rel = summ["models"][m]["reliability"]
        mp, of = np.array(rel["mean_pred"], float), np.array(rel["obs_freq"], float)
        # bins holding very few days give unstable frequencies; they are omitted from the plot only
        ok = np.isfinite(mp) & (np.array(rel["n"]) >= cfg["reporting"]["min_bin_count"])
        ax[1].plot(mp[ok], of[ok], color=COL[m], ls=LS[m], marker=MK.get(m), ms=3, label=NAME[m])
    ax[0].axhline(y.mean(), color=COL["base"], ls=":", label="Event rate")
    ax[0].set_xlabel("Recall")
    ax[0].set_ylabel("Precision")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(0, 1)
    ax[1].plot([0, 1], [0, 1], color="k", lw=0.6, ls=":")
    ax[1].set_xlabel("Mean predicted probability")
    ax[1].set_ylabel("Observed frequency")
    ax[1].set_xlim(0, 1)
    ax[1].set_ylim(0, 1)
    h, l_ = ax[1].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    save(fig, cfg, "fig_pr_rel")


def fig_transitions(s1, cfg, K):
    models = ["msr", "hmm", "gmm", "km"]
    fig, ax = plt.subplots(1, len(models), figsize=(FULL_W, 1.9))
    for a, m in zip(ax, models):
        T = np.array(s1["regimes"][m]["transitions"], float)
        a.imshow(T, cmap="Greys", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                a.text(j, i, fmt(T[i, j], 2), ha="center", va="center", fontsize=8,
                       color="white" if T[i, j] > 0.5 else "black")
        a.set_xticks(range(K))
        a.set_yticks(range(K))
        a.set_xticklabels([str(k + 1) for k in range(K)])
        a.set_yticklabels([str(k + 1) for k in range(K)])
        a.set_xlabel(f"{NAME[m]}: to regime")
        if m == "msr":
            a.set_ylabel("From regime")
    save(fig, cfg, "fig_transitions")


FEAT_LABEL = {"r": "$r_t$", "abs_r": "$|r_t|$", "rv5": "RV(5)", "rv20": "RV(20)", "rv60": "RV(60)",
              "drawdown": "Drawdown", "p_high": "Filtered Pr(high)", "vix": "India VIX", "vix_change": "VIX change",
              "turnover_dev": "Turnover"}


def gain_share(s2, cfg) -> pd.Series:
    """XGBoost (F1) share of total gain per feature, averaged over test blocks."""
    names = cfg["stage2"]["features_F0"] + cfg["stage2"]["features_F1_extra"]
    g = [s2["meta"][b]["gain"].get("xgb_F1") for b in s2["meta"]]
    g = [x for x in g if x]
    if not g:
        g = [{n: 0.0 for n in names}]
    tot = pd.DataFrame(g)[names]
    return tot.div(tot.sum(axis=1).replace(0, np.nan), axis=0).mean()


def fig_importance(s2, cfg):
    share = gain_share(s2, cfg).sort_values()
    fig, ax = plt.subplots(figsize=(FULL_W * 0.55, 2.6))
    ax.barh([FEAT_LABEL[n] for n in share.index], share.values, color="0.4")
    ax.set_xlabel("Mean share of total gain")
    save(fig, cfg, "fig_importance")


def fig_paths(params, cfg, K):
    names = list(params["blocks"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.6), gridspec_kw={"wspace": 0.35})
    styles = ["-", "--", ":"]
    for j in range(K):
        hv = [np.sqrt(np.array(params["blocks"][n]["params"]["hmm"]["covars"])[j, 0, 0] * 252) for n in names]
        mv = [np.sqrt(np.array(params["blocks"][n]["params"]["msr"]["sigma2"])[j] * 252)
              if "sigma2" in params["blocks"][n]["params"]["msr"] else np.nan for n in names]
        ax[0].plot(x, hv, color=COL["hmm"], ls=styles[j], label=f"HMM regime {j + 1}")
        ax[0].plot(x, mv, color=COL["msr"], ls=styles[j], marker=".", ms=3, label=f"MSR regime {j + 1}")
        pj = [np.array(params["blocks"][n]["params"]["hmm"]["transmat"])[j, j] for n in names]
        ax[1].plot(x, pj, color=COL["hmm"], ls=styles[j], label=f"HMM $p_{{{j + 1}{j + 1}}}$")
    for a in ax:
        a.set_xticks(x[::4])
        a.set_xticklabels([names[i] for i in x[::4]], rotation=45)
        a.set_xlabel("Test block")
    ax[0].set_ylabel("Annualised volatility (%)")
    ax[1].set_ylabel("Staying probability")
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    save(fig, cfg, "fig_paths")


# ============================================================================ tables
def tab_descriptive(desc, cfg):
    rows = [("r", r"Log return $r_t$ (\%)", 100), ("abs_r", r"$|r_t|$ (\%)", 100), ("rv5", r"RV(5) (\%)", 100),
            ("rv20", r"RV(20) (\%)", 100), ("rv60", r"RV(60) (\%)", 100), ("drawdown", r"Drawdown (\%)", 100),
            ("vix", "India VIX", 1), ("vix_change", "VIX change", 1), ("turnover_dev", "Turnover deviation", 1)]
    b = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Variable & $N$ & Mean & SD & Skew. & Kurt. & JB \\", r"\midrule"]
    for k, lab, s in rows:
        d = desc[k]
        b.append(f"{lab} & {d['n']:,} & {d['mean'] * s:.3f} & {d['sd'] * s:.3f} & {d['skew']:.2f} & "
                 f"{d['kurt']:.2f} & {d['jb_stat']:,.0f} \\\\")
    b.append(r"\midrule")
    lb = desc["ljung_box"]
    b.append(r"\multicolumn{7}{l}{Ljung--Box $Q(10)$: $r_t$ " + f"{lb['r']['10']['stat']:.1f} (p = {fp(lb['r']['10']['p'])}); "
             + r"$r_t^2$ " + f"{lb['r2']['10']['stat']:.1f} (p = {fp(lb['r2']['10']['p'])})" + r"} \\")
    b.append(r"\multicolumn{7}{l}{Ljung--Box $Q(20)$: $r_t$ " + f"{lb['r']['20']['stat']:.1f} (p = {fp(lb['r']['20']['p'])}); "
             + r"$r_t^2$ " + f"{lb['r2']['20']['stat']:.1f} (p = {fp(lb['r2']['20']['p'])})" + r"} \\")
    b += [r"\bottomrule", r"\end{tabular}"]
    write_table(cfg, "tab_descriptive", "\n".join(b) + "\n")


def tab_regimes(s1, cfg, K):
    models = ["msr", "hmm", "gmm", "km", "hmm_r", "gmm_r", "km_r"]
    b = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Model & Regime & Mean (\%, ann.) & Vol. (\%, ann.) & Share & Avg.\ spell (days) & Switches/yr \\",
         r"\midrule"]
    for m in models:
        d = s1["regimes"][m]
        for j in range(K):
            first = TNAME[m] if j == 0 else ""
            sw = fmt(d["switches_per_year"], 1) if j == 0 else ""
            b.append(f"{first} & {j + 1} & {fmt(d['mean'][j] * 100, 1)} & {fmt(d['vol'][j] * 100, 1)} & "
                     f"{fmt(d['share'][j], 2)} & {fmt(d['avg_spell'][j], 1)} & {sw} \\\\")
        if m != models[-1]:
            b.append(r"\addlinespace")
    b += [r"\bottomrule", r"\end{tabular}"]
    write_table(cfg, "tab_regimes", "\n".join(b) + "\n")


def tab_hypotheses(s1, lr, cfg):
    h1b, h2 = s1["h1b"], s1["h2"]
    mg = s1["msr_vs_garch"]
    sh = h2["short_spells_per_year"]
    b = [r"\begin{tabular}{p{0.42\textwidth}p{0.36\textwidth}l}", r"\toprule",
         r"Evidence & Estimate & Condition met \\", r"\midrule",
         r"\multicolumn{3}{l}{\textit{H1: distinguishable regimes}} \\",
         f"(a) Bootstrap LR, one vs.\\ two regimes (MSR, $B={lr['B']}$) & LR = {fmt(lr['lr'], 2)}, $p$ = {fp(lr['p'])} & {fmt(lr['p'] < cfg['alpha'])} \\\\",
         f"(b) Next-day variance ratio, high/low (MSR) & {fmt(h1b['vr'], 2)} {ci(h1b['ci'], 2)} & {fmt(h1b['supported'])} \\\\",
         f"Log score MSR $-$ GARCH(1,1)-$t$ (per day) & {fmt(mg['mean'], 4)} {ci(mg['ci'], 4)}, $p$ = {fp(mg['p'])} & -- \\\\",
         r"\addlinespace",
         r"\multicolumn{3}{l}{\textit{H2: persistence (returns-only models)}} \\",
         f"Log score HMM $-$ GMM (per day) & {fmt(h2['ls_diff']['mean'], 4)} {ci(h2['ls_diff']['ci'], 4)}, $p$ = {fp(h2['ls_diff']['p'])} & {fmt(h2['ls_condition'])} \\\\",
         f"Spells $<$ 5 days per year: HMM / GMM / K-Means & {fmt(sh['hmm_r'], 1)} / {fmt(sh['gmm_r'], 1)} / {fmt(sh['km_r'], 1)} & {fmt(h2['fewer_short'])} \\\\",
         f"$\\Delta\\ln$ VR, HMM $-$ GMM & {fmt(h2['separation']['gmm_r']['diff_log_vr'], 3)} {ci(h2['separation']['gmm_r']['ci'], 3)} & {fmt(h2['separation']['gmm_r']['not_weaker'])} \\\\",
         f"$\\Delta\\ln$ VR, HMM $-$ K-Means & {fmt(h2['separation']['km_r']['diff_log_vr'], 3)} {ci(h2['separation']['km_r']['ci'], 3)} & {fmt(h2['separation']['km_r']['not_weaker'])} \\\\",
         r"\bottomrule", r"\end{tabular}"]
    write_table(cfg, "tab_hypotheses", "\n".join(b) + "\n")


def tab_forecast(s2, cfg):
    models = ["base", "logit_rv", "hmm_implied", "logit_F0", "logit_F1", "xgb_F0", "xgb_F1"]
    b = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r"Model & PR-AUC & ROC-AUC & Brier & BSS & Prec. & Recall & F1 & FAR & Lead (days) \\", r"\midrule"]
    for m in models:
        d = s2["models"][m]
        b.append(f"{TNAME[m]} & {fmt(d['pr_auc'])} & {fmt(d['roc_auc'])} & {fmt(d['brier'], 4)} & {fmt(d['bss'])} & "
                 f"{fmt(d['precision'], 2)} & {fmt(d['recall'], 2)} & {fmt(d['f1'], 2)} & {fmt(d['false_alarm_rate'], 2)} & "
                 f"{fmt(d['mean_lead'], 1)} \\\\")
        b.append(f" & {{\\scriptsize {ci(d['pr_auc_ci'])}}} & & {{\\scriptsize {ci(d['brier_ci'], 4)}}} & & & & & & \\\\")
    b.append(r"\midrule")
    for lrn, lab in [("logit", "Logit"), ("xgb", "XGBoost")]:
        t = s2["h3"]["tests"][lrn]
        b.append(f"\\multicolumn{{10}}{{l}}{{{lab}: Brier($\\mathcal{{F}}_1$) $-$ Brier($\\mathcal{{F}}_0$) = "
                 f"{fmt(t['mean'], 5)} {ci(t['ci'], 5)}, $p$ = {fp(t['p'])}, Holm $p$ = {fp(t['p_holm'])}}} \\\\")
    b += [r"\bottomrule", r"\end{tabular}"]
    write_table(cfg, "tab_forecast", "\n".join(b) + "\n")


ROB_LABEL = {"other_K": "Alternative number of regimes", "student_t": "Student-$t$ state distributions",
             "train_3y": "Three-year window", "expanding": "Expanding window",
             "h10": "Horizon $h=10$", "h20": "Horizon $h=20$", "model_free_target": "Model-free target",
             "min_duration_3": "Minimum duration of 3 days", "pre_2020": "Subperiod 2019",
             "during_2020": "Subperiod 2020", "post_2020": "Subperiod 2021--2025", "excl_2020": "Excluding 2020"}


def tab_robustness(rob, s2, cfg):
    yn = lambda v: "--" if v is None else ("Yes" if v else "No")
    b = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"Check & H1 & H2 & H3 & Entries & Days at risk \\", r"\midrule",
         f"Primary specification & {yn(rob['primary']['h1'])} & {yn(rob['primary']['h2'])} & {yn(rob['primary']['h3'])} & "
         f"{fmt(s2['n_entries'])} & {fmt(s2['n_at_risk'])} \\\\",
         r"\midrule"]
    for k, r in rob["rows"].items():
        b.append(f"{ROB_LABEL.get(k, k)} & {yn(r.get('h1'))} & {yn(r.get('h2'))} & {yn(r.get('h3'))} & "
                 f"{fmt(r.get('n_entries'))} & {fmt(r.get('n_at_risk'))} \\\\")
    b += [r"\bottomrule", r"\end{tabular}"]
    write_table(cfg, "tab_robustness", "\n".join(b) + "\n")
    # full results (appendix)
    b = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Check & VR (MSR) & H1(a) $p$ & $\Delta$LS HMM$-$GMM & $p$ & $\Delta$BS logit & $\Delta$BS XGB \\",
         r"\midrule"]
    for k, r in rob["rows"].items():
        t = r.get("h3_tests", {})
        lg = t.get("logit", {})
        xg = t.get("xgb", {})
        b.append(f"{ROB_LABEL.get(k, k)} & {fmt(r.get('h1b_vr'), 2)} & {fp(r.get('h1a_p'))} & {fmt(r.get('h2_ls_diff'), 4)} & "
                 f"{fp(r.get('h2_ls_p'))} & {fmt(lg.get('mean'), 5)} ({fp(lg.get('p_holm'))}) & "
                 f"{fmt(xg.get('mean'), 5)} ({fp(xg.get('p_holm'))}) \\\\")
    b += [r"\bottomrule", r"\end{tabular}"]
    write_table(cfg, "tab_robustness_full", "\n".join(b) + "\n")
    notes = [f"{ROB_LABEL.get(k, k)}: {r['note']}" for k, r in rob["rows"].items() if r.get("note")]
    return notes


# ============================================================================ numbers.tex
def numbers(cfg, dv, desc, s1, lr, s2, rob, params):
    N = {}
    N["NDays"] = desc["n_days"]
    N["SampleStart"] = desc["sample"][0]
    N["SampleEnd"] = desc["sample"][1]
    N["NiftyRows"] = dv["rows"]["nifty"]
    N["VixRows"] = dv["rows"]["vix"]
    N["DownloadDate"] = dv["download_date"]
    N["DownloadDateNifty"] = dv.get("download_dates", {}).get("nifty", dv["download_date"])
    N["DownloadDateVix"] = dv.get("download_dates", {}).get("vix", dv["download_date"])
    N["NYahooMatched"] = f"{dv['yahoo_crosscheck']['matched_days']:,}"
    N["NYahooMissing"] = dv["yahoo_crosscheck"]["nse_days_missing_in_yahoo"]
    N["MinBinCount"] = cfg["reporting"]["min_bin_count"]
    N["NiftySource"] = dv["sources"]["nifty"].split(" (")[0]
    N["VixSource"] = dv["sources"]["vix"].split(" (")[0]
    N["NYahooDiff"] = len(dv["yahoo_crosscheck"]["days_differing_gt_tol"])
    N["NLargeMoves"] = len(dv["large_moves"])
    N["NSpecialSessions"] = len(dv["special_sessions"])
    N["NVixGap"] = len(desc["vix_gap_days"])
    N["RetKurt"] = fmt(desc["r"]["kurt"], 2)
    N["RetSkew"] = fmt(desc["r"]["skew"], 2)
    N["K"] = s1["K"]
    kc = params["K_choice"]["candidates"]
    N["BICKTwo"] = fmt(kc["2"]["bic"], 1)
    N["BICKThree"] = fmt(kc["3"]["bic"], 1)
    N["KThreePasses"] = "met" if kc["3"]["passes"] else "not met"
    N["NBlocks"] = len(params["blocks"])
    N["NTestDays"] = s1["n_test_days"]
    N["HOneLR"] = fmt(lr["lr"], 2)
    N["HOneLRp"] = prel(lr["p"])
    N["HOneLRB"] = lr["B"]
    N["HOneLRFailed"] = lr["failed_fits"]
    N["HOneVR"] = fmt(s1["h1b"]["vr"], 2)
    N["HOneVRlo"] = fmt(s1["h1b"]["ci"][0], 2)
    N["HOneVRhi"] = fmt(s1["h1b"]["ci"][1], 2)
    N["HOneVerdict"] = verdict(s1["h1_supported"])
    mg = s1["msr_vs_garch"]
    N["MSRGarchDiff"] = fmt(mg["mean"], 4)
    N["MSRGarchp"] = prel(mg["p"])
    N["MSRGarchlo"] = fmt(mg["ci"][0], 4)
    N["MSRGarchhi"] = fmt(mg["ci"][1], 4)
    N["GarchBetter"] = "better" if mg["garch_better"] else "worse"
    # wording follows the sign and significance of the result, so the text cannot contradict it
    N["MSRGarchWinner"] = "GARCH(1,1)-$t$" if mg["garch_better"] else "MSR"
    N["MSRGarchLoser"] = "MSR" if mg["garch_better"] else "GARCH(1,1)-$t$"
    N["MSRGarchSig"] = "significant" if mg["p"] < cfg["alpha"] else "not significant"
    N["HOneNHigh"] = s1["h1b"]["n_high"]
    N["HOneNLow"] = s1["h1b"]["n_low"]
    h2 = s1["h2"]
    N["HTwoLS"] = fmt(h2["ls_diff"]["mean"], 4)
    N["HTwoLSlo"] = fmt(h2["ls_diff"]["ci"][0], 4)
    N["HTwoLShi"] = fmt(h2["ls_diff"]["ci"][1], 4)
    N["HTwoLSp"] = prel(h2["ls_diff"]["p"])
    N["HTwoShortHMM"] = fmt(h2["short_spells_per_year"]["hmm_r"], 1)
    N["HTwoShortGMM"] = fmt(h2["short_spells_per_year"]["gmm_r"], 1)
    N["HTwoShortKM"] = fmt(h2["short_spells_per_year"]["km_r"], 1)
    N["HTwoVerdict"] = verdict(h2["supported"])
    N["HThreeVerdict"] = verdict(s2["h3"]["supported"])
    for lrn, nm in [("logit", "Logit"), ("xgb", "XGB")]:
        t = s2["h3"]["tests"][lrn]
        N[f"HThree{nm}Diff"] = fmt(t["mean"], 5)
        N[f"HThree{nm}lo"] = fmt(t["ci"][0], 5)
        N[f"HThree{nm}hi"] = fmt(t["ci"][1], 5)
        N[f"HThree{nm}p"] = prel(t["p"])
        N[f"HThree{nm}pHolm"] = prel(t["p_holm"])
    N["HThreeLags"] = s2["h3"]["lags"]
    N["NEntries"] = s2["n_entries"]
    N["NAtRisk"] = s2["n_at_risk"]
    N["NEvents"] = s2["n_events"]
    N["EventRate"] = fmt(s2["event_rate"], 3)
    N["NFallback"] = s2["fallback"]["n_blocks_fallback"]
    N["NVixDroppedTest"] = s2["fallback"]["vix_dropped_test_days"]
    for m in ["hmm_implied", "logit_F0", "logit_F1", "xgb_F0", "xgb_F1", "logit_rv", "base"]:
        d = s2["models"][m]
        k = macro_name(m)
        N[f"PRAUC{k}"] = fmt(d["pr_auc"])
        N[f"Brier{k}"] = fmt(d["brier"], 4)
        N[f"BSS{k}"] = fmt(d["bss"])
        N[f"FAR{k}"] = fmt(d["false_alarm_rate"], 2)
        N[f"Lead{k}"] = fmt(d["mean_lead"], 1)
        N[f"Warned{k}"] = d["warned_entries"]
    gs = gain_share(s2, cfg).sort_values(ascending=False)
    N["TopGainFeature"] = FEAT_LABEL[gs.index[0]]
    N["TopGainShare"] = fmt(gs.iloc[0], 2)
    N["SecondGainFeature"] = FEAT_LABEL[gs.index[1]]
    N["SecondGainShare"] = fmt(gs.iloc[1], 2)
    dd = s1["detection_delay"]
    N["NRefEpisodes"] = dd["n_episodes"]
    N["RefHalfWindow"] = cfg["reference"]["centred_rv_window"] // 2
    for m in ["msr", "hmm", "gmm", "km"]:
        N[f"Delay{macro_name(m)}"] = fmt(dd[m]["median_delay"], 1)
        N[f"Missed{macro_name(m)}"] = dd[m]["missed"]
        N[f"ARI{macro_name(m)}"] = fmt(s1["stability_ari"][m]["mean"], 2)
    fl = s1["fit_log"]
    N["NDegenerate"] = sum(len(v["degenerate_blocks"]) for v in fl.values())
    N["NFailedStarts"] = sum(v["failed_starts"] for v in fl.values())
    N["NNotConverged"] = sum(v["not_converged_starts"] for v in fl.values())
    rr = rob["rows"]
    for key in ("h1", "h2", "h3"):
        held = [k for k, r in rr.items() if r.get(key) is not None]
        same = [k for k in held if r_eq(rr[k].get(key), rob["primary"][key])]
        N[f"Rob{key.upper()}Same"] = len(same)
        N[f"Rob{key.upper()}Total"] = len(held)
        diff = [ROB_LABEL.get(k, k) for k in held if k not in same]
        N[f"Rob{key.upper()}Diff"] = join_list([d[0].lower() + d[1:] if not d.startswith("Student") else d for d in diff])
        N[f"Rob{key.upper()}NDiff"] = len(diff)
    lines = ["% generated by src/reporting.py; do not edit"]
    for k, v in N.items():
        name = macro_name(k)
        val = str(v).replace("%", r"\%").replace("&", r"\&")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    cfg_path(cfg, "numbers").write_text("\n".join(lines) + "\n", encoding="utf-8")


def r_eq(a, b):
    return bool(a) == bool(b)


def join_list(items: list) -> str:
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ============================================================================ entry point
def run(cfg: dict, force: bool = False) -> None:
    from src import identification as I

    set_style()
    feat = load_features(cfg)
    dv, desc = jload(cfg, "data_validation.json"), jload(cfg, "descriptive.json")
    s1, lr, params = jload(cfg, "stage1_summary.json"), jload(cfg, "h1_lr_bootstrap.json"), jload(cfg, "stage1_params.json")
    s2, rob = jload(cfg, "stage2_summary.json"), jload(cfg, "robustness.json")
    K = s1["K"]
    daily = pd.read_parquet(cfg_path(cfg, "results") / "stage1_daily.parquet")
    blocks = {n: {"frame": g.reset_index(drop=True)} for n, g in daily.groupby("block", sort=False)}
    oos = I.oos_panel(blocks, feat)
    pred = pd.read_parquet(cfg_path(cfg, "results") / "stage2_predictions.parquet")
    entries = [e for b in s2["meta"].values() for e in b["entries"]]

    fig_data(feat, cfg)
    fig_regimes(oos, feat, cfg, K)
    fig_strips(oos, cfg, K)
    fig_dist(oos, cfg, K)
    fig_logscore(oos, cfg)
    fig_entryprob(pred, entries, cfg)
    fig_pr_rel(pred, s2, cfg)
    fig_transitions(s1, cfg, K)
    fig_importance(s2, cfg)
    fig_paths(params, cfg, K)
    tab_descriptive(desc, cfg)
    tab_regimes(s1, cfg, K)
    tab_hypotheses(s1, lr, cfg)
    tab_forecast(s2, cfg)
    tab_robustness(rob, s2, cfg)
    numbers(cfg, dv, desc, s1, lr, s2, rob, params)
    print("report: figures, tables and numbers.tex written")
