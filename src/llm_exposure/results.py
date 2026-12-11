"""Paper outputs: LaTeX tables, PDF figures and paper/tables/macros.tex.

Every number in the paper comes from here; none is typed by hand. The specifications
follow the analysis choices listed in README.md: the event study is the headline (M11),
the pooled DiD is a summary shown next to placebo dates, median earnings is the main
earnings outcome (M10), and the triple difference is the main age test (M7).

`compute()` fits every model and returns plain numbers and tables. The `write_*` functions
only format. results.json keeps every number in one machine-readable file.
"""

import json
import math
import re
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pyfixest as pf

matplotlib.use("Agg")  # files only; never open a window
import matplotlib.pyplot as plt  # noqa: E402

from llm_exposure import config as C  # noqa: E402
from llm_exposure import models as M  # noqa: E402
from llm_exposure.panel import to_quarterly, weighted_median  # noqa: E402

# Outcomes in the order the paper reports them. "pp" outcomes are rates (no log).
OUTCOMES = {
    "log_emp": ("Log employment", "log"),
    "unemp_rate": ("Unemployment rate", "pp"),
    "log_median_wkearn": ("Log median weekly earnings", "log"),
    "log_wkearn": ("Log mean weekly earnings (capped)", "log"),
}
SHORT = {
    "log_emp": "Employment",
    "unemp_rate": "Unemployment",
    "log_median_wkearn": "Median earnings",
    "log_wkearn": "Mean earnings",
}
PLACEBOS = {  # fake release -> end of data window (decision P5)
    "2018-12-01": "2020-03-01",
    "2019-12-01": C.POST_START,
    "2020-12-01": C.POST_START,
    "2021-12-01": C.POST_START,
}
DDD_PERIODS = {  # event-quarter ranges for the triple-difference period averages
    "2015 to Nov 2016": (-32, -25),
    "Dec 2016 to Feb 2020": (-24, -12),
    "Dec 2020 to Aug 2022": (-8, -2),
    "First three post years": (0, 11),
    "Last four quarters": (12, 15),
}
RESULTS_JSON = C.DERIVED / "results.json"
# Quarters in the joint pre-trend test (decision P9): every pre-release quarter outside the
# COVID window and except the reference quarter, i.e. Dec 2014-Feb 2020 and Jun-Aug 2022.
PRETEST_Q = [*range(-32, -11), -3, -2]


# ---------------------------------------------------------------- small helpers (tested)


def exposure_quartiles(panel: pd.DataFrame) -> dict:
    """25th/50th/75th percentile of exposure across 2019 *workers* (employment-weighted)."""
    base = panel[panel["date"].dt.year == 2019]
    o = base.groupby(["OCC2010", C.EXPOSURE_MAIN])["emp"].mean().reset_index()
    o = o.sort_values(C.EXPOSURE_MAIN)
    cum = o["emp"].cumsum() / o["emp"].sum()
    q = {
        k: float(o.loc[cum >= x, C.EXPOSURE_MAIN].iloc[0])
        for k, x in [("q25", 0.25), ("q50", 0.5), ("q75", 0.75)]
    }
    q["spread"] = q["q75"] - q["q25"]
    return q


def typical_effect(b: float, spread: float, kind: str) -> float:
    """Effect for a 75th vs 25th percentile occupation: percent (log outcomes) or points."""
    return 100 * b * spread if kind == "pp" else 100 * (math.exp(b * spread) - 1)


def es_table(fit) -> pd.DataFrame:
    """Event-study coefficients by quarter, adding the omitted reference quarter (-1) at 0."""
    t = fit.tidy()
    # Keep the treatment terms only; control terms (rel_month::..., tele_young) are dropped.
    t = t[t.index.str.startswith("rel_q::") & ~t.index.str.endswith(":tele_young")]
    q = t.index.str.extract(r"rel_q::(-?\d+)", expand=False).astype(int)
    out = pd.DataFrame(
        {"q": q.values, "b": t["Estimate"].values, "lo": t["2.5%"].values, "hi": t["97.5%"].values}
    )
    out = pd.concat([out, pd.DataFrame({"q": [-1], "b": [0.0], "lo": [0.0], "hi": [0.0]})])
    return out.sort_values("q").reset_index(drop=True)


def post_bounds(es: pd.DataFrame, spread: float, kind: str) -> tuple[float, float]:
    """Most extreme 95% bounds across post-release quarters, as a typical-occupation effect."""
    post = es[es["q"] >= 0]
    return (
        typical_effect(post["lo"].min(), spread, kind),
        typical_effect(post["hi"].max(), spread, kind),
    )


def period_mean(es: pd.DataFrame, lo: int, hi: int) -> float:
    return float(es.loc[es["q"].between(lo, hi), "b"].mean())


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def tex_num(x: float, d: int = 3, sign: bool = False) -> str:
    """Number for LaTeX text or tables, with a real minus sign."""
    s = f"{abs(x):,.{d}f}"
    if x < 0 and float(s.replace(",", "")) != 0:
        return "$-$" + s
    return ("+" if sign and x > 0 else "") + s


def fit_cell(f, name: str = "treat_post") -> dict:
    return {
        "b": float(f.coef()[name]),
        "se": float(f.se()[name]),
        "p": float(f.pvalue()[name]),
        "n": int(f._N),
        "g": int(f._G[0]),
    }


class Macros:
    """Collects \\newcommand definitions. Names must be letters only (LaTeX rule)."""

    def __init__(self):
        self.lines: list[str] = []
        self.names: set[str] = set()

    def add(self, name: str, value: str) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"Macro name must be letters only: {name}")
        if name in self.names:
            raise ValueError(f"Duplicate macro: {name}")
        self.names.add(name)
        self.lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def text(self) -> str:
        head = "% Generated by scripts/04_results.py (llm_exposure.results). Do not edit.\n"
        return head + "\n".join(self.lines) + "\n"


# ---------------------------------------------------------------- models


def _unweighted(p, y):
    d = M.add_weights(p).dropna(subset=[y])  # same sample as baseline; weights not used
    d["treat_post"] = d[C.EXPOSURE_MAIN] * d["post"]
    return pf.feols(f"{y} ~ treat_post | OCC2010 + date", data=d, vcov={"CRV1": "OCC2010"})


def by_cluster(fit, name: str) -> dict:
    """The same estimate with standard errors clustered at each level in C.CLUSTER_LEVELS.

    Only the covariance matrix is recomputed; the coefficient does not change. The fit is
    reset to occupation clusters afterwards so later use of it is unaffected.
    """
    out = {}
    for level in C.CLUSTER_LEVELS:
        fit.vcov({"CRV1": level})
        out[level] = fit_cell(fit, name)
    fit.vcov({"CRV1": "OCC2010"})
    return out


def pretest_by_cluster(fit, var: str) -> dict:
    out = {}
    for level in C.CLUSTER_LEVELS:
        fit.vcov({"CRV1": level})
        t = M.joint_pretest(fit, PRETEST_Q, var)
        # NaN (not computable) is stored as None so results.json stays valid JSON.
        out[level] = {
            k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in t.items()
        }
    fit.vcov({"CRV1": "OCC2010"})
    return out


def _placebo(panel, y, fake, end):
    d = panel[panel["date"] < pd.Timestamp(end)].copy()
    d["post"] = (d["date"] >= pd.Timestamp(fake)).astype(int)
    return M.did(d, y, weight_year=min(2019, pd.Timestamp(fake).year - 1))


def earnings_diagnostics(cps: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """Share of earners at the cap by year and group, top values in 2023, 2019 medians."""
    ok = (
        cps["EMPSTAT"].isin(C.EMPLOYED)
        & cps["EARNWT"].gt(0)
        & cps["EARNWEEK2"].between(0.01, C.EARNWEEK_NIU - 0.01)
    )
    e = cps[ok].merge(panel[["OCC2010", "high_expo"]].drop_duplicates(), on="OCC2010")
    e["at_cap"] = (e["EARNWEEK2"] >= C.EARN_TOPCODE - 0.005).astype(float)
    e["w_cap"] = e["EARNWT"] * e["at_cap"]
    g = e.groupby(["YEAR", "high_expo"])[["w_cap", "EARNWT"]].sum()
    share = (100 * g["w_cap"] / g["EARNWT"]).unstack()
    top = e.groupby(["YEAR", "MONTH"])["EARNWEEK2"].max()
    e19 = e[e["YEAR"] == 2019].copy()
    med = weighted_median(e19, ["high_expo"], "EARNWEEK2", "EARNWT")
    med_all = weighted_median(e19.assign(k=1), ["k"], "EARNWEEK2", "EARNWT").iloc[0]
    return {
        "cap_share": {int(y): {"hi": float(r[1]), "lo": float(r[0])} for y, r in share.iterrows()},
        "top_mar23": float(top.loc[(2023, 3)]),
        "top_apr23": float(top.loc[(2023, 4)]),
        "top_may23": float(top.loc[(2023, 5)]),
        "median2019": {"hi": float(med.loc[1]), "lo": float(med.loc[0]), "all": float(med_all)},
    }


def compute(
    panel: pd.DataFrame, panel_age: pd.DataFrame, expo: pd.DataFrame, cps: pd.DataFrame
) -> dict:
    res: dict = {}
    q = exposure_quartiles(panel)
    res["quart"] = q
    sp = q["spread"]

    # Sample description
    months = pd.date_range(panel["date"].min(), panel["date"].max(), freq="MS")
    u = cps["EMPSTAT"].isin(C.UNEMPLOYED)
    lf = cps["EMPSTAT"].isin(C.EMPLOYED + C.UNEMPLOYED)
    noocc = cps["OCC2010"].isin(C.OCC_DROP)
    never = cps["OCC2010"].isin(C.OCC_NEVER_WORKED)
    res["sample"] = {
        "n_occ": int(panel["OCC2010"].nunique()),
        "n_months": int(panel["date"].nunique()),
        "n_cells": int(len(panel)),
        "n_person_months": int(panel["n_obs"].sum()),
        "missing_months": [f"{m:%B %Y}" for m in sorted(set(months) - set(panel["date"]))],
        "first": f"{panel['date'].min():%B %Y}",
        "last": f"{panel['date'].max():%B %Y}",
        "n_scored": int(len(expo)),
        "n_imputed": int(expo["imputed"].sum()),
        "drop_lf_pct": float(
            100 * cps.loc[lf & noocc, "WTFINL"].sum() / cps.loc[lf, "WTFINL"].sum()
        ),
        # Never worked only (no military last job): the group the text describes
        "drop_unemp_pct": float(
            100 * cps.loc[u & never, "WTFINL"].sum() / cps.loc[u, "WTFINL"].sum()
        ),
        "median_cell_n": float(panel["n_obs"].median()),
        "corr_gpt_human": float(expo[C.EXPOSURE_MAIN].corr(expo[C.EXPOSURE_ALT])),
    }

    # Summary statistics, 2019, by exposure group
    b19 = panel[panel["date"].dt.year == 2019]
    ag19 = panel_age[panel_age["date"].dt.year == 2019]
    summ = {}
    for key, m, ma in [
        ("hi", b19["high_expo"] == 1, ag19["high_expo"] == 1),
        ("lo", b19["high_expo"] == 0, ag19["high_expo"] == 0),
        ("all", b19["high_expo"] >= 0, ag19["high_expo"] >= 0),
    ]:
        d = b19[m]
        emp = d["emp"].astype(float)
        young = ag19[ma & (ag19["age_group"].astype(str) == "22-25")]["emp"].astype(float).sum()
        summ[key] = {
            "n_occ": int(d["OCC2010"].nunique()),
            "workers_m": float(emp.sum() / d["date"].nunique() / 1e6),
            "expo": float(np.average(d[C.EXPOSURE_MAIN], weights=emp)),
            "unemp": float(100 * (d["unemp_rate"].astype(float) * d["lf"]).sum() / d["lf"].sum()),
            "young_pct": float(100 * young / ag19[ma]["emp"].astype(float).sum()),
        }
    res["summary"] = summ
    res["earn"] = earnings_diagnostics(cps, panel)

    # Raw employment index (top quartile vs rest), 2015 = 100
    agg = panel.groupby(["date", "high_expo"])["emp"].sum().astype(float).unstack()
    idx = 100 * agg / agg[agg.index.year == 2015].mean()
    res["raw"] = [[f"{d:%Y-%m}", float(r[1]), float(r[0])] for d, r in idx.iterrows()]
    res["raw_points"] = {
        k: {"hi": float(idx.loc[pd.Timestamp(v), 1]), "lo": float(idx.loc[pd.Timestamp(v), 0])}
        for k, v in [("dec19", "2019-12-01"), ("nov22", "2022-11-01"), ("last", idx.index.max())]
    }
    drop = 100 * (agg.loc["2020-04-01"] / agg.loc["2020-02-01"] - 1)
    res["covid_drop"] = {"hi": float(drop[1]), "lo": float(drop[0])}
    gap = np.log(agg[1]) - np.log(agg[0])
    res["gap_change_post"] = float(gap.iloc[-1] - gap.loc["2022-11-01"])

    # Pooled DiD (summary only) and event studies (headline)
    res["did"] = {y: fit_cell(M.did(panel, y)) for y in OUTCOMES}
    es_fits = {y: M.event_study(panel, y) for y in [*OUTCOMES, "log_wkearn_uncapped"]}
    es = {y: es_table(f) for y, f in es_fits.items()}
    res["pretest"] = {y: M.joint_pretest(es_fits[y], PRETEST_Q, C.EXPOSURE_MAIN) for y in OUTCOMES}
    # Broader clusters (decision P10): same estimates, standard errors by SOC group
    res["clusters"] = {"did": {y: by_cluster(M.did(panel, y), "treat_post") for y in OUTCOMES}}
    res["clusters"]["pretest"] = {
        y: pretest_by_cluster(es_fits[y], C.EXPOSURE_MAIN) for y in OUTCOMES
    }
    # Same event study with remote-work x month controls (decision P7)
    res["es_remote"] = {}
    for y, (_, kind) in OUTCOMES.items():
        f = M.event_study(panel, y, remote=True)
        t = es_table(f)
        lo, hi = post_bounds(t, sp, kind)
        res["es_remote"][y] = {
            "pre": period_mean(t, -32, -12),
            "post": period_mean(t, 0, 15),
            "lo": lo,
            "hi": hi,
            "pretest": M.joint_pretest(f, PRETEST_Q, C.EXPOSURE_MAIN),
            "table": t.round(5).values.tolist(),
        }
    res["es"] = {y: t.round(5).values.tolist() for y, t in es.items()}
    res["es_summary"] = {}
    for y, (_, kind) in OUTCOMES.items():
        lo, hi = post_bounds(es[y], sp, kind)
        res["es_summary"][y] = {
            "pre": period_mean(es[y], -32, -12),
            "covid": period_mean(es[y], -11, -4),
            "late_pre": period_mean(es[y], -3, -2),
            "post": period_mean(es[y], 0, 15),
            "lo": lo,
            "hi": hi,
        }

    # Placebo release dates
    res["placebo"] = {
        f: {y: fit_cell(_placebo(panel, y, f, end)) for y in OUTCOMES}
        for f, end in PLACEBOS.items()
    }

    # Robustness of the pooled DiD
    no_covid = panel[~M.in_covid(panel)]
    specs = {
        "Baseline": lambda y: M.did(panel, y),
        "Human-rated exposure": lambda y: M.did(panel, y, exposure=C.EXPOSURE_ALT),
        "Drop imputed occupations": lambda y: M.did(panel[panel["imputed"] == 0], y),
        "Top-quartile indicator": lambda y: M.did(panel, y, exposure="high_expo"),
        "Unweighted": lambda y: _unweighted(panel, y),
        "Drop COVID window": lambda y: M.did(no_covid, y),
        "Occupation trends, drop COVID": lambda y: M.did(
            M.detrend(panel, y)[lambda d: ~M.in_covid(d)], y
        ),
        "Remote work $\\times$ month controls": lambda y: M.did(panel, y, remote=True),
        "Drop tech and finance occupations": lambda y: M.did(panel[panel["tech_fin"] == 0], y),
    }
    res["robust"] = {s: {y: fit_cell(fn(y)) for y in OUTCOMES} for s, fn in specs.items()}
    same = panel.dropna(subset=["log_wkearn_real"])
    res["real_vs_nominal"] = {
        "nominal": fit_cell(M.did(same, "log_wkearn")),
        "real": fit_cell(M.did(same, "log_wkearn_real")),
    }

    # Ages: quarterly cells, per-age DiD (description) and triple difference (main)
    qa = to_quarterly(panel_age, ["OCC2010", "age_group"])
    traits = panel[["OCC2010", C.TELEWORK, "tech_fin", *C.SOC_GROUPS]].drop_duplicates("OCC2010")
    qa = qa.merge(traits, on="OCC2010", how="left", validate="many_to_one")
    y = qa[qa["age_group"].astype(str) == "22-25"]
    m_young = panel_age[panel_age["age_group"].astype(str) == "22-25"]
    res["cells"] = {
        "young_q_median": float(y["n_obs"].median()),
        "young_m_under10": float(100 * (m_young["n_obs"] < 10).mean()),
    }
    res["by_age"] = {
        g: {
            v: fit_cell(M.did(qa[qa["age_group"].astype(str) == g], v))
            for v in ["log_emp", "unemp_rate"]
        }
        for g in C.AGE_LABELS
    }
    res["ddd"] = {v: fit_cell(M.triple_diff(qa, v), "triple") for v in ["log_emp", "unemp_rate"]}
    res["ddd_checks"] = {
        "short": fit_cell(M.triple_diff(qa, min_rel_q=-8), "triple"),
        "nocovid": fit_cell(M.triple_diff(qa[~M.in_covid(qa)]), "triple"),
        "placebo": fit_cell(
            M.triple_diff(qa[qa["date"] < "2020-03-01"], fake_post="2018-12-01", weight_year=2017),
            "triple",
        ),
        "remote": fit_cell(M.triple_diff(qa, remote=True), "triple"),
        "notechfin": fit_cell(M.triple_diff(qa[qa["tech_fin"] == 0]), "triple"),
    }
    ddd_fit = M.triple_diff(qa, event=True)
    res["pretest"]["ddd"] = M.joint_pretest(ddd_fit, PRETEST_Q, "expo_young")
    res["clusters"]["ddd"] = {
        "log_emp": by_cluster(M.triple_diff(qa, "log_emp"), "triple"),
        "unemp_rate": by_cluster(M.triple_diff(qa, "unemp_rate"), "triple"),
        "remote": by_cluster(M.triple_diff(qa, remote=True), "triple"),
        "notechfin": by_cluster(M.triple_diff(qa[qa["tech_fin"] == 0]), "triple"),
    }
    res["clusters"]["pretest"]["ddd"] = pretest_by_cluster(ddd_fit, "expo_young")
    ddd_es = es_table(ddd_fit)
    ddd_ntf = es_table(M.triple_diff(qa[qa["tech_fin"] == 0], event=True))
    res["ddd_periods_notechfin"] = {
        k: period_mean(ddd_ntf, a, b) for k, (a, b) in DDD_PERIODS.items()
    }
    res["es"]["ddd"] = ddd_es.round(5).values.tolist()
    res["ddd_periods"] = {k: period_mean(ddd_es, a, b) for k, (a, b) in DDD_PERIODS.items()}

    # Remote work and tech/finance: how they line up with exposure (2019 workers)
    occ19 = b19.groupby("OCC2010")["emp"].mean().astype(float).rename("w").reset_index()
    occ19 = occ19.merge(expo[["OCC2010", C.EXPOSURE_MAIN, C.TELEWORK, "tech_fin"]], on="OCC2010")
    cw = np.cov(occ19[C.EXPOSURE_MAIN], occ19[C.TELEWORK], aweights=occ19["w"])
    res["traits"] = {
        "corr_tele": float(cw[0, 1] / np.sqrt(cw[0, 0] * cw[1, 1])),
        "n_tele_imputed": int(expo["tele_imputed"].sum()),
        "n_tech_fin": int(expo["tech_fin"].sum()),
        "tech_fin_emp_pct": float(
            100 * occ19.loc[occ19["tech_fin"] == 1, "w"].sum() / occ19["w"].sum()
        ),
    }

    # Exposure histogram (2019 workers) for the data figure
    w = b19.groupby(["OCC2010", C.EXPOSURE_MAIN])["emp"].mean().astype(float).reset_index()
    h, _ = np.histogram(w[C.EXPOSURE_MAIN], bins=20, range=(0, 1), weights=w["emp"] / 1e6)
    res["hist"] = h.round(3).tolist()
    big = w.merge(expo[["OCC2010", "title"]], on="OCC2010")
    big = big[big["emp"] > 200_000]
    ex = pd.concat([big.nlargest(6, C.EXPOSURE_MAIN), big.nsmallest(4, C.EXPOSURE_MAIN)])
    res["examples"] = [
        [r.title, float(r[C.EXPOSURE_MAIN]), float(r.emp / 1e6)] for _, r in ex.iterrows()
    ]
    return res


# ---------------------------------------------------------------- writers


def _cell(c: dict, d: int = 3) -> str:
    return f"{tex_num(c['b'], d)}{stars(c['p'])}"


def _table(path, cols: str, head: str, body: list[str], note: str) -> None:
    lines = [
        "% Generated by scripts/04_results.py. Do not edit.",
        "\\begin{tabular}{" + cols + "}",
        "\\toprule",
        head + " \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    if note:
        lines.append(
            "\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize "
            + note
            + "\\end{minipage}"
        )
    path.write_text("\n".join(lines) + "\n")


def write_tables(res: dict) -> None:
    tdir = C.TABLES
    tdir.mkdir(parents=True, exist_ok=True)
    sp = res["quart"]["spread"]
    star_note = "* $p<0.10$, ** $p<0.05$, *** $p<0.01$."

    s, e = res["summary"], res["earn"]["median2019"]
    rows = [
        ("Occupations", "n_occ", 0, ""),
        ("Workers (millions)", "workers_m", 1, ""),
        ("Mean exposure score", "expo", 2, ""),
        ("Unemployment rate (\\%)", "unemp", 1, ""),
        ("Workers aged 22--25 (\\%)", "young_pct", 1, ""),
    ]
    body = [
        f"{lab} & " + " & ".join(tex_num(s[g][k], d) for g in ["hi", "lo", "all"]) + " \\\\"
        for lab, k, d, _ in rows
    ]
    body.append(
        "Median weekly earnings (\\$) & "
        + " & ".join(tex_num(e[g], 0) for g in ["hi", "lo", "all"])
        + " \\\\"
    )
    cs = res["earn"]["cap_share"][2019]
    body.append(
        f"Earners at \\${C.EARN_TOPCODE:,.2f} cap (\\%) & {tex_num(cs['hi'], 1)} & "
        f"{tex_num(cs['lo'], 1)} & \\\\"
    )
    _table(
        tdir / "summary.tex",
        "lrrr",
        "& Top exposure quartile & Other 75\\% & All",
        body,
        "2019 averages over months. Quartiles hold a quarter of 2019 workers each. "
        "Earnings are nominal and come from the outgoing-rotation subsample.",
    )

    def did_block(cells: dict) -> list[str]:
        b = " & ".join(_cell(cells[y]) for y in OUTCOMES)
        se = " & ".join(f"({tex_num(cells[y]['se'])})" for y in OUTCOMES)
        return [f"Exposure $\\times$ Post & {b} \\\\", f" & {se} \\\\"]

    pooled = res["did"]
    typ = " & ".join(
        tex_num(typical_effect(pooled[y]["b"], sp, k), 2 if k == "pp" else 1, sign=True)
        + (" pp" if k == "pp" else "\\%")
        for y, (_, k) in OUTCOMES.items()
    )
    body = did_block(pooled) + [
        f"75th vs 25th percentile & {typ} \\\\",
        "Cells & " + " & ".join(f"{pooled[y]['n']:,}" for y in OUTCOMES) + " \\\\",
        "Occupations (clusters) & " + " & ".join(f"{pooled[y]['g']}" for y in OUTCOMES) + " \\\\",
    ]
    head = " & " + " & ".join(
        f"({i + 1}) {SHORT[y].replace(' earnings', ' earn.')}" for i, y in enumerate(OUTCOMES)
    )
    _table(
        tdir / "did_main.tex",
        "lrrrr",
        head,
        body,
        "Pooled DiD with occupation and month fixed effects, weighted by 2019 employment. "
        "Standard errors clustered by occupation in parentheses. Unemployment is on a 0--1 "
        "scale; its 75th vs 25th row is in percentage points. Post = December 2022 on. "
        + star_note,
    )

    ess, esr, pt = res["es_summary"], res["es_remote"], res["pretest"]

    def bounds(src: dict, k: str) -> str:
        return " & ".join(
            tex_num(src[y][k], 2 if kind == "pp" else 1, sign=True)
            + (" pp" if kind == "pp" else "\\%")
            for y, (_, kind) in OUTCOMES.items()
        )

    def pval(x: float) -> str:
        return "$<$0.001" if x < 0.001 else tex_num(x, 3)

    body = ["\\multicolumn{5}{l}{\\textit{A. Main specification}} \\\\"]
    for lab, k in [
        ("Mean, 2015 to Feb 2020", "pre"),
        ("Mean, COVID window", "covid"),
        ("Mean, Mar to Aug 2022", "late_pre"),
        ("Mean, post-release", "post"),
    ]:
        body.append(lab + " & " + " & ".join(tex_num(ess[y][k], 3) for y in OUTCOMES) + " \\\\")
    body.append(
        "Pre-period joint test, $p$ & " + " & ".join(pval(pt[y]["p"]) for y in OUTCOMES) + " \\\\"
    )
    body.append("Lowest post-release bound & " + bounds(ess, "lo") + " \\\\")
    body.append("Highest post-release bound & " + bounds(ess, "hi") + " \\\\")
    body += [
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{B. With remote work $\\times$ month controls}} \\\\",
    ]
    for lab, k in [("Mean, 2015 to Feb 2020", "pre"), ("Mean, post-release", "post")]:
        body.append(lab + " & " + " & ".join(tex_num(esr[y][k], 3) for y in OUTCOMES) + " \\\\")
    body.append(
        "Pre-period joint test, $p$ & "
        + " & ".join(pval(esr[y]["pretest"]["p"]) for y in OUTCOMES)
        + " \\\\"
    )
    body.append("Lowest post-release bound & " + bounds(esr, "lo") + " \\\\")
    body.append("Highest post-release bound & " + bounds(esr, "hi") + " \\\\")
    _table(
        tdir / "event_summary.tex",
        "lrrrr",
        " & " + " & ".join(SHORT[y] for y in OUTCOMES),
        body,
        "Means: averages of the quarterly event-study coefficients (per unit of exposure) "
        "relative to Sep--Nov 2022, with the unemployment rate on a 0 to 1 scale. Joint test: "
        f"F-test that all {len(PRETEST_Q)} pre-release quarters outside the COVID window "
        f"are zero: the Wald statistic (clustered covariance) divided by {len(PRETEST_Q)}, "
        f"compared with F({len(PRETEST_Q)}, clusters $-$ 1). "
        "Bounds: the lowest and highest pointwise 95\\% confidence bound over all "
        "post-release quarters, scaled to a 75th vs 25th percentile occupation (percent; "
        "percentage points for unemployment). Panel B adds "
        "the Dingel--Neiman work-from-home share interacted with month dummies.",
    )

    pl = res["placebo"]
    body = []
    for f in PLACEBOS:
        lab = f"Fake release {pd.Timestamp(f):%b %Y}"
        body.append(lab + " & " + " & ".join(_cell(pl[f][y]) for y in OUTCOMES) + " \\\\")
        body.append(" & " + " & ".join(f"({tex_num(pl[f][y]['se'])})" for y in OUTCOMES) + " \\\\")
    body.append("\\midrule")
    body.append(
        "Actual release (Nov 2022) & " + " & ".join(_cell(pooled[y]) for y in OUTCOMES) + " \\\\"
    )
    body.append(" & " + " & ".join(f"({tex_num(pooled[y]['se'])})" for y in OUTCOMES) + " \\\\")
    _table(
        tdir / "placebo.tex",
        "lrrrr",
        " & " + " & ".join(SHORT[y] for y in OUTCOMES),
        body,
        "Pooled DiD with fake release dates, using only months before the actual release. "
        "The Dec 2018 placebo uses data through Feb 2020 (no COVID months). Weights come "
        "from the year before each fake date, but never later than 2019, so the Dec 2021 "
        "placebo also uses 2019 weights. " + star_note,
    )

    rob = res["robust"]
    body = []
    for s_ in rob:
        body.append(s_ + " & " + " & ".join(_cell(rob[s_][y]) for y in OUTCOMES) + " \\\\")
        body.append(
            " & " + " & ".join(f"({tex_num(rob[s_][y]['se'])})" for y in OUTCOMES) + " \\\\"
        )
    _table(
        tdir / "robustness.tex",
        "lrrrr",
        " & " + " & ".join(SHORT[y] for y in OUTCOMES),
        body,
        "Pooled DiD under alternative choices. The occupation-trends row removes each "
        "occupation's linear trend fit on pre-release, non-COVID months; its standard "
        "errors ignore that the trends were estimated. The remote-work row adds the "
        "Dingel--Neiman work-from-home share interacted with month dummies. The tech and "
        "finance row drops occupations linked to SOC 2010 group 15 (computer and "
        "mathematical) or 13-2 (financial specialists). " + star_note,
    )

    write_cluster_table(res, star_note)

    age, dd_, chk = res["by_age"], res["ddd"], res["ddd_checks"]
    body = ["\\multicolumn{3}{l}{\\textit{A. Separate DiD by age group}} \\\\"]
    for g in C.AGE_LABELS:
        body.append(
            f"Ages {g.replace('-', '--')} & {_cell(age[g]['log_emp'])} "
            f"({tex_num(age[g]['log_emp']['se'])}) & {_cell(age[g]['unemp_rate'])} "
            f"({tex_num(age[g]['unemp_rate']['se'])}) \\\\"
        )
    body += [
        "\\midrule",
        "\\multicolumn{3}{l}{\\textit{B. Triple difference: ages 22--25 vs 26--64}} \\\\",
        f"All quarters & {_cell(dd_['log_emp'])} ({tex_num(dd_['log_emp']['se'])}) & "
        f"{_cell(dd_['unemp_rate'])} ({tex_num(dd_['unemp_rate']['se'])}) \\\\",
    ]
    for lab, k in [
        ("From Dec 2020 only", "short"),
        ("Drop COVID window", "nocovid"),
        ("Placebo: fake release Dec 2018", "placebo"),
        ("Remote work $\\times$ young $\\times$ quarter controls", "remote"),
        ("Drop tech and finance occupations", "notechfin"),
    ]:
        body.append(f"{lab} & {_cell(chk[k])} ({tex_num(chk[k]['se'])}) & \\\\")
    _table(
        tdir / "age.tex",
        "lrr",
        " & Log employment & Unemployment rate",
        body,
        "Quarterly occupation $\\times$ age cells. Panel A runs the pooled DiD for each age "
        "group. Panel B compares 22--25-year-olds with 26--64-year-olds in the same "
        "occupation and quarter, with occupation $\\times$ age, age $\\times$ quarter and "
        "occupation $\\times$ quarter fixed effects. Standard errors clustered by occupation "
        "in parentheses. " + star_note,
    )


def _p_text(p: float | None) -> str:
    """p-value for a table cell; None (test not computable) prints as a dash."""
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else tex_num(p, 3)


def write_cluster_table(res: dict, star_note: str) -> None:
    """Same estimates, standard errors clustered at three levels (decision P10)."""
    cl, levels = res["clusters"], list(C.CLUSTER_LEVELS)

    def row(label: str, cells: dict) -> str:
        b = cells["OCC2010"]["b"]
        ses = [f"({tex_num(cells[k]['se'])}){stars(cells[k]['p'])}" for k in levels]
        return f"{label} & {tex_num(b)} & " + " & ".join(ses) + " \\\\"

    body = ["\\multicolumn{5}{l}{\\textit{A. Pooled DiD}} \\\\"]
    body += [row(SHORT[y], cl["did"][y]) for y in OUTCOMES]
    body += ["\\midrule", "\\multicolumn{5}{l}{\\textit{B. Triple difference, ages 22--25}} \\\\"]
    for lab, k in [
        ("Employment", "log_emp"),
        ("Unemployment", "unemp_rate"),
        ("Employment, remote-work controls", "remote"),
        ("Employment, drop tech and finance", "notechfin"),
    ]:
        body.append(row(lab, cl["ddd"][k]))
    body += [
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{C. Joint pre-trend test, p-value}} \\\\",
    ]
    pt = cl["pretest"]
    for lab, k in [*((SHORT[y], y) for y in OUTCOMES), ("Triple difference", "ddd")]:
        body.append(f"{lab} & & " + " & ".join(_p_text(pt[k][lv]["p"]) for lv in levels) + " \\\\")
    g = cl["did"]["log_emp"]
    body += [
        "\\midrule",
        "Clusters & & " + " & ".join(str(g[lv]["g"]) for lv in levels) + " \\\\",
    ]
    _table(
        C.TABLES / "clusters.tex",
        "lrrrr",
        " & Estimate & " + " & ".join(C.CLUSTER_LEVELS.values()),
        body,
        "Each row is one estimate; the columns recompute its standard error with clusters "
        "at three levels: occupation (the main specification), SOC 2010 minor group and SOC "
        "2010 major group. Stars use the p-value under that column's clustering. Panel C "
        f"tests the {pt['ddd']['OCC2010']['df']} pre-release quarters of the event studies; "
        "with fewer major groups than coefficients the clustered covariance matrix cannot "
        "be inverted, so that test is not computable (--). Cluster counts are for the "
        "pooled employment DiD (the triple difference has "
        f"{cl['ddd']['log_emp']['OCC2010']['g']} occupations); dropping tech and finance "
        "occupations leaves "
        f"{cl['ddd']['notechfin']['soc_minor']['g']} minor and "
        f"{cl['ddd']['notechfin']['soc_major']['g']} major groups. " + star_note,
    )


def write_macros(res: dict) -> None:
    m = Macros()
    q, s, sp = res["quart"], res["sample"], res["quart"]["spread"]
    m.add("qTwentyFive", tex_num(q["q25"], 2))
    m.add("qSeventyFive", tex_num(q["q75"], 2))
    m.add("qSpread", tex_num(sp, 2))
    m.add("nOcc", f"{s['n_occ']:,}")
    m.add("nMonths", str(s["n_months"]))
    m.add("nCells", f"{s['n_cells']:,}")
    m.add("nPersonMonths", f"{s['n_person_months'] / 1e6:.1f}")
    m.add("firstMonth", s["first"])
    m.add("lastMonth", s["last"])
    m.add("missingMonth", ", ".join(s["missing_months"]))
    m.add("nScored", str(s["n_scored"]))
    m.add("nImputed", str(s["n_imputed"]))
    m.add("sumUnempHi", tex_num(res["summary"]["hi"]["unemp"], 1))
    m.add("dropLfPct", tex_num(s["drop_lf_pct"], 2))
    m.add("dropUnempPct", tex_num(s["drop_unemp_pct"], 1))
    m.add("medianCellN", f"{s['median_cell_n']:.0f}")
    m.add("corrGptHuman", tex_num(s["corr_gpt_human"], 2))
    m.add("nClusters", str(res["did"]["log_emp"]["g"]))

    rp, cd = res["raw_points"], res["covid_drop"]
    m.add("rawHiDecNineteen", tex_num(rp["dec19"]["hi"], 1))
    m.add("rawLoDecNineteen", tex_num(rp["dec19"]["lo"], 1))
    m.add("rawHiNovTwentyTwo", tex_num(rp["nov22"]["hi"], 1))
    m.add("rawLoNovTwentyTwo", tex_num(rp["nov22"]["lo"], 1))
    m.add("rawHiLast", tex_num(rp["last"]["hi"], 1))
    m.add("rawLoLast", tex_num(rp["last"]["lo"], 1))
    m.add("covidDropHi", tex_num(-cd["hi"], 1))
    m.add("covidDropLo", tex_num(-cd["lo"], 1))
    m.add("gapChangePost", tex_num(100 * res["gap_change_post"], 1))

    names = {
        "log_emp": "Emp",
        "unemp_rate": "Unemp",
        "log_median_wkearn": "Med",
        "log_wkearn": "Mean",
    }
    for y, (_, kind) in OUTCOMES.items():
        n, c = names[y], res["did"][y]
        m.add(f"did{n}", tex_num(c["b"]))
        m.add(f"did{n}Se", tex_num(c["se"]))
        m.add(f"did{n}P", "$<$0.001" if c["p"] < 0.001 else tex_num(c["p"], 3))
        dig = 2 if kind == "pp" else 1
        m.add(f"did{n}Typ", tex_num(typical_effect(c["b"], sp, kind), dig))
        m.add(f"did{n}TypAbs", tex_num(abs(typical_effect(c["b"], sp, kind)), dig))
        es_ = res["es_summary"][y]
        m.add(f"es{n}Pre", tex_num(es_["pre"], 2))
        m.add(f"es{n}Covid", tex_num(es_["covid"], 2))
        m.add(f"es{n}Post", tex_num(es_["post"], 3))
        m.add(f"es{n}Lo", tex_num(es_["lo"], dig))
        m.add(f"es{n}Hi", tex_num(es_["hi"], dig))
        tr = res["robust"]["Occupation trends, drop COVID"][y]
        m.add(f"trend{n}", tex_num(tr["b"]))
        nc = res["robust"]["Drop COVID window"][y]
        m.add(f"noCovid{n}", tex_num(nc["b"]))
        m.add(f"unw{n}", tex_num(res["robust"]["Unweighted"][y]["b"]))
        pt_ = res["pretest"][y]["p"]
        m.add(f"pretest{n}P", "$<$0.001" if pt_ < 0.001 else tex_num(pt_, 3))
        er = res["es_remote"][y]
        ptr = er["pretest"]["p"]
        m.add(f"remotePretest{n}P", "$<$0.001" if ptr < 0.001 else tex_num(ptr, 3))
        # "p = 0.049" or "p < 0.001" as a math phrase for the text
        for nm, v in [(f"pretest{n}Txt", pt_), (f"remotePretest{n}Txt", ptr)]:
            m.add(nm, "$p < 0.001$" if v < 0.001 else f"$p = {v:.3f}$")
        m.add(f"remote{n}Pre", tex_num(er["pre"], 2))
        m.add(f"remote{n}Lo", tex_num(er["lo"], dig))
        m.add(f"remote{n}Hi", tex_num(er["hi"], dig))
        m.add(
            f"remoteDid{n}", tex_num(res["robust"]["Remote work $\\times$ month controls"][y]["b"])
        )
        tf = res["robust"]["Drop tech and finance occupations"][y]
        m.add(f"noTechFin{n}", tex_num(tf["b"]))
    # Pre-2020 event-study quarters whose 95% CI excludes zero (no joint test is run)
    for y, n in [("log_emp", "Emp"), ("unemp_rate", "Unemp"), ("log_median_wkearn", "Med")]:
        pre = [r for r in res["es"][y] if r[0] <= -12]
        m.add(f"es{n}PreSig", str(sum(r[2] > 0 or r[3] < 0 for r in pre)))
    m.add("esPreN", str(len([r for r in res["es"]["log_emp"] if r[0] <= -12])))
    n_sig = sum(c["p"] < 0.05 for f in res["placebo"].values() for c in f.values())
    n_all = sum(len(f) for f in res["placebo"].values())
    m.add("placeboSig", str(n_sig))
    m.add("placeboN", str(n_all))
    p18 = res["placebo"]["2018-12-01"]
    m.add("plEighteenEmp", tex_num(p18["log_emp"]["b"]))
    m.add("plEighteenEmpP", tex_num(p18["log_emp"]["p"], 3))
    m.add("plEighteenMed", tex_num(p18["log_median_wkearn"]["b"]))
    m.add("plEighteenUnemp", tex_num(p18["unemp_rate"]["b"]))
    m.add("plNineteenEmp", tex_num(res["placebo"]["2019-12-01"]["log_emp"]["b"]))

    ea = res["earn"]
    m.add("topcode", f"{C.EARN_TOPCODE:,.2f}")
    m.add("topMarTwentyThree", f"{ea['top_mar23']:,.2f}")
    m.add("topAprTwentyThree", f"{ea['top_apr23']:,.2f}")
    m.add("topMayTwentyThree", f"{ea['top_may23']:,.2f}")
    cs = ea["cap_share"]
    first, last = min(cs), max(cs)
    m.add("capHiFirst", tex_num(cs[first]["hi"], 1))
    m.add("capLoFirst", tex_num(cs[first]["lo"], 1))
    m.add("capHiLast", tex_num(cs[last]["hi"], 1))
    m.add("capLoLast", tex_num(cs[last]["lo"], 1))
    m.add("capFirstYear", str(first))
    m.add("capLastYear", str(last))
    rv = res["real_vs_nominal"]
    m.add("earnNominal", tex_num(rv["nominal"]["b"], 4))
    m.add("earnReal", tex_num(rv["real"]["b"], 4))

    ce = res["cells"]
    m.add("youngCellMedian", f"{ce['young_q_median']:.0f}")
    m.add("youngMonthUnderTen", f"{ce['young_m_under10']:.0f}")
    a = res["by_age"]["22-25"]
    m.add("ageYoungEmp", tex_num(a["log_emp"]["b"]))
    m.add("ageYoungEmpSe", tex_num(a["log_emp"]["se"]))
    m.add("ageYoungEmpP", tex_num(a["log_emp"]["p"], 2))
    lo_, hi_ = (
        a["log_emp"]["b"] - 1.96 * a["log_emp"]["se"],
        a["log_emp"]["b"] + 1.96 * a["log_emp"]["se"],
    )
    m.add("ageYoungEmpLo", tex_num(typical_effect(lo_, sp, "log"), 1))
    m.add("ageYoungEmpHi", tex_num(typical_effect(hi_, sp, "log"), 1))
    m.add("ageYoungUnemp", tex_num(a["unemp_rate"]["b"]))
    dd = res["ddd"]
    m.add("dddEmp", tex_num(dd["log_emp"]["b"]))
    m.add("dddEmpSe", tex_num(dd["log_emp"]["se"]))
    m.add("dddEmpP", tex_num(dd["log_emp"]["p"], 3))
    m.add("dddEmpTyp", tex_num(typical_effect(dd["log_emp"]["b"], sp, "log"), 1))
    # Unsigned sizes, so prose can say "fell by 6.3%" without a double negative
    m.add("dddEmpTypAbs", tex_num(abs(typical_effect(dd["log_emp"]["b"], sp, "log")), 1))
    m.add("dddUnemp", tex_num(dd["unemp_rate"]["b"]))
    m.add("dddUnempP", tex_num(dd["unemp_rate"]["p"], 2))
    dc = res["ddd_checks"]
    m.add("dddShort", tex_num(dc["short"]["b"]))
    m.add("dddShortP", tex_num(dc["short"]["p"], 3))
    m.add("dddShortTypAbs", tex_num(abs(typical_effect(dc["short"]["b"], sp, "log")), 1))
    m.add("dddNoCovid", tex_num(dc["nocovid"]["b"]))
    m.add("dddPlacebo", tex_num(dc["placebo"]["b"]))
    m.add("dddPlaceboP", tex_num(dc["placebo"]["p"], 2))
    tr_ = res["traits"]
    m.add("corrTele", tex_num(tr_["corr_tele"], 2))
    m.add("nTeleImputed", str(tr_["n_tele_imputed"]))
    m.add("nTechFin", str(tr_["n_tech_fin"]))
    m.add("techFinEmpPct", tex_num(tr_["tech_fin_emp_pct"], 1))
    m.add("dddRemote", tex_num(dc["remote"]["b"]))
    m.add("dddRemoteSe", tex_num(dc["remote"]["se"]))
    m.add("dddNoTechFin", tex_num(dc["notechfin"]["b"]))
    m.add("dddNoTechFinSe", tex_num(dc["notechfin"]["se"]))
    cl = res["clusters"]
    g = cl["did"]["log_emp"]
    m.add("nClustMinor", str(g["soc_minor"]["g"]))
    m.add("nClustMajor", str(g["soc_major"]["g"]))
    for lv, nm in [("soc_minor", "Minor"), ("soc_major", "Major")]:
        e = cl["ddd"]["log_emp"][lv]
        m.add(f"dddEmpSe{nm}", tex_num(e["se"]))
        m.add(f"dddEmpP{nm}", tex_num(e["p"], 3))
        for y, ny in [("log_emp", "Emp"), ("log_median_wkearn", "Med"), ("log_wkearn", "Mean")]:
            m.add(f"didP{ny}{nm}", tex_num(cl["did"][y][lv]["p"], 3))
    pdd = res["pretest"]["ddd"]
    m.add("dddPretestP", tex_num(pdd["p"], 3))
    m.add("pretestDf", str(pdd["df"]))
    pm = res["ddd_periods"]
    for k, n in [
        ("2015 to Nov 2016", "Early"),
        ("Dec 2016 to Feb 2020", "PreCovid"),
        ("Dec 2020 to Aug 2022", "LatePre"),
        ("First three post years", "Post"),
        ("Last four quarters", "Last"),
    ]:
        m.add(f"dddPeriod{n}", tex_num(pm[k]))
    C.TABLES.mkdir(parents=True, exist_ok=True)
    (C.TABLES / "macros.tex").write_text(m.text())


# ---------------------------------------------------------------- figures

INK, GREY, LIGHT = "#141414", "#8a8a8a", "#e6e6e6"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": LIGHT,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "legend.frameon": False,
        }
    )


def _es_axes(
    ax,
    t: pd.DataFrame,
    scale: float = 1.0,
    qmin: int = -32,
    covid: bool = True,
    means: dict | None = None,
    every: int = 1,
) -> None:
    t = t[t["q"] >= qmin]
    if covid and qmin <= -11:
        ax.axvspan(-11.5, -3.5, color="#f1f1f1", zorder=0, lw=0)
        ax.text(
            -7.5,
            0.97,
            "COVID",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
            color=GREY,
        )
    ax.axhline(0, color=INK, lw=0.7)
    ax.axvline(-0.5, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.errorbar(
        t["q"],
        t["b"] * scale,
        yerr=[(t["b"] - t["lo"]) * scale, (t["hi"] - t["b"]) * scale],
        fmt="none",
        ecolor=GREY,
        elinewidth=0.8,
    )
    ref = t["q"] == -1
    ax.plot(t.loc[~ref, "q"], t.loc[~ref, "b"] * scale, "o", ms=2.6, color=INK)
    ax.plot(t.loc[ref, "q"], t.loc[ref, "b"], "o", ms=3, mfc="white", mec=INK, mew=0.8)
    if means:
        for (a, b), v in means.items():
            ax.hlines(v, max(a, qmin) - 0.4, b + 0.4, color="#b0b0b0", lw=3, zorder=1)
    # Year ticks sit at January: quarter q = 1 + 4k starts in March, so Jan is 1.17 earlier.
    ticks = [q for q in range(qmin, 16) if q % 4 == 1 and ((q - 1) // 4) % every == 0]
    ax.set_xticks([q - 1.17 for q in ticks], [str(2023 + (q - 1) // 4) for q in ticks])
    ax.set_xlim(qmin - 1, 16)
    ax.grid(axis="x", visible=False)


def write_figures(res: dict) -> None:
    _style()
    fdir = C.FIGURES
    fdir.mkdir(parents=True, exist_ok=True)
    es = {k: pd.DataFrame(v, columns=["q", "b", "lo", "hi"]) for k, v in res["es"].items()}

    # 1. Exposure distribution
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    ax.bar(np.arange(20) * 0.05 + 0.025, res["hist"], width=0.045, color=INK)
    for k, lab in [("q25", "25th"), ("q75", "75th")]:
        ax.axvline(res["quart"][k], color=GREY, ls=(0, (2, 2)), lw=0.8)
        ax.text(res["quart"][k] + 0.01, max(res["hist"]) * 0.97, lab, fontsize=7.5, color=GREY)
    ax.set(xlabel="Exposure score", ylabel="2019 workers (millions)", xlim=(0, 1))
    ax.grid(axis="x", visible=False)
    fig.savefig(fdir / "exposure_hist.pdf")
    plt.close(fig)

    # 2. Raw employment index
    raw = pd.DataFrame(res["raw"], columns=["d", "hi", "lo"])
    raw["d"] = pd.to_datetime(raw["d"])
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.axvspan(pd.Timestamp(C.COVID_START), pd.Timestamp(C.COVID_END), color="#f1f1f1", lw=0)
    ax.plot(raw["d"], raw["lo"], color=GREY, lw=1.1)
    ax.plot(raw["d"], raw["hi"], color=INK, lw=1.3)
    ax.axvline(pd.Timestamp("2022-11-30"), color=INK, lw=0.8, ls=(0, (3, 2)))
    end = raw.iloc[-1]
    ax.annotate(
        "Top exposure quartile",
        (end["d"], end["hi"]),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
    )
    ax.annotate(
        "Other 75%",
        (end["d"], end["lo"]),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=GREY,
    )
    ax.set(ylabel="Employment index (2015 = 100)")
    ax.grid(axis="x", visible=False)
    fig.savefig(fdir / "raw_trends.pdf")
    plt.close(fig)

    # 3. Event studies, headline figure
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), sharex=True)
    for ax, (y, (lab, kind)) in zip(axes.flat, OUTCOMES.items(), strict=True):
        _es_axes(ax, es[y], scale=100 if kind == "pp" else 1, every=3)
        ax.set_title(lab if kind != "pp" else "Unemployment rate (percentage points)", loc="left")
    axes[0, 0].set_ylabel("Coefficient")
    axes[1, 0].set_ylabel("Coefficient")
    fig.tight_layout()
    fig.savefig(fdir / "event_study.pdf")
    plt.close(fig)

    # 3b. Event studies with remote-work x month controls (decision P7)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), sharex=True)
    for ax, (y, (lab, kind)) in zip(axes.flat, OUTCOMES.items(), strict=True):
        t = pd.DataFrame(res["es_remote"][y]["table"], columns=["q", "b", "lo", "hi"])
        _es_axes(ax, t, scale=100 if kind == "pp" else 1, every=3)
        ax.set_title(lab if kind != "pp" else "Unemployment rate (percentage points)", loc="left")
    axes[0, 0].set_ylabel("Coefficient")
    axes[1, 0].set_ylabel("Coefficient")
    fig.tight_layout()
    fig.savefig(fdir / "event_study_remote.pdf")
    plt.close(fig)

    # 4. Topcode: as reported vs capped, and share at the cap
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), gridspec_kw={"width_ratios": [1, 1, 1]})
    lims = pd.concat([es["log_wkearn_uncapped"], es["log_wkearn"]])
    lims = lims[lims["q"] >= -15]
    for ax, y, ttl in [
        (axes[0], "log_wkearn_uncapped", "As reported"),
        (axes[1], "log_wkearn", "Capped every month"),
    ]:
        _es_axes(ax, es[y], qmin=-15, covid=False, every=2)
        ax.set_ylim(lims["lo"].min() - 0.03, lims["hi"].max() + 0.03)
        ax.set_title(ttl, loc="left")
    axes[0].set_ylabel("Coefficient, log mean earnings")
    cs = pd.DataFrame(res["earn"]["cap_share"]).T
    axes[2].plot(cs.index, cs["hi"], "o-", color=INK, ms=2.5, lw=1.1)
    axes[2].plot(cs.index, cs["lo"], "o-", color=GREY, ms=2.5, lw=1.1)
    axes[2].text(2015, cs.loc[2019, "hi"] + 3.5, "Top quartile", ha="left", fontsize=7.5)
    axes[2].text(
        2022.5, cs.loc[2022, "lo"] - 2.2, "Other 75%", ha="center", fontsize=7.5, color=GREY
    )
    axes[2].set_title("Share at the cap (%)", loc="left")
    axes[2].set_xticks([2015, 2019, 2023, 2026])
    axes[2].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(fdir / "topcode.pdf")
    plt.close(fig)

    # 5. Triple difference event study with period averages
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    means = {DDD_PERIODS[k]: v for k, v in res["ddd_periods"].items()}
    _es_axes(ax, es["ddd"], means=means)
    ax.set_ylabel("Coefficient, log employment")
    fig.tight_layout()
    fig.savefig(fdir / "triple_diff.pdf")
    plt.close(fig)


def main() -> None:
    # pyfixest warns each time it drops zero-weight rows or singleton fixed-effect cells.
    # Those drops are expected; the tables report cells used (N) and clusters.
    warnings.filterwarnings("ignore", message="Dropped")
    panel = pd.read_parquet(C.PANEL_FILE)
    panel_age = pd.read_parquet(C.PANEL_AGE_FILE)
    expo = pd.read_csv(C.EXPOSURE_FILE)
    # Occupation traits used only as controls or sample splits (decisions P7, P8)
    # SOC groups are only cluster levels for the broader-cluster check (decision P10).
    extra = expo[["OCC2010", C.TELEWORK, "tech_fin", *C.SOC_GROUPS]]
    panel = panel.merge(extra, on="OCC2010", how="left", validate="many_to_one")
    print(f"Telework/tech flags merged; missing telework in {panel[C.TELEWORK].isna().sum()} cells")
    cols = ["YEAR", "MONTH", "OCC2010", "EMPSTAT", "WTFINL", "EARNWEEK2", "EARNWT"]
    cps = pd.read_parquet(C.CPS_FILE, columns=cols)
    print("Fitting models (about 2 minutes)...")
    res = compute(panel, panel_age, expo, cps)
    write_tables(res)
    write_macros(res)
    write_figures(res)
    RESULTS_JSON.write_text(json.dumps(res))
    s = res["sample"]
    print(
        f"Sample: {s['n_occ']} occupations x {s['n_months']} months = {s['n_cells']:,} cells; "
        f"{s['n_person_months']:,} person-months"
    )
    for y, c in res["did"].items():
        print(f"  pooled DiD {y:20s} {c['b']:+.3f} (se {c['se']:.3f}, p {c['p']:.3f})")
    print(
        f"  triple diff log_emp      {res['ddd']['log_emp']['b']:+.3f} "
        f"(se {res['ddd']['log_emp']['se']:.3f})"
    )
    for lv, c in res["clusters"]["ddd"]["log_emp"].items():
        print(
            f"  triple diff log_emp, {lv:9s} clusters: se {c['se']:.3f}, p {c['p']:.3f}, G {c['g']}"
        )
    print(f"Wrote tables to {C.TABLES}, figures to {C.FIGURES}, numbers to {RESULTS_JSON}")


if __name__ == "__main__":
    main()
