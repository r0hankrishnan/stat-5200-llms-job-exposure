"""Difference-in-differences, event-study and triple-difference models (pyfixest).

Core specifications (analysis choices are listed in README.md):

  Main DiD, continuous exposure, occupation x month panel:
      y_ot = beta * (Exposure_o x Post_t) + alpha_o + gamma_t + e_ot
      y = log employment (also unemployment rate, log weekly earnings)
      alpha_o occupation FE, gamma_t month FE, SEs clustered by occupation,
      cells weighted by 2019 occupation employment.

  Event study: replace Post_t with indicators for each period relative to
  Dec 2022 (quarters, to cut noise), reference period = the quarter before release.
  Pre-period coefficients near zero are consistent with parallel trends (not proof).

  Triple difference (age split option B, decision M7): young vs older workers within the
  same occupation and quarter, on the quarterly occupation x age panel.

Robustness checks, the age split and placebo dates are run in results.py.
"""

import numpy as np
import pandas as pd
import pyfixest as pf

from llm_exposure import config as C


def add_weights(p: pd.DataFrame, by: list[str] | None = None, year: int = 2019) -> pd.DataFrame:
    """Attach w2019: the unit's average employment per period in `year` (default 2019).

    Computed from the full panel *before* any outcome-specific drops, so every outcome uses
    the same weights. Periods in `year` where a unit has no cell count as zero employment
    (nobody sampled). On the quarterly panel, "2019" means the event quarters that start in
    2019 (Mar 2019 - Feb 2020). Units with no employment in `year` get no weight and are
    dropped (inner merge); callers print how many.
    """
    by = by or ["OCC2010"]
    base = p[p["date"].dt.year == year]
    n_periods = base["date"].nunique()
    w = (base.groupby(by, observed=True)["emp"].sum() / n_periods).rename("w2019").reset_index()
    w = w[w["w2019"] > 0]
    return p.merge(w, on=by, how="inner")


def _sample(p, outcome, by=None, weight_year=2019):
    return add_weights(p, by, weight_year).dropna(subset=[outcome])


# Remote-work control (decision P7): Teleworkable_o x one dummy per month. Each level of
# remote-ability gets its own time path, so beta compares occupations with the same
# remote-ability. The month before release is the omitted level (the rest are collinear
# with the occupation FE otherwise).
REMOTE_MONTHLY = f" + i(rel_month, {C.TELEWORK}, ref=-1)"


def did(
    p: pd.DataFrame,
    outcome: str = "log_emp",
    exposure: str = C.EXPOSURE_MAIN,
    weight_year: int = 2019,
    remote: bool = False,
):
    d = _sample(p, outcome, weight_year=weight_year)
    d["treat_post"] = d[exposure] * d["post"]
    ctrl = REMOTE_MONTHLY if remote else ""
    return pf.feols(
        f"{outcome} ~ treat_post{ctrl} | OCC2010 + date",
        data=d,
        weights="w2019",
        vcov={"CRV1": "OCC2010"},
    )


def event_study(
    p: pd.DataFrame,
    outcome: str = "log_emp",
    exposure: str = C.EXPOSURE_MAIN,
    ref_quarter: int = -1,
    remote: bool = False,
):
    """Quarterly event study. rel_q = 0 is Dec 2022 - Feb 2023; ref = the quarter before."""
    d = _sample(p, outcome)
    d["rel_q"] = d["rel_month"] // 3
    ctrl = REMOTE_MONTHLY if remote else ""
    return pf.feols(
        f"{outcome} ~ i(rel_q, {exposure}, ref={ref_quarter}){ctrl} | OCC2010 + date",
        data=d,
        weights="w2019",
        vcov={"CRV1": "OCC2010"},
    )


def triple_diff(
    q: pd.DataFrame,
    outcome: str = "log_emp",
    young: str = "22-25",
    exclude: tuple[str, ...] = ("16-21",),
    event: bool = False,
    fake_post: str | None = None,
    weight_year: int = 2019,
    min_rel_q: int | None = None,
    remote: bool = False,
):
    """Young vs older workers in the same occupation and quarter (quarterly age panel).

        y_oat = delta (Exposure_o x Post_t x Young_a) + mu_oa + lambda_at + phi_ot + e_oat

    Occupation x quarter FE remove shocks that move all ages in an occupation equally;
    shocks that fall mainly on new entrants are NOT removed. Weights: the cell's 2019
    employment (occupation x age). event=True gives one delta per quarter (ref = -1).
    fake_post moves the release date for placebo tests. min_rel_q keeps only quarters from
    that one on, applied after the weights are set (so a short window keeps 2019 weights).
    remote=True adds Teleworkable_o x Young_a x quarter dummies, so the young-older gap may
    follow its own path by remote-ability (the remote analog of the triple interaction).
    """
    d = q[~q["age_group"].astype(str).isin(exclude)].copy()
    d["age_group"] = d["age_group"].astype(str)
    d = _sample(d, outcome, by=["OCC2010", "age_group"], weight_year=weight_year)
    if min_rel_q is not None:
        d = d[d["rel_q"] >= min_rel_q]
    d["expo_young"] = d[C.EXPOSURE_MAIN] * (d["age_group"] == young)
    fe = "OCC2010:age_group + age_group:date + OCC2010:date"
    ctrl = ""
    if remote:
        d["tele_young"] = d[C.TELEWORK] * (d["age_group"] == young)
        ctrl = " + i(rel_q, tele_young, ref=-1)"
    if event:
        rhs = "i(rel_q, expo_young, ref=-1)"
    else:
        post = d["post"] if fake_post is None else (d["date"] >= pd.Timestamp(fake_post))
        d["triple"] = d["expo_young"] * post.astype(int)
        rhs = "triple"
    return pf.feols(
        f"{outcome} ~ {rhs}{ctrl} | {fe}", data=d, weights="w2019", vcov={"CRV1": "OCC2010"}
    )


def joint_pretest(fit, quarters, var: str | None = None) -> dict:
    """Wald test that the event-study coefficients for `quarters` are all zero.

    Uses the model's clustered covariance matrix: W = b' V^-1 b. The test statistic is
    F = W / K for K coefficients, compared with an F(K, G-1) distribution, G = clusters
    (decision P9). This is the joint analog of the t(G-1) used for single clustered
    coefficients; the plain chi-squared(K) ignores that V is estimated from G clusters and
    over-rejects when K is large relative to G (Cameron and Miller 2015). Individual 95%
    intervals each have a 5% false-positive rate, so with many quarters a few "significant"
    ones are expected by luck; the joint test asks whether the whole set is consistent with
    zero.
    var: the treatment variable inside i(rel_q, var); default, any.
    """
    from scipy import stats

    coef = fit.coef()
    names = coef.index
    q = names.str.extract(r"rel_q::(-?\d+)", expand=False)
    keep = q.notna() & q.fillna("0").astype(int).isin(list(quarters))
    if var is not None:
        keep &= names.str.endswith(f":{var}")
    idx = np.flatnonzero(keep)
    # A clustered covariance matrix has rank below the number of clusters, so with as many
    # coefficients as clusters (23 quarters vs 22 SOC major groups) V cannot be inverted
    # and the statistic is meaningless. Report it as not computable instead.
    n_clusters = getattr(fit, "_G", None)
    if n_clusters is not None and len(idx) >= min(n_clusters):
        return {"stat": float("nan"), "df": len(idx), "p": float("nan")}
    b = coef.values[idx]
    v = np.asarray(fit._vcov)[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(v, b))
    k = len(idx)
    if n_clusters is None:  # not clustered: large-sample chi-squared
        return {"stat": w, "df": k, "p": float(stats.chi2.sf(w, k))}
    f = w / k
    return {"stat": f, "df": k, "p": float(stats.f.sf(f, k, min(n_clusters) - 1))}


def in_covid(p: pd.DataFrame) -> pd.Series:
    return p["date"].between(pd.Timestamp(C.COVID_START), pd.Timestamp(C.COVID_END))


def detrend(p: pd.DataFrame, outcome: str, min_obs: int = 24):
    """Remove each occupation's own linear time trend, fit on pre-release months only.

    The trend is fit on pre-release months outside the COVID window (config), then subtracted
    from every month. Running did() on the result asks whether exposed occupations moved
    off their own pre-release trend line. Occupations with fewer than `min_obs` pre months
    get a missing outcome. Rows are kept (not dropped), so did() still sets weights from
    the full panel. Standard errors from a later did() ignore that the trends were estimated.
    """
    d = p.copy()
    fit_on = d[(d["post"] == 0) & ~in_covid(d)].dropna(subset=[outcome])

    def line(g):
        if len(g) < min_obs:
            return pd.Series({"slope": np.nan, "icept": np.nan})
        slope, icept = np.polyfit(g["rel_month"], g[outcome], 1)
        return pd.Series({"slope": slope, "icept": icept})

    coef = fit_on.groupby("OCC2010")[["rel_month", outcome]].apply(line)
    d = d.merge(coef, on="OCC2010", how="left")  # no trend -> NaN outcome below
    d[outcome] = d[outcome] - (d["icept"] + d["slope"] * d["rel_month"])
    return d.drop(columns=["slope", "icept"])
