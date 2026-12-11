"""Collapse person-month CPS records to occupation x month (x age group) cells.

Sample (see config.py):
  - Ages 16-64, civilian labor force (employed or unemployed).
  - Unemployed people keep the occupation of their last job (how CPS codes OCC2010).
    Unemployed with no prior job (OCC2010 = 9999 in this extract) and military codes are
    dropped; prepare_people prints how much weight that removes.
  - Treatment starts December 2022, the first full month after ChatGPT's release.
"""

import numpy as np
import pandas as pd

from llm_exposure import config as C


def prepare_people(cps: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    d = cps.copy()
    d["employed"] = d["EMPSTAT"].isin(C.EMPLOYED)
    d["unemployed"] = d["EMPSTAT"].isin(C.UNEMPLOYED)
    in_lf = d["employed"] | d["unemployed"]
    no_occ = d["OCC2010"].isin(C.OCC_DROP)
    if verbose:  # say what is dropped and why (rule 4), as shares of labor-force weight
        lf_w = d.loc[in_lf, "WTFINL"].sum()
        for name, m in [
            ("unemployed, no prior occupation or military", d["unemployed"] & no_occ),
            ("employed, military occupation code", d["employed"] & no_occ),
        ]:
            print(
                f"Dropped {name}: {m.sum():,} rows, {100 * d.loc[m, 'WTFINL'].sum() / lf_w:.2f}% "
                "of labor-force weight"
            )
        u = d["unemployed"]
        print(
            f"  = {100 * d.loc[u & no_occ, 'WTFINL'].sum() / d.loc[u, 'WTFINL'].sum():.1f}% "
            "of unemployed weight"
        )
    d = d[in_lf & ~no_occ].copy()
    d["date"] = pd.to_datetime(dict(year=d["YEAR"], month=d["MONTH"], day=1))
    d["age_group"] = pd.cut(d["AGE"], C.AGE_BINS, labels=C.AGE_LABELS, right=False)
    d["earn_ok"] = (
        d["employed"] & d["EARNWEEK2"].between(0.01, C.EARNWEEK_NIU - 0.01) & (d["EARNWT"] > 0)
    )
    return d


def report_unmatched(d: pd.DataFrame, expo: pd.DataFrame) -> pd.DataFrame:
    """Employment share of OCC2010 codes with no exposure score. Read this; fix big ones."""
    emp = d[d["employed"]]
    miss = emp[~emp["OCC2010"].isin(expo["OCC2010"])]
    out = (
        miss.groupby("OCC2010")["WTFINL"]
        .sum()
        .div(emp["WTFINL"].sum())
        .mul(100)
        .rename("share_pct")
        .sort_values(ascending=False)
        .reset_index()
    )
    print(f"Employment share with no exposure score: {out['share_pct'].sum():.2f}%")
    if len(out):
        print(out.head(15).to_string(index=False))
    return out


def weighted_median(d: pd.DataFrame, by: list[str], value: str, weight: str) -> pd.Series:
    """Lower weighted median of `value` within each `by` group: the smallest value at which
    the cumulative weight reaches half the group's total weight."""
    s = d[by + [value, weight]].sort_values(by + [value])
    cum = s.groupby(by, observed=True)[weight].cumsum()
    half = s.groupby(by, observed=True)[weight].transform("sum") / 2
    return s[cum >= half].groupby(by, observed=True)[value].first()


def collapse(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    d = d.assign(
        w_emp=d["WTFINL"] * d["employed"],
        w_unemp=d["WTFINL"] * d["unemployed"],
        w_earn=np.where(d["earn_ok"], d["EARNWT"], 0.0),
    )
    # Common topcode in every month (see config.EARN_TOPCODE); the uncapped mean is kept
    # only to show what the April 2023 topcoding change does.
    nominal = d["EARNWEEK2"].where(d["earn_ok"], 0.0)
    capped = nominal.clip(upper=C.EARN_TOPCODE)
    d["w_earn_x"] = d["w_earn"] * capped
    d["w_earn_x_uncapped"] = d["w_earn"] * nominal
    has_real = C.EARN_REAL in d.columns
    if has_real:
        # Nominal mask plus "real value exists": IPUMS has no deflator for the latest
        # year, so those cells get a missing real mean instead of the 99999999.99 code.
        ok_r = d["earn_ok"] & (d[C.EARN_REAL] < C.EARN_REAL_MISSING - 0.01)
        d["w_earn_rw"] = np.where(ok_r, d["EARNWT"], 0.0)
        # Same cap in real terms: scale by capped/nominal so real = capped nominal / price.
        scale = (capped / nominal.where(nominal > 0)).fillna(0.0)
        d["w_earn_r"] = d["w_earn_rw"] * d[C.EARN_REAL].where(ok_r, 0.0) * scale
    g = (
        d.groupby(by, observed=True)
        .agg(
            emp=("w_emp", "sum"),
            lf=("WTFINL", "sum"),
            unemp=("w_unemp", "sum"),
            earn_w=("w_earn", "sum"),
            earn_wx=("w_earn_x", "sum"),
            earn_wx_uncapped=("w_earn_x_uncapped", "sum"),
            **(
                {"earn_wr": ("w_earn_r", "sum"), "earn_rw": ("w_earn_rw", "sum")}
                if has_real
                else {}
            ),
            n_obs=("WTFINL", "size"),
            n_earn=("earn_ok", "sum"),
        )
        .reset_index()
    )
    # Earnings diagnostics for the topcode problem (decision M10). share_capped: earners at
    # or above the old topcode. A fixed nominal cap binds on a growing share as wages rise,
    # faster in high-paid occupations. The median is unaffected by the cap unless at least
    # half the cell is capped (then it equals the cap).
    earners = d[d["earn_ok"]].assign(
        at_cap=lambda x: x["EARNWT"] * (x["EARNWEEK2"] >= C.EARN_TOPCODE - 0.005),
        earn_capped=lambda x: x["EARNWEEK2"].clip(upper=C.EARN_TOPCODE),
    )
    diag = pd.DataFrame(
        {
            "share_capped": earners.groupby(by, observed=True)["at_cap"].sum()
            / earners.groupby(by, observed=True)["EARNWT"].sum(),
            "median_wkearn": weighted_median(earners, by, "earn_capped", "EARNWT"),
        }
    ).reset_index()
    g = g.merge(diag, on=by, how="left")
    g["unemp_rate"] = g["unemp"] / g["lf"]
    g["mean_wkearn"] = (g["earn_wx"] / g["earn_w"]).where(g["earn_w"] > 0)
    g["mean_wkearn_uncapped"] = (g["earn_wx_uncapped"] / g["earn_w"]).where(g["earn_w"] > 0)
    if has_real:
        g["mean_wkearn_real"] = (g["earn_wr"] / g["earn_rw"]).where(g["earn_rw"] > 0)
        g = g.drop(columns=["earn_wr", "earn_rw"])
    return g.drop(columns=["unemp", "earn_w", "earn_wx", "earn_wx_uncapped"])


def add_treatment(p: pd.DataFrame, expo: pd.DataFrame) -> pd.DataFrame:
    p = p.merge(expo[["OCC2010", C.EXPOSURE_MAIN, C.EXPOSURE_ALT, "imputed"]], on="OCC2010")
    p["post"] = (p["date"] >= pd.Timestamp(C.POST_START)).astype(int)
    emp = p["emp"].astype(float)  # plain float: nullable Float64 trips up log and pyfixest
    p["log_emp"] = np.log(emp.where(emp > 0))
    p["log_wkearn"] = np.log(p["mean_wkearn"])  # nominal; month FE absorb common inflation
    p["log_wkearn_uncapped"] = np.log(p["mean_wkearn_uncapped"])  # diagnostic only
    p["log_median_wkearn"] = np.log(p["median_wkearn"])  # alternative for M10
    if "mean_wkearn_real" in p.columns:  # 2010 dollars, for descriptives and a robustness check
        p["log_wkearn_real"] = np.log(p["mean_wkearn_real"])
    p["rel_month"] = (p["date"].dt.year - 2022) * 12 + (p["date"].dt.month - 12)  # 0 = Dec 2022

    # Binary treatment for figures: top quartile of exposure, with cutoffs set so
    # each quartile holds a quarter of 2019 employment.
    base = (
        p[p["date"].dt.year == 2019]
        .groupby(["OCC2010", C.EXPOSURE_MAIN])["emp"]
        .sum()
        .reset_index()
        .sort_values(C.EXPOSURE_MAIN)
    )
    base["cum"] = base["emp"].cumsum() / base["emp"].sum()
    cut75 = base.loc[base["cum"] >= 0.75, C.EXPOSURE_MAIN].iloc[0]
    p["high_expo"] = (p[C.EXPOSURE_MAIN] >= cut75).astype(int)
    return p


def to_quarterly(p: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Average monthly cells into event-aligned quarters (rel_q = 0 is Dec 2022 - Feb 2023).

    Monthly occupation x age cells are too thin to read (most have < 10 people). Quarters
    triple the sample per cell. Quarters are aligned to the release, not the calendar, so
    no quarter mixes pre- and post-release months.

    Employment and labor force are averaged over the months the CPS actually ran in that
    quarter (2 for the quarter containing the missing October 2025). A cell with nobody
    sampled in a month counts as zero for that month, which is what the survey observed.
    Earnings are left out: the cell files do not keep the earnings weights needed to
    average them correctly.
    """
    d = p.assign(rel_q=p["rel_month"] // 3, unemp=p["unemp_rate"] * p["lf"])
    n_months = d.groupby("rel_q")["date"].nunique().rename("n_months")
    keep = ["OCC2010", C.EXPOSURE_MAIN, C.EXPOSURE_ALT, "imputed", "high_expo"]
    q = (
        d.groupby(by + ["rel_q"], observed=True)
        .agg(
            emp=("emp", "sum"),
            lf=("lf", "sum"),
            unemp=("unemp", "sum"),
            n_obs=("n_obs", "sum"),
            date=("date", "min"),
        )
        .reset_index()
        .merge(n_months, on="rel_q")
        .merge(d[keep].drop_duplicates("OCC2010"), on="OCC2010")
    )
    q["emp"] = q["emp"].astype(float) / q["n_months"]
    q["lf"] = q["lf"].astype(float) / q["n_months"]
    q["unemp_rate"] = q["unemp"] / (q["lf"] * q["n_months"])
    # date = first month of the event quarter, so month FE in models.py become quarter FE
    first = pd.Timestamp(C.POST_START)
    q["date"] = [first + pd.DateOffset(months=3 * int(k)) for k in q["rel_q"]]
    q["rel_month"] = 3 * q["rel_q"]
    q["post"] = (q["rel_q"] >= 0).astype(int)
    q["log_emp"] = np.log(q["emp"].where(q["emp"] > 0)).astype(float)
    return q.drop(columns=["unemp"])


def build(cps: pd.DataFrame, expo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = prepare_people(cps)
    report_unmatched(d, expo)
    keep = d["OCC2010"].isin(expo["OCC2010"])
    print(
        f"Dropped at exposure merge (any status): {(~keep).sum():,} rows, "
        f"{100 * d.loc[~keep, 'WTFINL'].sum() / d['WTFINL'].sum():.2f}% of remaining weight"
    )
    d = d[keep]
    panel = add_treatment(collapse(d, ["OCC2010", "date"]), expo)
    panel_age = add_treatment(collapse(d, ["OCC2010", "date", "age_group"]), expo)

    print(
        f"\nOccupations: {panel['OCC2010'].nunique()}  Months: {panel['date'].nunique()}  "
        f"Cells: {len(panel):,}"
    )
    print(f"Median people per occupation-month: {panel['n_obs'].median():.0f}")
    hi = panel[panel["date"].dt.year == 2019]
    print(
        f"2019 employment share in high-exposure group: "
        f"{(hi['emp'] * hi['high_expo']).sum() / hi['emp'].sum():.3f}"
    )
    thin = panel_age.groupby("age_group", observed=True)["n_obs"].apply(
        lambda s: round(100 * (s < 10).mean(), 1)
    )
    print("Percent of age cells with < 10 people (noisy):\n", thin.to_string())
    return panel, panel_age


def main() -> None:
    cps = pd.read_parquet(C.CPS_FILE)
    expo = pd.read_csv(C.EXPOSURE_FILE)
    panel, panel_age = build(cps, expo)
    panel.to_parquet(C.PANEL_FILE, index=False)
    panel_age.to_parquet(C.PANEL_AGE_FILE, index=False)
    print(f"\nWrote {C.PANEL_FILE.name}, {C.PANEL_AGE_FILE.name}")


if __name__ == "__main__":
    main()
