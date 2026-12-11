import numpy as np
import pandas as pd

from llm_exposure import config as C
from llm_exposure.models import (
    detrend,
    did,
    event_study,
    in_covid,
    joint_pretest,
    triple_diff,
)
from llm_exposure.panel import build, prepare_people, to_quarterly, weighted_median
from llm_exposure.results import PRETEST_Q, by_cluster, es_table
from tests.conftest import TRUE_EFFECT


# ---- Crosswalk ----------------------------------------------------------------
def test_every_census_code_scored_once(exposure):
    assert len(exposure) == 535
    assert exposure["OCC2010"].is_unique


def test_scores_in_unit_interval(exposure):
    for v in C.SCORE_VARS:
        assert exposure[v].between(0, 1).all(), v


def test_imputed_codes_are_all_other(exposure):
    imputed = exposure[exposure["imputed"] == 1]
    assert len(imputed) == 14
    assert imputed["title"].str.contains("all other", case=False).all()


def test_face_validity(exposure):
    s = exposure.set_index("OCC2010")[C.EXPOSURE_MAIN]
    assert s[1010] > 0.9  # computer programmers
    assert s[4140] == 0  # dishwashers


def test_telework_and_tech_fin_flags(exposure):
    t = exposure.set_index("title")
    assert exposure[C.TELEWORK].between(0, 1).all()
    assert exposure[C.TELEWORK].notna().all()
    soft = "Software developers, applications and systems software"
    assert t.loc[soft, C.TELEWORK] == 1 and t.loc[soft, "tech_fin"] == 1
    assert t.loc["Cashiers", C.TELEWORK] == 0 and t.loc["Cashiers", "tech_fin"] == 0
    assert t.loc["Accountants and auditors", "tech_fin"] == 1
    assert t.loc["Registered nurses", "tech_fin"] == 0


def test_soc_groups_nest_occupations(exposure):
    """Broader clusters must contain whole occupations: one minor and one major group per
    code, and the minor group sits inside the major group."""
    assert exposure[C.SOC_GROUPS].notna().all().all()
    assert (exposure["soc_minor"].str[:2] == exposure["soc_major"]).all()
    assert exposure["soc_minor"].nunique() == 94 and exposure["soc_major"].nunique() == 22
    t = exposure.set_index("title")
    assert t.loc["Cashiers", "soc_minor"] == "41-2"
    assert t.loc["Registered nurses", "soc_major"] == "29"


def _with_traits(panel, exposure):
    cols = ["OCC2010", C.TELEWORK, "tech_fin", *C.SOC_GROUPS]
    return panel.merge(exposure[cols], on="OCC2010")


# ---- Panel ---------------------------------------------------------------------
def test_sample_restrictions(synthetic_cps):
    d = prepare_people(synthetic_cps)
    assert d["EMPSTAT"].isin(C.EMPLOYED + C.UNEMPLOYED).all()
    # IPUMS codes never-worked unemployed as OCC2010 = 9999 (EMPSTAT = 22). They must go here,
    # not only later at the exposure merge, so the drop is reported.
    assert not (d["OCC2010"] == 9999).any()
    assert not d["OCC2010"].between(9800, 9830).any()
    assert not (d["EMPSTAT"] == 22).any()


def test_panel_weighted_totals(synthetic_cps, exposure):
    panel, panel_age = build(synthetic_cps, exposure)
    d = prepare_people(synthetic_cps)
    assert np.isclose(panel["emp"].sum(), (d["WTFINL"] * d["employed"]).sum())
    assert np.isclose(panel_age["emp"].sum(), panel["emp"].sum())
    assert panel["unemp_rate"].between(0, 1).all()
    assert (panel.loc[panel["date"] == "2022-12-01", "rel_month"] == 0).all()


# ---- Models --------------------------------------------------------------------
def test_did_recovers_planted_effect(synthetic_cps, exposure):
    panel, _ = build(synthetic_cps, exposure)
    fit = did(panel)
    est = fit.coef()["treat_post"]
    assert abs(est - TRUE_EFFECT) < 0.06, est


def test_event_study_flat_pretrends(synthetic_cps, exposure):
    panel, _ = build(synthetic_cps, exposure)
    fit = event_study(panel)
    coefs = fit.coef()
    pre = coefs[[k for k in coefs.index if "::-" in k]]
    assert len(pre) > 5
    assert pre.abs().max() < 0.1


def test_real_earnings_ignore_niu(synthetic_cps, exposure):
    panel, _ = build(synthetic_cps, exposure)
    assert panel["mean_wkearn_real"].max() < 20_000  # NIU junk would blow this up
    assert (panel["mean_wkearn_real"] < panel["mean_wkearn"]).all()  # deflated after 2010


def test_real_earnings_missing_code_is_dropped(synthetic_cps, exposure):
    """IPUMS sets real earnings to 99999999.99 when it has no deflator (2026). Those
    months must get a missing real mean, and nominal earnings must be unaffected."""
    cps = synthetic_cps.copy()
    late = cps["YEAR"] == 2026
    cps.loc[late, C.EARN_REAL] = C.EARN_REAL_MISSING
    panel, _ = build(cps, exposure)
    is_late = panel["date"].dt.year == 2026
    assert panel.loc[is_late, "mean_wkearn_real"].isna().all()
    assert panel.loc[~is_late, "mean_wkearn_real"].max() < 20_000
    clean, _ = build(synthetic_cps, exposure)
    assert np.allclose(panel["mean_wkearn"], clean["mean_wkearn"], equal_nan=True)


def test_earnings_capped_at_common_topcode(synthetic_cps, exposure):
    """After April 2023 IPUMS reports values far above the old topcode. The main earnings
    mean must cap every month at the old value; the uncapped diagnostic must not."""
    cps = synthetic_cps.copy()
    valid = cps["EARNWEEK2"] < C.EARNWEEK_NIU
    rich = valid & (cps["YEAR"] >= 2024) & (cps.index % 5 == 0)
    price = cps["EARNWEEK2"] / cps[C.EARN_REAL]  # the fixture's price index, by row
    cps.loc[rich, "EARNWEEK2"] = 9000.0
    cps.loc[rich, C.EARN_REAL] = 9000.0 / price[rich]
    panel, _ = build(cps, exposure)
    assert panel["mean_wkearn"].max() <= C.EARN_TOPCODE + 1e-9
    assert panel["mean_wkearn_uncapped"].max() > C.EARN_TOPCODE
    # real stays nominal / price index after capping, so the log DiD is still unchanged
    nominal = did(panel, outcome="log_wkearn").coef()["treat_post"]
    real = did(panel, outcome="log_wkearn_real").coef()["treat_post"]
    assert np.isclose(nominal, real, atol=1e-8)


def test_deflating_does_not_change_log_did(synthetic_cps, exposure):
    """A national price index is common to all occupations in a month, so month fixed
    effects absorb it: the DiD on log earnings is identical nominal vs. real."""
    panel, _ = build(synthetic_cps, exposure)
    nominal = did(panel, outcome="log_wkearn").coef()["treat_post"]
    real = did(panel, outcome="log_wkearn_real").coef()["treat_post"]
    assert np.isclose(nominal, real, atol=1e-8), (nominal, real)


# ---- Quarterly age panel -------------------------------------------------------------
def test_quarterly_averages_over_months_run(synthetic_cps, exposure):
    _, panel_age = build(synthetic_cps, exposure)
    q = to_quarterly(panel_age, ["OCC2010", "age_group"])
    n = q.groupby("rel_q")["n_months"].first()
    # Oct 2025 is rel_month 34 -> quarter 11 (Sep-Nov 2025) ran only 2 months
    assert n[11] == 2 and n[10] == 3 and n[0] == 3
    # one cell by hand: average employment over months run, weighted unemployment rate
    occ, grp = q.iloc[0]["OCC2010"], q.iloc[0]["age_group"]
    m = panel_age[(panel_age["OCC2010"] == occ) & (panel_age["age_group"] == grp)]
    m = m[m["rel_month"] // 3 == 11]
    cell = q[(q["OCC2010"] == occ) & (q["age_group"] == grp) & (q["rel_q"] == 11)].iloc[0]
    assert np.isclose(cell["emp"], m["emp"].sum() / 2)
    assert np.isclose(cell["unemp_rate"], (m["unemp_rate"] * m["lf"]).sum() / m["lf"].sum())
    assert (q.loc[q["rel_q"] == 0, "date"] == "2022-12-01").all()


def test_age_did_recovers_planted_effect(synthetic_cps, exposure):
    """The planted effect hits every age group equally, so each group's DiD finds it."""
    _, panel_age = build(synthetic_cps, exposure)
    q = to_quarterly(panel_age, ["OCC2010", "age_group"])
    for g in ["22-25", "35-49"]:
        est = did(q[q["age_group"] == g]).coef()["treat_post"]
        assert abs(est - TRUE_EFFECT) < 0.08, (g, est)


def test_triple_diff_recovers_young_only_effect(synthetic_cps, exposure):
    """Thin out 22-25-year-olds after release in proportion to exposure. The all-ages effect
    cancels within occupation, so the triple difference should find only the young part."""
    young_effect = -0.30
    rng = np.random.default_rng(5)
    cps = synthetic_cps.merge(exposure[["OCC2010", C.EXPOSURE_MAIN]], on="OCC2010", how="left")
    post = (cps["YEAR"] * 100 + cps["MONTH"]) >= 202212
    young = cps["AGE"].between(22, 25)
    keep_p = np.where(post & young, np.exp(young_effect * cps[C.EXPOSURE_MAIN].fillna(0)), 1.0)
    cps = cps[rng.random(len(cps)) < keep_p].drop(columns=C.EXPOSURE_MAIN)
    _, panel_age = build(cps, exposure)
    q = to_quarterly(panel_age, ["OCC2010", "age_group"])
    est = triple_diff(q).coef()["triple"]
    assert abs(est - young_effect) < 0.1, est
    short = triple_diff(q, min_rel_q=-8).coef()["triple"]  # window after weights
    assert abs(short - young_effect) < 0.12, short
    es = triple_diff(q, event=True).coef()
    pre = es[[k for k in es.index if "::-" in k]]
    assert pre.abs().mean() < 0.1  # no young-specific effect planted before release


def test_detrend_removes_occupation_trends(synthetic_cps, exposure):
    """Add a pre-existing trend that grows with exposure and continues after release. Plain
    DiD is biased by it; DiD on detrended data recovers the planted effect."""
    panel, _ = build(synthetic_cps, exposure)
    p = panel.copy()
    p["log_emp"] = p["log_emp"] + 0.004 * p["rel_month"] * p[C.EXPOSURE_MAIN]
    biased = did(p).coef()["treat_post"]
    fixed = did(detrend(p, "log_emp")).coef()["treat_post"]
    assert abs(biased - TRUE_EFFECT) > 0.05
    assert abs(fixed - TRUE_EFFECT) < 0.06, fixed
    # A COVID-window shock must not enter the trend fit: plant a big one and drop the window
    # from the DiD sample; the estimate should not move if detrend excluded it.
    covid = in_covid(p)
    shocked = p.assign(log_emp=p["log_emp"] + 1.0 * covid * p[C.EXPOSURE_MAIN])
    clean = did(detrend(p, "log_emp")[~covid]).coef()["treat_post"]
    got = did(detrend(shocked, "log_emp")[~covid]).coef()["treat_post"]
    assert np.isclose(got, clean, atol=1e-8), (got, clean)


def test_weighted_median_and_cap_share(synthetic_cps, exposure):
    d = pd.DataFrame(
        {"g": [1, 1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 5.0, 9.0], "w": [1.0, 1.0, 5.0, 3.0, 1.0]}
    )
    med = weighted_median(d, ["g"], "x", "w")
    assert med[1] == 3.0 and med[2] == 5.0
    # exact half: the *lower* median is the value where cumulative weight first reaches half
    tie = pd.DataFrame({"g": [1, 1], "x": [1.0, 2.0], "w": [1.0, 1.0]})
    assert weighted_median(tie, ["g"], "x", "w")[1] == 1.0

    # Plant earners exactly at the topcode in one cell: they count as capped (>=, not >).
    cps = synthetic_cps.copy()
    earner = cps["EARNWEEK2"] < C.EARNWEEK_NIU
    occ = cps["OCC2010"].iloc[0]
    cell = (cps["OCC2010"] == occ) & (cps["YEAR"] == 2019) & (cps["MONTH"] == 6)
    cps.loc[cell & earner, "EARNWEEK2"] = C.EARN_TOPCODE
    panel, _ = build(cps, exposure)
    got = panel.loc[(panel["OCC2010"] == occ) & (panel["date"] == "2019-06-01"), "share_capped"]
    assert np.isclose(got.iloc[0], 1.0)
    assert panel["share_capped"].dropna().between(0, 1).all()
    assert (panel["median_wkearn"].dropna() <= C.EARN_TOPCODE + 1e-9).all()


def test_weights_fixed_across_outcomes(synthetic_cps, exposure):
    """The samples the models actually use (models._sample) carry the same 2019 weights for
    every outcome, even when an outcome is missing in many 2019 cells."""
    from llm_exposure.models import _sample

    panel, _ = build(synthetic_cps, exposure)
    p = panel.copy()
    occs = p["OCC2010"].unique()[:10]
    hole = p["OCC2010"].isin(occs) & (p["date"].dt.year == 2019) & (p["date"].dt.month <= 6)
    p.loc[hole, "log_wkearn"] = np.nan  # earnings missing for half of 2019 in 10 occupations
    w_emp = _sample(p, "log_emp").groupby("OCC2010")["w2019"].first()
    w_earn = _sample(p, "log_wkearn").groupby("OCC2010")["w2019"].first()
    assert np.allclose(w_emp.loc[w_earn.index], w_earn)
    # detrend keeps rows, so a did() on detrended data also uses full-panel weights
    w_dt = _sample(detrend(p, "log_wkearn"), "log_wkearn").groupby("OCC2010")["w2019"].first()
    assert np.allclose(w_emp.loc[w_dt.index], w_dt)


def test_weights_count_missing_months_as_zero(synthetic_cps, exposure):
    """An occupation absent (nobody sampled) in some 2019 months gets total 2019 employment
    / 12, not the mean over the months it appears in."""
    from llm_exposure.models import add_weights

    panel, _ = build(synthetic_cps, exposure)
    occ = panel["OCC2010"].iloc[0]
    gone = (
        (panel["OCC2010"] == occ) & (panel["date"].dt.year == 2019) & (panel["date"].dt.month <= 6)
    )
    p = panel[~gone]
    total = p.loc[(p["OCC2010"] == occ) & (p["date"].dt.year == 2019), "emp"].sum()
    w = add_weights(p).groupby("OCC2010")["w2019"].first()
    assert np.isclose(w[occ], total / 12)


def test_joint_pretest_detects_planted_pretrend(synthetic_cps, exposure):
    """No pre-trend in the synthetic data: the joint test should not reject. Plant a
    pre-release trend that grows with exposure: it should reject strongly."""
    panel, _ = build(synthetic_cps, exposure)
    qs = [q for q in PRETEST_Q if q >= panel["rel_month"].min() // 3]
    flat = joint_pretest(event_study(panel), qs, C.EXPOSURE_MAIN)
    assert flat["df"] == len(qs)
    assert flat["p"] > 0.01, flat
    p = panel.copy()
    pre = (p["rel_month"] < 0).astype(int)
    p["log_emp"] = p["log_emp"] + 0.004 * p["rel_month"] * pre * p[C.EXPOSURE_MAIN]
    trend = joint_pretest(event_study(p), qs, C.EXPOSURE_MAIN)
    assert trend["p"] < 0.001, trend


def test_remote_control_absorbs_remote_pretrend(synthetic_cps, exposure):
    """Plant a pre-release trend that depends on remote-ability, not exposure. Because the
    two are correlated, plain DiD is biased; remote x month controls remove the bias, and
    the event-study helper drops the control terms."""
    panel, _ = build(synthetic_cps, exposure)
    p = _with_traits(panel, exposure)
    pre = (p["rel_month"] < 0).astype(int)
    p["log_emp"] = p["log_emp"] + 0.006 * p["rel_month"] * pre * p[C.TELEWORK]
    biased = did(p).coef()["treat_post"]
    fixed = did(p, remote=True).coef()["treat_post"]
    assert abs(biased - TRUE_EFFECT) > 0.05, biased
    assert abs(fixed - TRUE_EFFECT) < 0.06, fixed
    es = es_table(event_study(p, remote=True))
    assert es["q"].is_unique and (es["q"] == -1).sum() == 1


def test_triple_diff_remote_and_tech_fin_options(synthetic_cps, exposure):
    _, panel_age = build(synthetic_cps, exposure)
    qa = _with_traits(to_quarterly(panel_age, ["OCC2010", "age_group"]), exposure)
    base = triple_diff(qa).coef()["triple"]
    ctrl = triple_diff(qa, remote=True).coef()["triple"]
    # No young x remote pattern planted, so the control should barely move the estimate
    assert abs(ctrl - base) < 0.05, (base, ctrl)
    es = es_table(triple_diff(qa, event=True, remote=True))
    assert es["q"].is_unique


def test_broader_clusters_change_se_not_estimate(synthetic_cps, exposure):
    """Reclustering recomputes only the covariance: same coefficient, fewer clusters, and
    the fit is left on occupation clusters afterwards."""
    panel, _ = build(synthetic_cps, exposure)
    p = _with_traits(panel, exposure)
    fit = did(p)
    out = by_cluster(fit, "treat_post")
    assert set(out) == set(C.CLUSTER_LEVELS)
    bs = {k: v["b"] for k, v in out.items()}
    assert max(bs.values()) - min(bs.values()) < 1e-12, bs
    assert out["OCC2010"]["g"] == 60
    assert out["OCC2010"]["g"] > out["soc_minor"]["g"] > out["soc_major"]["g"]
    assert fit._G[0] == 60  # reset to occupation clusters


def test_joint_pretest_not_computable_with_too_few_clusters(synthetic_cps, exposure):
    """With at least as many coefficients as clusters, the clustered covariance cannot be
    inverted; the test must return NaN instead of a meaningless statistic."""
    panel, _ = build(synthetic_cps, exposure)
    p = _with_traits(panel, exposure)
    qs = [q for q in PRETEST_Q if q >= p["rel_month"].min() // 3]
    p["grp"] = p["OCC2010"] % 5  # 5 clusters, fewer than the pre-release quarters
    fit = event_study(p)
    fit.vcov({"CRV1": "grp"})
    assert len(qs) >= fit._G[0], (len(qs), fit._G)
    t = joint_pretest(fit, qs, C.EXPOSURE_MAIN)
    assert np.isnan(t["p"]) and np.isnan(t["stat"])


def test_new_extract_requests_real_earnings():
    """Step 4 reports real earnings, so a fresh API extract must ask IPUMS for them."""
    from llm_exposure.cps_extract import build_extract

    v = build_extract(["cps2015_01b"]).build()["variables"]
    assert set(C.CPS_VARIABLES) <= set(v)
    assert v["EARNWEEK2"]["adjustMonetaryValues"] is True


def test_raw_files_present(tmp_path, monkeypatch):
    from llm_exposure import cps_extract

    monkeypatch.setattr(C, "CPS_RAW_DIR", tmp_path)
    assert not cps_extract.raw_files_present(1)
    (tmp_path / "cps_00001.xml").write_text("")
    assert not cps_extract.raw_files_present(1)  # codebook alone is not enough
    (tmp_path / "cps_00001.dat.gz").write_bytes(b"")
    assert cps_extract.raw_files_present(1)
    assert not cps_extract.raw_files_present(2)
