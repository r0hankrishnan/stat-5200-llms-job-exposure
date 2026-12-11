"""Tests for the small helpers that turn model output into paper numbers (results.py)."""

import math

import pandas as pd
import pytest

from llm_exposure import models as M
from llm_exposure.panel import build
from llm_exposure.results import (
    Macros,
    es_table,
    exposure_quartiles,
    period_mean,
    post_bounds,
    stars,
    tex_num,
    typical_effect,
)


def test_typical_effect_units():
    # Log outcomes: percent change for a 0.5 exposure gap.
    assert typical_effect(0.1, 0.5, "log") == pytest.approx(100 * (math.exp(0.05) - 1))
    # Rates (0-1 scale): percentage points, no exponent.
    assert typical_effect(0.02, 0.5, "pp") == pytest.approx(1.0)


def test_tex_num_signs():
    assert tex_num(-0.0894) == "$-$0.089"
    assert tex_num(0.106, sign=True) == "+0.106"
    assert tex_num(-0.0004) == "0.000"  # no "minus zero"
    assert tex_num(2884.61, 2) == "2,884.61"


def test_stars_thresholds():
    assert [stars(p) for p in (0.005, 0.03, 0.07, 0.2)] == ["***", "**", "*", ""]


def test_macros_reject_bad_names():
    m = Macros()
    m.add("didEmp", "0.1")
    with pytest.raises(ValueError):
        m.add("didEmp", "0.2")  # duplicate
    with pytest.raises(ValueError):
        m.add("q25", "0.18")  # LaTeX macro names cannot contain digits
    assert "\\newcommand{\\didEmp}{0.1}" in m.text()


def test_post_bounds_and_period_mean():
    es = pd.DataFrame(
        {
            "q": [-2, -1, 0, 1],
            "b": [0.5, 0.0, 0.1, 0.2],
            "lo": [0.4, 0.0, -0.1, 0.05],
            "hi": [0.6, 0.0, 0.3, 0.25],
        }
    )
    lo, hi = post_bounds(es, 1.0, "pp")  # only q >= 0 counts
    assert (lo, hi) == pytest.approx((-10.0, 30.0))
    assert period_mean(es, 0, 1) == pytest.approx(0.15)


def test_es_table_adds_reference_quarter(synthetic_cps, exposure):
    panel, _ = build(synthetic_cps, exposure)
    t = es_table(M.event_study(panel, "log_emp"))
    assert t["q"].is_monotonic_increasing
    ref = t[t["q"] == -1].iloc[0]
    assert (ref["b"], ref["lo"], ref["hi"]) == (0.0, 0.0, 0.0)
    assert (t["lo"] <= t["b"]).all() and (t["b"] <= t["hi"]).all()


def test_exposure_quartiles_weight_by_workers():
    # Three occupations; the big one (score 0.5) holds 80% of 2019 workers, so it is the
    # 25th, 50th and 75th percentile worker. An unweighted quartile would differ.
    rows = []
    for occ, score, emp in [(1, 0.1, 10), (2, 0.5, 80), (3, 0.9, 10)]:
        for m in pd.date_range("2019-01-01", "2019-12-01", freq="MS"):
            rows.append({"OCC2010": occ, "dv_rating_beta": score, "emp": emp, "date": m})
    q = exposure_quartiles(pd.DataFrame(rows))
    assert (q["q25"], q["q50"], q["q75"], q["spread"]) == (0.5, 0.5, 0.5, 0.0)
