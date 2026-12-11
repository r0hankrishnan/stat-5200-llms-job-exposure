"""Synthetic CPS data with a known, planted treatment effect.

High-exposure occupations lose TRUE_EFFECT log points of employment per unit of
exposure after December 2022. If the pipeline and model are wired correctly,
the DiD estimate should land close to TRUE_EFFECT.
"""

import numpy as np
import pandas as pd
import pytest

from llm_exposure.crosswalk import build_exposure

TRUE_EFFECT = -0.20


@pytest.fixture(scope="session")
def exposure() -> pd.DataFrame:
    return build_exposure(verbose=False)


@pytest.fixture(scope="session")
def synthetic_cps(exposure: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    occs = exposure.sample(60, random_state=1)[["OCC2010", "dv_rating_beta"]]
    months = pd.date_range("2018-01-01", "2026-06-01", freq="MS")
    months = months[months != "2025-10-01"]  # never collected (shutdown), as in the real CPS
    rows = []
    for _, o in occs.iterrows():
        base = rng.integers(150, 400)
        for m in months:
            post = m >= pd.Timestamp("2022-12-01")
            n = int(base * np.exp(TRUE_EFFECT * o["dv_rating_beta"] * post))
            rows.append(
                pd.DataFrame(
                    {
                        "YEAR": m.year,
                        "MONTH": m.month,
                        "OCC2010": o["OCC2010"],
                        "AGE": rng.integers(16, 65, n),
                        "EMPSTAT": rng.choice([10, 12, 21], n, p=[0.92, 0.03, 0.05]),
                        # varying weights, so a weighting bug cannot hide behind constants
                        "WTFINL": rng.uniform(500, 1500, n),
                        "EARNWEEK2": np.where(
                            rng.random(n) < 0.25, rng.lognormal(6.8, 0.5, n), 999999.99
                        ),
                        "EARNWT": rng.uniform(2000, 6000, n),
                    }
                )
            )
    cps = pd.concat(rows, ignore_index=True)
    # Real earnings in 2010 dollars: nominal / price index (3% inflation a year, plus a
    # month-specific wiggle). NIU rows get a scaled junk value, as an adjusted NIU might.
    price = 1.03 ** (cps["YEAR"] - 2010 + (cps["MONTH"] - 1) / 12)
    cps["EARNWEEK2_CPIU_2010"] = cps["EARNWEEK2"] / price
    # People the pipeline must drop: never-worked unemployed, military, not in LF.
    junk = cps.sample(500, random_state=2).assign(OCC2010=9999, EMPSTAT=22)  # IPUMS code
    mil = cps.sample(200, random_state=3).assign(OCC2010=9830)
    nilf = cps.sample(500, random_state=4).assign(EMPSTAT=32)
    return pd.concat([cps, junk, mil, nilf], ignore_index=True)
