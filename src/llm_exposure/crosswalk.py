"""Give every IPUMS OCC2010 occupation an LLM exposure score.

Chain of codes:
    O*NET-SOC (8-digit, 2018 SOC basis)   exposure scores live here
      -> SOC 2018 (6-digit)               equal-weight mean over O*NET sub-occupations
      -> SOC 2010 (6-digit)               BLS 2010-to-2018 SOC crosswalk
      -> 2010 Census code (= OCC2010)     Census 2010-code-to-SOC crosswalk

When one Census code links to several SOC 2018 occupations, its score is the
employment-weighted mean (OES May 2021). A SOC 2018 occupation linked to k
Census codes contributes 1/k of its employment to each, so no worker counts twice.

"All other" residual occupations are not rated by O*NET. They get the weighted
mean of their SOC 2010 minor group (first 4 characters, e.g. "43-9") and are
flagged imputed = 1.

Two more columns ride along:
    teleworkable  Dingel and Neiman (2020) work-from-home share. Their O*NET codes are on
                  the 2010 SOC basis, so the chain is O*NET -> SOC 2010 (mean) -> Census,
                  with the same OES weights and the same minor-group fill-in.
    tech_fin      1 if any linked SOC 2010 code is computer/math or financial specialist.
    soc_minor, soc_major   SOC 2010 groups, used only as broader cluster levels.
"""

import urllib.request

import numpy as np
import pandas as pd

from llm_exposure import config as C


def load_scores_soc2018() -> pd.DataFrame:
    onet = pd.read_csv(C.CROSSWALKS / "occ_level.csv")
    onet["soc2018"] = onet["O*NET-SOC Code"].str[:7]
    return onet.groupby("soc2018", as_index=False)[C.SCORE_VARS].mean()


def load_oes_employment() -> pd.DataFrame:
    oes = pd.read_csv(C.CROSSWALKS / "national_May2021_dl.csv", dtype=str)
    oes = oes[oes["O_GROUP"] == "detailed"]
    emp = pd.to_numeric(oes["TOT_EMP"].str.replace(",", ""), errors="coerce")
    return pd.DataFrame({"soc2018": oes["OCC_CODE"], "emp": emp})


def load_links() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (census-to-soc2010 crosswalk, census-to-soc2018 links with scores and weights)."""
    x1018 = pd.read_csv(C.CROSSWALKS / "soc2010_soc2018.csv", dtype=str)[
        ["soc2010", "soc2018"]
    ].drop_duplicates()
    xcen = pd.read_csv(C.CROSSWALKS / "census2010_soc2010_xw.csv", dtype=str)[
        ["census2010", "title", "soc2010"]
    ].drop_duplicates()

    links = xcen.merge(x1018, on="soc2010")[["census2010", "soc2018"]].drop_duplicates()
    links = links.merge(load_scores_soc2018(), on="soc2018", how="left")
    links = links.merge(load_oes_employment(), on="soc2018", how="left")
    links["n_census"] = links.groupby("soc2018")["census2010"].transform("nunique")
    links["w"] = links["emp"] / links["n_census"]
    # Occupations missing from OES (rare) get the median weight instead of being dropped.
    links["w"] = links["w"].fillna(links["w"].median())
    return xcen, links


def _wmean(df: pd.DataFrame, by: str) -> pd.DataFrame:
    def f(g: pd.DataFrame) -> pd.Series:
        out = {v: np.average(g[v], weights=g["w"]) for v in C.SCORE_VARS}
        out["n_soc2018"] = len(g)
        out["emp_oes"] = g["w"].sum()
        return pd.Series(out)

    return df.groupby(by).apply(f, include_groups=False).reset_index()


def fetch_telework() -> None:
    """Download the Dingel-Neiman occupation file once (pinned commit), if it is missing."""
    if C.TELEWORK_FILE.exists():
        return
    print(f"Downloading {C.TELEWORK_URL}")
    C.TELEWORK_FILE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(C.TELEWORK_URL, C.TELEWORK_FILE)


def build_telework(xcen: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Work-from-home share per Census code: census2010, teleworkable, tele_imputed."""
    dn = pd.read_csv(C.TELEWORK_FILE, dtype={"onetsoccode": str})
    dn["soc2010"] = dn["onetsoccode"].str[:7]
    dn = dn.groupby("soc2010", as_index=False)[C.TELEWORK].mean()

    # OES 2021 is in 2018 SOC. Give each SOC 2010 code the employment of its 2018
    # counterparts, split equally when one 2018 code links to several 2010 codes.
    x1018 = pd.read_csv(C.CROSSWALKS / "soc2010_soc2018.csv", dtype=str)[
        ["soc2010", "soc2018"]
    ].drop_duplicates()
    x1018 = x1018.merge(load_oes_employment(), on="soc2018", how="left")
    x1018["emp"] = x1018["emp"] / x1018.groupby("soc2018")["soc2010"].transform("nunique")
    emp2010 = x1018.groupby("soc2010", as_index=False)["emp"].sum(min_count=1)

    links = xcen[["census2010", "soc2010"]].drop_duplicates()
    links = links.merge(dn, on="soc2010", how="left").merge(emp2010, on="soc2010", how="left")
    links["w"] = links["emp"] / links.groupby("soc2010")["census2010"].transform("nunique")
    links["w"] = links["w"].fillna(links["w"].median())
    links["minor"] = links["soc2010"].str[:4]

    def wmean(g: pd.DataFrame) -> float:
        g = g.dropna(subset=[C.TELEWORK])
        return np.average(g[C.TELEWORK], weights=g["w"]) if len(g) else np.nan

    out = links.groupby("census2010").apply(wmean, include_groups=False).rename(C.TELEWORK)
    out = out.reset_index()
    by_minor = links.groupby("minor").apply(wmean, include_groups=False)
    first_minor = links.drop_duplicates("census2010").set_index("census2010")["minor"]
    out["tele_imputed"] = out[C.TELEWORK].isna().astype(int)
    out[C.TELEWORK] = out[C.TELEWORK].fillna(out["census2010"].map(first_minor).map(by_minor))
    if verbose:
        print(
            f"Telework: {len(out)} Census codes, {out['tele_imputed'].sum()} filled from "
            f"minor group, {out[C.TELEWORK].isna().sum()} still missing"
        )
    return out


def soc_groups(xcen: pd.DataFrame) -> pd.DataFrame:
    """SOC 2010 minor group ("43-9") and major group ("43") of each Census code.

    Used only as broader cluster levels for standard errors (decision P10). Clusters must
    nest occupations, so a Census code whose SOC links span two groups would be a problem;
    with the 2010 crosswalk none do, and the assert keeps it that way.
    """
    g = xcen[["census2010", "soc2010"]].drop_duplicates()
    g = g.assign(soc_minor=g["soc2010"].str[:4], soc_major=g["soc2010"].str[:2])
    n = g.groupby("census2010")[["soc_minor", "soc_major"]].nunique()
    assert (n == 1).all().all(), "a Census code links to SOC codes in different groups"
    return g.drop_duplicates("census2010")[["census2010", "soc_minor", "soc_major"]]


def build_exposure(verbose: bool = True) -> pd.DataFrame:
    xcen, links = load_links()
    scored = links.dropna(subset=[C.EXPOSURE_MAIN])

    expo = _wmean(scored, "census2010")
    expo["imputed"] = 0

    # Fill "all other" codes from their SOC 2010 minor group.
    missing = xcen[~xcen["census2010"].isin(expo["census2010"])].copy()
    missing["minor"] = missing["soc2010"].str[:4]
    s = scored.merge(xcen[["census2010", "soc2010"]], on="census2010")
    s["minor"] = s["soc2010"].str[:4]
    fill = _wmean(s[s["minor"].isin(missing["minor"])], "minor")
    fill = missing[["census2010", "minor"]].drop_duplicates().merge(fill, on="minor")
    fill = fill.drop(columns="minor").assign(n_soc2018=0, emp_oes=np.nan, imputed=1)

    expo = pd.concat([expo, fill], ignore_index=True)
    expo.insert(0, "OCC2010", expo["census2010"].astype(int))
    titles = xcen.drop_duplicates("census2010")[["census2010", "title"]]
    expo = expo.merge(titles, on="census2010").sort_values("OCC2010").reset_index(drop=True)

    expo = expo.merge(build_telework(xcen, verbose), on="census2010", how="left")
    socs = xcen.groupby("census2010")["soc2010"].apply(
        lambda s: int(s.str.startswith(C.TECH_FIN_SOC).any())
    )
    expo["tech_fin"] = expo["census2010"].map(socs).fillna(0).astype(int)
    expo = expo.merge(soc_groups(xcen), on="census2010", how="left", validate="one_to_one")

    assert expo["OCC2010"].is_unique, "duplicate OCC2010 codes"
    assert expo[["soc_minor", "soc_major"]].notna().all().all(), "code without a SOC group"
    assert expo[C.EXPOSURE_MAIN].between(0, 1).all(), "exposure outside [0, 1]"

    if verbose:
        n_cen = xcen["census2010"].nunique()
        print(f"Census codes in crosswalk: {n_cen}")
        print(f"Codes with a score:        {len(expo)} ({expo['imputed'].sum()} imputed)")
        print(f"SOC 2018 codes not in OES: {links.loc[links['emp'].isna(), 'soc2018'].nunique()}")
        r = expo[C.EXPOSURE_MAIN].corr(expo[C.EXPOSURE_ALT])
        print(f"Corr(GPT-4 beta, human beta): {r:.3f}")
        r = expo[C.EXPOSURE_MAIN].corr(expo[C.TELEWORK])
        print(f"Corr(GPT-4 beta, telework) across codes: {r:.3f}")
        print(f"Tech/finance codes: {expo['tech_fin'].sum()}")
        print(
            f"SOC groups (cluster levels): {expo['soc_minor'].nunique()} minor, "
            f"{expo['soc_major'].nunique()} major"
        )
        cols = ["OCC2010", "title", C.EXPOSURE_MAIN]
        print("\nMost exposed:\n", expo.nlargest(8, C.EXPOSURE_MAIN)[cols].to_string(index=False))
        print("\nLeast exposed:\n", expo.nsmallest(8, C.EXPOSURE_MAIN)[cols].to_string(index=False))
    return expo


def main() -> None:
    C.DERIVED.mkdir(parents=True, exist_ok=True)
    fetch_telework()
    expo = build_exposure()
    expo.to_csv(C.EXPOSURE_FILE, index=False)
    print(f"\nWrote {C.EXPOSURE_FILE.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
