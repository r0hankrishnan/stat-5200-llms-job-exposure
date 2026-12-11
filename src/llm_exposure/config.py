"""Paths and analysis constants. Every sample choice lives here, in one place.

Each constant is an analysis choice. Codes such as "decision P7" refer to the list of
main analysis choices in README.md.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
CROSSWALKS = RAW / "crosswalks"
CPS_RAW_DIR = RAW / "cps"
DERIVED = DATA / "derived"
PAPER = ROOT / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"

# Derived files
EXPOSURE_FILE = DERIVED / "exposure_occ2010.csv"
CPS_FILE = DERIVED / "cps_person_month.parquet"
PANEL_FILE = DERIVED / "panel_occ_month.parquet"
PANEL_AGE_FILE = DERIVED / "panel_occ_month_age.parquet"

# Exposure measure (Eloundou et al. 2024). beta = share of tasks an LLM could do
# >= 50% faster, counting LLM-powered software at half weight. GPT-4 ratings
# are the main measure; human ratings are the robustness check.
EXPOSURE_MAIN = "dv_rating_beta"
EXPOSURE_ALT = "human_rating_beta"
SCORE_VARS = ["dv_rating_beta", "human_rating_beta", "dv_rating_alpha", "human_rating_alpha"]

# Work from home (Dingel and Neiman 2020): 1 if an O*NET occupation can be done at home.
# Averaged to OCC2010 it is a share. Used as a control (decision P7): Remote x month FE.
# The URL is pinned to a commit so the download never changes under us. Downloaded by
# scripts/01_crosswalk.py into data/derived (data/raw is read-only, rule 6).
TELEWORK = "teleworkable"
TELEWORK_FILE = DERIVED / "dingel_neiman_occupations_workathome.csv"
TELEWORK_URL = (
    "https://raw.githubusercontent.com/jdingel/DingelNeiman-workathome/"
    "3ebab4f646ed45b01162ecd7794f00a518932c53/occ_onet_scores/output/occupations_workathome.csv"
)
# Tech and finance check (decision P8): drop occupations linked to SOC 2010 major group 15
# (computer and mathematical) or minor group 13-2 (financial specialists), where the
# post-2022 hiring slowdown was concentrated.
TECH_FIN_SOC = ("15-", "13-2")
# Broader clusters (decision P10, a check). The main models cluster by occupation, where
# exposure is assigned. Related occupations (e.g. all office support jobs) may share shocks,
# which occupation clusters treat as independent. SOC minor groups (94) and major groups
# (22) nest occupations. 22 clusters is few for clustered SEs, so treat that column with care.
CLUSTER_LEVELS = {
    "OCC2010": "Occupation",
    "soc_minor": "SOC minor group",
    "soc_major": "SOC major group",
}
SOC_GROUPS = ["soc_minor", "soc_major"]

# Sample
FIRST_YEAR = 2015
AGE_MIN, AGE_MAX = 16, 64
POST_START = "2022-12-01"  # first full month after ChatGPT's release (Nov 30, 2022)
# COVID window (PROPOSED): Mar 2020 - Feb 2022 = event quarters -11 to -4, so it never
# splits a release-aligned quarter. Used for shading, robustness drops and detrending.
COVID_START, COVID_END = "2020-03-01", "2022-02-28"
AGE_BINS = [16, 22, 26, 35, 50, 65]  # left-closed: [16,22) [22,26) ...
AGE_LABELS = ["16-21", "22-25", "26-34", "35-49", "50-64"]

# IPUMS codes
EMPLOYED = [10, 12]  # EMPSTAT: at work; has job, not at work
UNEMPLOYED = [21, 22]  # EMPSTAT: unemployed, experienced worker / new worker
# Military codes; unemployed with no prior job. IPUMS codes the latter 9999 ("NIU") in
# this extract (all EMPSTAT=22 rows); 9920 is kept in case other extracts use it.
OCC_NEVER_WORKED = [9920, 9999]
OCC_DROP = list(range(9800, 9831)) + OCC_NEVER_WORKED
EARNWEEK_NIU = 999999.99  # EARNWEEK2 not in universe
# EARNWEEK2 is censored at $2,884.61/week through March 2023; from April 2023 IPUMS reports
# much higher top values (a new topcoding method, changed again April 2024). High-exposure
# occupations are high-paid, so the new method alone raises their mean after release.
# Capping every month at the old value applies the same dollar cap throughout (decision M10).
# It does not censor a constant share: wages rise, so more earners hit it each year, faster
# in high-paid occupations (see share_capped and the median alternative in panel.py).
EARN_TOPCODE = 2884.61
# Real weekly earnings, 2010 dollars (CPI-U). Added in the IPUMS web extract via
# "Adjust monetary values"; optional, since the API extract does not request it.
EARN_REAL = "EARNWEEK2_CPIU_2010"
# IPUMS codes real earnings as missing when it has no CPI-U for the year (all of 2026 in
# extract 1), even where nominal EARNWEEK2 is valid. Treat those as missing, not as income.
EARN_REAL_MISSING = 99999999.99

CPS_VARIABLES = [
    "YEAR",
    "MONTH",
    "CPSIDP",
    "AGE",
    "SEX",
    "EDUC",
    "RACE",
    "HISPAN",
    "STATEFIP",
    "EMPSTAT",
    "LABFORCE",
    "CLASSWKR",
    "OCC2010",
    "WTFINL",
    "EARNWEEK2",
    "EARNWT",
    "UHRSWORKORG",
]
OPTIONAL_VARIABLES = [EARN_REAL]
