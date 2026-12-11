# LLM Exposure and U.S. Employment After ChatGPT

Did occupations more exposed to large language models lose employment, or see earnings
change, after ChatGPT's release on November 30, 2022? Were workers aged 22-25 hit harder?

**Design.** Difference-in-differences, quarterly event study and a triple difference (young
vs. older workers in the same occupation) on occupation x month cells built from IPUMS CPS
basic monthly data, January 2015 to October 2026, with occupational exposure scores from
Eloundou et al. STAT 5200 (Applied Econometrics) final project.

**Paper:** [`paper/main.pdf`](paper/main.pdf).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), GNU make, a TeX distribution with `latexmk`
(e.g. MacTeX or TeX Live), and a free [IPUMS CPS](https://cps.ipums.org) account.

```bash
git clone https://github.com/r0hankrishnan/stat-5200-llms-job-exposure.git
cd stat-5200-llms-job-exposure
uv sync                     # Python environment (version pinned in .python-version)
cp .env.example .env        # then add your IPUMS API key
make test                   # optional: tests on synthetic data (about 30 seconds)
make all                    # every step below, in order; submits a new CPS extract
```

If you already have the raw files of an extract in `data/raw/cps/` (the paper used
`cps_00001.xml` and `cps_00001.dat.gz`), run `make all EXTRACT=1` instead. Step 2 then
converts those files without contacting IPUMS, and no API key is needed.

`make all` only reruns steps whose inputs changed. Each step is also a plain script:

| Step | Script | Output | Time |
|---|---|---|---|
| 1. Exposure crosswalk | `scripts/01_crosswalk.py` | `data/derived/exposure_occ2010.csv` (exposure, work-from-home share, tech/finance flag); downloads the Dingel-Neiman file once | seconds |
| 2. CPS download | `scripts/02_extract.py` | `data/raw/cps/`, `data/derived/cps_person_month.parquet` | 20-60 min (IPUMS builds the extract) |
| 3. Panels | `scripts/03_panel.py` | `data/derived/panel_occ_month*.parquet` | about 1 min |
| 4. Results | `scripts/04_results.py` | `paper/tables/*.tex` (incl. `macros.tex`), `paper/figures/*.pdf`, `data/derived/results.json` | under 1 min |
| 5. Paper | `scripts/05_paper.py` | `paper/main.pdf` | seconds |

Step 2 submits a new extract with the variables in `src/llm_exposure/config.py`, and asks
IPUMS for weekly earnings in 2010 dollars as well (`EARNWEEK2_CPIU_2010`). To use an extract
you already built instead, run `uv run python scripts/02_extract.py --id N` (or
`make all EXTRACT=N`): it converts the raw files if they are in `data/raw/cps/` and
downloads them otherwise.
Because IPUMS adds months over time, a new extract may extend past October 2026; the paper
used extract 1 (`cps_00001`, 141 monthly samples, January 2015 to October 2026, with
October 2025 never collected because of the government shutdown).

Other targets: `make data` (steps 1-3), `make results`, `make paper`, `make lint`, and
`make clean`, which deletes generated outputs but never raw data or the CPS download.

## Where things live

```
scripts/            numbered entry points, one per step (run by the Makefile)
src/llm_exposure/   the library the scripts call:
                      config.py       every path, sample choice and code list
                      crosswalk.py    exposure scores -> OCC2010
                      cps_extract.py  IPUMS API download and conversion
                      panel.py        person-months -> occupation x month (x age) cells
                      models.py       DiD, event study, triple difference (pyfixest)
                      results.py      tables, figures and number macros for the paper
tests/              synthetic CPS with a planted effect; checks the code recovers it
data/raw/           committed inputs (crosswalks); CPS microdata is git-ignored
data/derived/       pipeline outputs (parquet git-ignored)
paper/              LaTeX source and bibliography (references.bib); tables/ and figures/
                    are written by scripts/04_results.py
```

No number in the paper is typed by hand: the text uses macros from `paper/tables/macros.tex`,
which step 4 writes.

## Main analysis choices

Every constant behind these choices is in `src/llm_exposure/config.py`. Code comments refer
to them by code (for example "decision P7").

| Code | Choice | Why |
|---|---|---|
| Sample | CPS basic monthly, January 2015 on; ages 16-64; civilian labor force; unemployed people keep their last occupation; never-worked unemployed and military dropped | Monthly, public and large. Keeping the unemployed in their last occupation lets unemployment be measured by occupation |
| Treatment | GPT-4 exposure score (Eloundou et al., `dv_rating_beta`) times post, with post starting December 2022 | December 2022 is the first full month after the November 30 release. Human ratings are a robustness check |
| Model | Occupation x month cells; occupation and month fixed effects; cells weighted by 2019 occupation employment; standard errors clustered by occupation | Exposure is assigned by occupation. Weights fixed before COVID and the release, so estimates describe the average worker |
| M7 | Age test: triple difference, ages 22-25 vs 26-64 in the same occupation and quarter | Occupation x quarter fixed effects remove shocks that hit every age in an occupation |
| M10 | Earnings: the cell median of weekly earnings is the main measure; the mean capped at $2,884.61 is a check | IPUMS changed the earnings topcode in April 2023 and April 2024, which fakes a raise in high-paid occupations |
| M11 | The quarterly event study is the headline; the pooled DiD is a summary shown next to placebo dates | The event study shows pre-trends instead of averaging them into one number |
| P1 | COVID window March 2020 to February 2022 | Covers the collapse and recovery without splitting a release-aligned quarter |
| P5 | Placebo release dates December 2018, 2019, 2020 and 2021 | One placebo free of COVID, three that show what COVID does to the design |
| P7 | Work-from-home share (Dingel and Neiman) x month dummies as a control | Exposed jobs are remote-able jobs, and COVID treated those differently |
| P8 | Drop computer, mathematical and financial occupations as a check | The post-2022 junior hiring freeze was concentrated there |
| P9 | Joint pre-trend test: Wald statistic over the 23 pre-release quarters outside COVID, divided by 23, against F(23, clusters - 1) | The joint version of the t(G-1) test used for single coefficients |
| P10 | Standard errors also clustered by SOC minor group (94) and major group (22) | Related occupations may share shocks |

## Exposure crosswalk

Exposure scores are at the O*NET-SOC level (2018 SOC). They are mapped to IPUMS `OCC2010`
(2010 Census codes) through SOC 2010:

1. O*NET-SOC to 6-digit SOC 2018: equal-weight mean over O*NET sub-occupations.
2. SOC 2018 to SOC 2010 (BLS crosswalk), then SOC 2010 to 2010 Census codes (Census crosswalk).
3. Where a Census code links to several SOC 2018 occupations: employment-weighted mean
   (OES May 2021); an occupation linked to *k* Census codes contributes 1/*k* of its employment
   to each.
4. 14 "all other" residual codes, which O*NET does not rate, take their SOC minor-group mean
   and are flagged `imputed`.

Result: all 535 codes scored; GPT-4 and human ratings correlate at 0.89.

## Data sources and licenses

Only public-domain or openly licensed inputs are committed. The CPS microdata and the
work-from-home file are not, and the pipeline downloads them.

| Data | File in this repo | How to get it | Original source | License | Cited as |
|---|---|---|---|---|---|
| CPS monthly microdata, Jan 2015 to Oct 2026 | not committed (`data/raw/cps/`) | Step 2 downloads it through the IPUMS API. Needs a free [IPUMS CPS](https://cps.ipums.org) account and an [API key](https://account.ipums.org/api_keys) in `.env` | IPUMS CPS, University of Minnesota | [IPUMS terms of use](https://www.ipums.org/about/terms): no redistribution without permission; cite the data | `ipums` |
| LLM exposure scores (Eloundou et al. 2023) | `data/raw/crosswalks/occ_level.csv` | committed | [openai/GPTs-are-GPTs](https://github.com/openai/GPTs-are-GPTs), `data/` | MIT (notice below) | `eloundou2023` |
| OES employment, May 2021 | `data/raw/crosswalks/national_May2021_dl.csv` | committed | BLS [Occupational Employment and Wage Statistics](https://www.bls.gov/oes/tables.htm), copy shipped in openai/GPTs-are-GPTs | U.S. government work, public domain | `bls_oews2021` |
| SOC 2010 to SOC 2018 crosswalk | `data/raw/crosswalks/soc2010_soc2018.csv` | committed | BLS [SOC crosswalks](https://www.bls.gov/soc/2018/crosswalks.htm), CSV from [danielruss/codingsystems](https://github.com/danielruss/codingsystems) | U.S. government work, public domain | `bls_soc2018` |
| Census 2010 occupation to SOC 2010 crosswalk | `data/raw/crosswalks/census2010_soc2010_xw.csv` | committed | Census Bureau [occupation code lists](https://www.census.gov/topics/employment/industry-occupation/guidance/code-lists.html), CSV from danielruss/codingsystems | U.S. government work, public domain | `census_occ2010` |
| Work-from-home classification (Dingel and Neiman 2020) | not committed (`data/derived/`) | Step 1 downloads it from [jdingel/DingelNeiman-workathome](https://github.com/jdingel/DingelNeiman-workathome), pinned to commit `3ebab4f` | Dingel and Neiman | GPL-3.0 | `dingel2020`, `dingel2020data` |
| O*NET task data (underlies both scores) | not used directly | not needed | [O*NET](https://www.onetcenter.org/database.html), National Center for O*NET Development | [CC BY 4.0](https://www.onetcenter.org/license_db.html): attribution | `onet` |

Citation keys refer to `paper/references.bib`.

Everything else under `data/derived/` and `paper/` is output of this code. Committed outputs
(`exposure_occ2010.csv`, `results.json`, tables and figures) contain only occupation-level
scores and aggregate estimates, with no CPS records.

CPS citation: the paper cites IPUMS CPS Version 14.0 (doi:10.18128/D030.V14.0), the
citation given in the extract's codebook (`cps_00001.xml`). A new extract may come from a
later version; use the citation in its codebook.

### MIT license for `occ_level.csv` and `national_May2021_dl.csv` (openai/GPTs-are-GPTs)

```
Copyright (c) 2024 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## AI use

Per the course policy, an AI assistant (Claude) was used as a tutor, search engine, and debugger/coding assistant:
to explain methods, test pipeline code under my direction, explain bugs, audit my logic and analysis.
All analysis decisions are mine.
