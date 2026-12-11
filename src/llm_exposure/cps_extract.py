"""Download IPUMS CPS basic monthly samples (January 2015 to the latest month).

One-time setup:
    1. Register (free) at https://cps.ipums.org and create an API key at
       https://account.ipums.org/api_keys
    2. Put it in a .env file at the repo root (git-ignored):   IPUMS_API_KEY=...

Usage:
    uv run python scripts/02_extract.py          # submit, wait, download, convert
    uv run python scripts/02_extract.py --id 12  # convert extract 12: uses the raw files in
                                                 # data/raw/cps/ if present (no API key
                                                 # needed), otherwise downloads them

IPUMS builds the extract on its servers; expect 20-60 minutes. The raw files
(several GB) go to data/raw/cps/ and are git-ignored. The output is one parquet
file with people aged 16-64.
"""

import argparse
import os
import re

import pandas as pd
from dotenv import load_dotenv
from ipumspy import IpumsApiClient, MicrodataExtract, readers

from llm_exposure import config as C

SAMPLE_PATTERN = re.compile(r"^cps(\d{4})_(\d{2})b$")  # basic monthly, e.g. cps2015_01b


def monthly_samples(client: IpumsApiClient) -> list[str]:
    info = client.get_all_sample_info("cps")
    ids = [s for s in info if (m := SAMPLE_PATTERN.match(s)) and int(m[1]) >= C.FIRST_YEAR]
    # October 2025 was never collected (federal shutdown), so it will not appear.
    return sorted(ids)


def build_extract(samples: list[str]) -> MicrodataExtract:
    extract = MicrodataExtract(
        collection="cps",
        samples=samples,
        variables=C.CPS_VARIABLES,
        description="STAT 5200: LLM exposure and employment",
    )
    # Ask IPUMS for EARNWEEK2 in 2010 dollars too (EARNWEEK2_CPIU_2010), as the web
    # extract's "Adjust monetary values" did for extract 1. Step 4 reports it.
    extract.adjust_monetary_values("EARNWEEK2")
    return extract


def submit(client: IpumsApiClient) -> int:
    samples = monthly_samples(client)
    print(f"Requesting {len(samples)} monthly samples: {samples[0]} to {samples[-1]}")
    extract = build_extract(samples)
    client.submit_extract(extract)
    print(f"Submitted extract {extract.extract_id}; waiting (this can take a while)...")
    client.wait_for_extract(extract)
    return extract.extract_id


def download(client: IpumsApiClient, extract_id: int) -> None:
    C.CPS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    client.download_extract(extract_id, collection="cps", download_dir=C.CPS_RAW_DIR)


def raw_files_present(extract_id: int) -> bool:
    stem = f"cps_{extract_id:05d}"
    has_ddi = (C.CPS_RAW_DIR / f"{stem}.xml").exists()
    return has_ddi and any(C.CPS_RAW_DIR.glob(f"{stem}.dat*"))


def convert(extract_id: int) -> pd.DataFrame:
    """Read the fixed-width file in chunks, keep ages 16-64, save one parquet file."""
    stem = f"cps_{extract_id:05d}"
    ddi = readers.read_ipums_ddi(C.CPS_RAW_DIR / f"{stem}.xml")
    data_path = next(C.CPS_RAW_DIR.glob(f"{stem}.dat*"))
    available = {v.name for v in ddi.data_description}
    wanted = C.CPS_VARIABLES + C.OPTIONAL_VARIABLES
    missing = [v for v in C.CPS_VARIABLES if v not in available]
    if missing:
        raise SystemExit(f"Extract is missing required variables: {missing}")
    subset = [v for v in wanted if v in available]
    print(f"Optional variables present: {[v for v in C.OPTIONAL_VARIABLES if v in available]}")
    parts = []
    for chunk in readers.read_microdata_chunked(ddi, data_path, subset=subset, chunksize=2_000_000):
        parts.append(chunk[chunk["AGE"].between(C.AGE_MIN, C.AGE_MAX)])
    cps = pd.concat(parts, ignore_index=True)
    C.DERIVED.mkdir(parents=True, exist_ok=True)
    cps.to_parquet(C.CPS_FILE, index=False)

    print(f"Person-month rows (ages {C.AGE_MIN}-{C.AGE_MAX}): {len(cps):,}")
    months = cps.groupby("YEAR")["MONTH"].nunique()
    print("Months per year (expect 12; 2025 has 11):\n", months.to_string())
    return cps


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", type=int, help="existing extract number to convert or re-download")
    args = p.parse_args(argv)

    if args.id and raw_files_present(args.id):
        print(f"Raw files for extract {args.id} found in {C.CPS_RAW_DIR}; converting them.")
        convert(args.id)
        return

    load_dotenv(C.ROOT / ".env")
    key = os.environ.get("IPUMS_API_KEY")
    if not key:
        raise SystemExit("IPUMS_API_KEY not set. Add it to .env (see .env.example).")
    client = IpumsApiClient(key)

    extract_id = args.id or submit(client)
    download(client, extract_id)
    convert(extract_id)


if __name__ == "__main__":
    main()
