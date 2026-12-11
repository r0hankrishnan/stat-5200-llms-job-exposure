"""Step 2. Download the IPUMS CPS extract and convert it to parquet.

Needs a free IPUMS account and IPUMS_API_KEY in .env (see .env.example). IPUMS builds the
extract on its servers, which takes 20-60 minutes. To re-download an extract that already
exists, pass its number:  uv run python scripts/02_extract.py --id 1

Output: data/raw/cps/ (raw files) and data/derived/cps_person_month.parquet
"""

import sys

from llm_exposure import cps_extract

if __name__ == "__main__":
    cps_extract.main(sys.argv[1:])
