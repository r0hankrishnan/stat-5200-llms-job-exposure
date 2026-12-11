"""Step 1. Map exposure scores (2018 SOC) to CPS occupation codes (OCC2010).

Input:  data/raw/crosswalks/*  (committed)
Output: data/derived/exposure_occ2010.csv
"""

from llm_exposure import crosswalk

if __name__ == "__main__":
    crosswalk.main()
