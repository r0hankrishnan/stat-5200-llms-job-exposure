"""Step 3. Collapse person-months to occupation x month (and x age group) cells.

Output: data/derived/panel_occ_month.parquet, data/derived/panel_occ_month_age.parquet
"""

from llm_exposure import panel

if __name__ == "__main__":
    panel.main()
