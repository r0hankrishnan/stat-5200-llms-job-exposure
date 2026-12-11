"""Step 4. Fit every model and write the paper's tables, figures and number macros.

Output: paper/tables/*.tex (including macros.tex), paper/figures/*.pdf,
        data/derived/results.json (every number, in one file)
"""

from llm_exposure import results

if __name__ == "__main__":
    results.main()
