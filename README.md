# Scaling Recursive Self-Improvement with Version Routing

A self-improvement loop writes many versions of its instructions and ships only the best one. Version routing keeps them all and sends each question to the version predicted to answer it best, with the same scored answers and one model call per question. In 11 pools of up to 493 versions it ends 6.0 points ahead of one winner (95% CI 5.0 to 7.0).

`main.pdf` is the paper and `main.tex` its source, in ICML 2027 style.

## Build

`latexmk -pdf -outdir=build main.tex` builds the paper from this repository alone.

To recompute the numbers, run `embed.py`, `study1_search.py` to `study7_checks.py`, `stats.py`, `robustness.py`, `theorem2.py`, `explanations.py`, `tables.py`, `figures.py` and `fig_schematic.py` in `analysis/`. They read records of the runs that are not in this repository.

## Checks

Every number in the text is written as `\val{shown}{key}` or `\ci{low}{high}{key}`. `python analysis/check_text.py` compares each one with the JSON files in `generated/`, lists any number without a source, and tests the reasons that the text gives. `pytest tests` checks the method, the theorems, the reasons, the intervals and the text, and needs the records.
