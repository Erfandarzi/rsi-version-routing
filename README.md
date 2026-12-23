# Scaling Recursive Self-Improvement with Version Routing

<img src="figures/fig_rescue.png" width="560" alt="Above, the usual way: the winner is kept and five experts go to the bin, with 53.3% of the questions answered correctly. Below, version routing: the five experts, for people, places, numbers, things and descriptions, are taken back and answer their own questions, with 59.3% answered correctly.">

A self-improvement loop writes many versions of its instructions and ships only the best one. Version routing keeps them all and sends each question to the version predicted to answer it best, with the same scored answers and one model call per question. In 11 pools of up to 493 versions it ends 6.0 points ahead of one winner (95% CI 5.0 to 7.0), and 3.6 of these points come from versions that never held the best score.

`main.pdf` is the paper and `main.tex` its source, in ICML 2027 style.

## Build

`latexmk -pdf -outdir=build main.tex` builds the paper from this repository alone. The copy here, `main.pdf`, was built with `-usepretex='\def\publiccopy{1}'`, which only changes the notice on the first page.

To recompute the numbers, run `embed.py`, `study1_search.py` to `study9_short.py`, `stats.py`, `robustness.py`, `theorem2.py`, `explanations.py`, `tables.py`, `figures.py`, `fig_method.py` and `fig_rescue.py` in `analysis/`. They read records of the runs that are not in this repository, from the folder in `RSI_RECORDS`.

## Checks

Every number in the text is written as `\val{shown}{key}` or `\ci{low}{high}{key}`. `python analysis/check_text.py` compares each one with the JSON files in `generated/`, lists any number without a source, and tests the reasons that the text gives. `pytest tests` checks the method, the theorems, the reasons, the intervals, Figure 1 and the text, and needs the records.
