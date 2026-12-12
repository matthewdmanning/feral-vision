"""Analysis of replay_probe outputs.

Modules
-------
reports
    Load pass-1 digest reports into pandas tables and find differing pairs.
values
    Load pass-2 replays; measure pixel, mask and parameter differences.
params
    Compare applied parameters of two replays field by field.
summary
    Collapse per-item tables into per-recipe, per-axis summaries.
plots
    Draw sensitivity heatmaps and example difference figures.
"""
