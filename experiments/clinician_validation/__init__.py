"""Validation of ThyClinScore against clinician ratings (Supplementary Table "ThyClinScore and clinician ratings").

Two clinicians rated 270 reports (90 cases, 30 per test set, three reports per case) blind to the method on five
dimensions (1-5, or NA). For every report ThyClinScore is computed from the structured reference and generated reports
with the default parameters (lambda=0.3, eta=0.5) and the calibrated parameters (lambda=0.4, eta=0.7):

- Spearman's rho between ThyClinScore and the mean of the available ratings of each dimension (a report is excluded from
  a dimension only when both ratings are NA), and the mean of the five dimension means;
- inter-rater agreement, ICC(2,1) (two-way, absolute agreement) on the reports rated by both clinicians;
- 95% intervals: 10,000 bootstrap resamples of the cases (seed 42 for each test set), stratified by the number of
  nodules in the reference report, keeping the three reports of a case together; percentile intervals.

The structured reports are in the paper data package (``clinician_validation/structured_pairs.json``). The ratings are
human-subject data available on request (see Data availability); with them the command reproduces the table and
compares every cell with ``paper_table_expected.csv``.

    python -m experiments.cli paper-clinician-validation --structured-pairs PAIRS --ratings RATINGS.csv \\
        --output-dir OUT --expected experiments/clinician_validation/paper_table_expected.csv
"""
