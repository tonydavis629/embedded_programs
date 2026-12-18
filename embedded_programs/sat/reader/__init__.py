"""Single-forward-pass parallel coordinate extractor for SATBench.

Reads each condition's clause directly from one forward pass (no autoregressive program
generation), feeding the existing first-appearance numbering + compiled DPLL. Built after
the Phase-0 probe showed per-condition clause information is length-flat in a single pass
(report ``reports/20260601_210309_sat_coord_extraction_probe.md``).
"""
