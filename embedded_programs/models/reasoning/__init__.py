"""Reasoning hybrid GPT-2 model wrappers.

Four hybrid models share a common architecture: GPT-2 with layer 6 replaced by
a custom block that injects an embedded reasoning program during the forward
pass.  Each variant differs in its answer space, context fields, and logit
boosting strategy.  For the Phase 1 baseline, use ``BaselineGPT2LM`` from
``models.baseline``.
"""
