# GSM8K training and development split

The 7,025 training and 446 development questions of the paper, drawn from the GSM8K training set
(`openai/gsm8k`, `main`) with seed 20260909 and a 6% development fraction. `scripts/data/splits.py`
reads them as `historical_train` and `development`; the test set is the full GSM8K test set.
Rows are `{"question", "answer_value"}` in the original order.
