# Autolysis v2 Evaluation Harness

Fixed 18-dataset suite covering clean SaaS data, currency strings (`$`, `₹`, `€`, `AED`), European decimals (`1.234,56`), Indian grouping, merged XLSX headers, title/metadata rows, blank separator & footer total rows, mixed/ambiguous dates, high-null columns, skewed outliers, daily time series, Arabic/Hindi headers, categorical-only data, `<10` rows, and wide 25-column tables.

All datasets are **100% synthetic** (fixed seed `42`, zero PII).

## Usage

```bash
# Offline CI check (0 API calls, 0 cost)
python evals/run_eval.py --dry-run

# Live Gemini check (opt-in only; uses API tokens)
python evals/run_eval.py --live
```

Live mode exits non-zero if the numeric hallucination rate is `>= 2%` or any messy-file EDA run fails.
