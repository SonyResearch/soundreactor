# Tests

Use the [shared environment](../../docker/README.md) and run from the repository root:

```bash
python docker/verify_environment.py
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

CPU tests do not require model weights or datasets. For GPU execution, follow the
[training](../training/README.md) and [inference](../inference/README.md) guides.

Reference results: [validation report](REPORT.md), [structured results](results.json),
and [benchmark measurements](benchmarks.csv).
