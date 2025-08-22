# Experiments

This folder contains scripts and notebooks for running experiments on conditional independence (CI) tests, statistical distance measures, and data cleaning.

---

## 1. Conditional Independence (CI) Test
To run the CI test, use the following command:

```bash
python CI_test.py --test_type CMI --eps 10
```

Arguments:
- `--test_type`: Type of CI test (e.g., CMI).
- `--eps`: Privacy budget parameter.

---

## 2. Conditional Independence (CI) Test
To compute statistical distance, run:

```bash
python wasserstein_dist.py --dist_type w --eps 10
```

Arguments:

- `--dist_type`: Type of distance metric (w = Wasserstein).

- `--eps`: Privacy budget parameter.

---

## 3. Data Cleaning

Results of the data cleaning experiments can be reviewed in:

`data_cleaning.ipynb` → Contains experiment details, preprocessing steps, and evaluation of different data cleaning methods.


Notes

Additional experiments on downstream tasks for fairness will be included in the future.

