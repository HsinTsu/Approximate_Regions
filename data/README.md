# Event logs

Raw and processed event logs are intentionally not distributed with this code package. Obtain the datasets used in the thesis separately, subject to their own access and reuse terms. The exact original download URLs, release versions and historical partition seed for the five datasets have not been independently established in this package; confirm these against the original experiment archive before claiming reproduction of the published numbers.

The full-log and screening configurations expect the following directory names under `data/processed/`:

| Dataset | Directory name |
| --- | --- |
| Hospital Billing | `Hospital_Billing` |
| Loan Application | `Loan_Application_Process` |
| Road Traffic Fine Management | `Road_Traffic_Fine_Management_Process` |
| Sepsis Cases | `Sepsis_Cases` |
| Volvo IT Incident and Problem Management | `Volvo_IT_incident_and_problem_management` |

From the repository root, for each XES file run:

```bash
python -m evaluation.data \
    --input path/to/original.xes \
    --dataset-name Sepsis_Cases \
    --output-root data/processed \
    --seed 42
```

The dataset name must match the configuration. Seed 42 is the original preparation script's default and the Pizza regression seed; use the historical experiment seed and exact source trace ordering to reproduce the original partition. The output contains `full_log.xes`, `bucket_0.xes`, `bucket_1.xes` through `bucket_5.xes`, and `preprocessing_manifest.json`. Full-log discovery uses the complete cleaned log, screening uses bucket 0, and cross-validation uses buckets 1–5. The split is random at trace level, not stratified.

The `pizza_*.json` configurations are optional smaller integration examples requiring a separately obtained Pizza log prepared with dataset name `pizza-log`. They are not thesis parameter grids. The public smoke tests create synthetic logs in temporary directories, requiring no downloaded dataset.
