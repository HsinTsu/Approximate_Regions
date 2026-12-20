# Event logs

Raw and processed event logs are intentionally not distributed with this code package. Obtain the datasets used in the thesis separately, subject to their own access and reuse terms. The exact original download URLs, release versions and historical partition seed for the five datasets have not been independently established in this package; confirm these against the original experiment archive before claiming reproduction of the published numbers.

The following table lists the original dataset sources and the corresponding directory names expected by the evaluation configurations under data/processed/.

| Dataset | Directory name | Source |
| --- | --- | --- |
| Hospital Billing | `Hospital_Billing` | [4TU.ResearchData](https://doi.org/10.4121/uuid:76c46b83-c930-4798-a1c9-4be94dfeb741) |
| Loan Application | `Loan_Application_Process` | [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) |
| Road Traffic Fine Management | `Road_Traffic_Fine_Management_Process` | [4TU.ResearchData](https://doi.org/10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5) |
| Sepsis Cases | `Sepsis_Cases` | [4TU.ResearchData](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460) |
| Volvo IT Incident and Problem Management | `Volvo_IT_incident_and_problem_management` | [BPI Challenge 2013 – Incidents](https://doi.org/10.4121/uuid:500573e6-accc-4b0c-9576-aa5468b10cee) |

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
