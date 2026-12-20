# Approximate Regions: Making Region-Based Process Discovery Practical

This repository implements state-based region discovery with approximate regions and label splitting for discovering accepting Petri nets from XES event logs. It accompanies the master's thesis *Approximate Regions: Making Region-Based Process Discovery Practical*.

## Discovery pipeline

1. Construct a frequency-aware transition system from an event log and isolate self-loops.
2. Discover strict and approximate regions, applying label splitting when required.
3. Select region-derived place candidates.
4. Construct the Petri net, reconstruct retained self-loops and perform model cleanup.
5. Visualize and evaluate the model.

The repository also includes the original pipeline descriptions and controlled toy logs in `data_example/`.

## Setup

Use Python 3.10 (the thesis environment used Python 3.10.12). From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONHASHSEED=0
```

The dependencies are pinned to the thesis environment's runtime versions. Install the Graphviz system executable for Petri net visualization and SVG export. The evaluation timeout mechanism uses POSIX signals; run on macOS, Linux or a suitable Linux environment on Windows.

## Single-model discovery

If you do not already have a local `.env`, copy the example:

```bash
cp .env.example .env
```

Set `XES_PATH` in `.env` to an existing log (for example, one of the files in `data_example/`) and adjust the discovery parameters. Then run:

```bash
python main.py
```

The `.env` file is local and is not committed.

## Evaluation

The evaluation framework compares two variants of the approximate region method (AR-I and AR-W) with Classical Label Splitting (CLS), the Inductive Miner (IM), and the ILP Miner. Unlike main.py, it uses JSON configs and automatically derives input-dependent discovery parameters.

### Prepare event logs

The real-life evaluation datasets are not included. See
[data/README.md](data/README.md) for dataset sources, directory names,
and preprocessing instructions.

```bash
python -m evaluation.data \
    --input path/to/Sepsis_Cases.xes \
    --dataset-name Sepsis_Cases \
    --output-root data/processed \
    --seed 42
```

Preparation writes the cleaned full log, a 20% screening bucket, five 16% CV buckets (approximately), and a preprocessing manifest. Use the original partitions for exact historical CV reproduction.

### Run experiments

```bash
# Full-log evaluation
python -m evaluation.run_evaluation --config evaluation/configs/full_log.json

# Parameter screening, then five-fold cross-validation
python -m evaluation.run_evaluation --config evaluation/configs/parameter_screening.json
python -m evaluation.run_evaluation --config evaluation/configs/cross_validation.json
```

| Experiment | Discovery input | Evaluation input |
| --- | --- | --- |
| Full log | Complete cleaned log | Full log |
| Parameter screening | Bucket 0 | Bucket 0 |
| Cross-validation | Four of buckets 1–5 | Training and held-out logs |

Cross-validation uses the method parameters selected on bucket 0, while input-dependent parameters are derived separately from each training log. Bucket 0 is excluded from all CV folds. To use the historical appendix selections instead of rerunning screening, see [reference/README.md](reference/README.md). The coverage sensitivity configs and smaller Pizza examples are also included.

Results are written to the configured output directory under `<run_name>`. See [evaluation/README.md](evaluation/README.md) for configuration fields, output files, metrics, and resume behavior.

## Tests and reproducibility

```bash
python -m unittest discover -s tests -v
```

The tests verify the evaluation workflow, including data preparation,
parameter selection, result handling, and cross-validation.

The discovery and evaluation workflows have been tested in a clean
Python 3.10.12 environment on macOS using the dependencies specified
in `requirements.txt`.

For reproducibility, use the same event logs, data partitions,
dependency versions, and Python hash seed as in the original experiments.
Results from external miners may vary with execution conditions.

## Project structure

```text
main.py                 Single-model discovery
src/                    Core discovery and Petri net synthesis
data_example/           Controlled toy logs
evaluation/             Evaluation framework and experiment configs
reference/              Historical CV parameter selections
tests/                  Self-contained evaluation smoke tests
data/                   Local evaluation logs and preparation instructions
out/                    Generated results (not tracked)
```
