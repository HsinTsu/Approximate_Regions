# Evaluation

Run commands from the repository root. `run_evaluation.py` is the entry point for all experiment types; `data.py` prepares and resolves the input logs. The core region discovery and synthesis functions are shared with `main.py`.

## Configurations

| Config | Purpose |
| --- | --- |
| `full_log.json` | Full-log evaluation (30 configurations per dataset) |
| `parameter_screening.json` | Screening on bucket 0 (30 configurations per dataset) |
| `cross_validation.json` | Five-fold CV on buckets 1–5 |
| `coverage_0.7.json`, `coverage_1.json` | Coverage sensitivity at violation threshold 0.10; coverage 0.85 is in the main grid |
| `pizza_full_log.json`, `pizza_screening.json`, `pizza_cv.json` | Smaller integration examples for a separately prepared Pizza log |

All configs are in `evaluation/configs/`. A config can be copied and modified to select datasets, methods or parameters. Use a distinct `run_name` for a new experiment. Paths are relative to the JSON file's location.

| Field | Meaning |
| --- | --- |
| `evaluation_type` | `full_log`, `parameter_screening`, or `cross_validation` |
| `run_name` | Output subdirectory name |
| `data_root`, `datasets` | Root of the processed log directories and their names |
| `methods` | Methods and parameter grids (AR `thresholds` and `violation_cost_functions`, IM `noise_thresholds`, ILP `alpha_values`; CLS has no parameter) |
| `automatic_parameters` | TS abstraction, window quantile and frequency thresholds |
| `timeouts` | Discovery, fitness and precision limits in seconds (`null` disables a limit) |
| `output` | Result directory, `resume`, `save_models` (PNML), `save_plots` (SVG; single-log only) |
| `model_selection.top_k` | Maximum selected candidates per method/cost variant (single-log only) |
| `screening_results_file` | Selection CSV for CV instead of a parameter grid |

`violation_cost_violating_freq_no_main` corresponds to AR-I and `violation_cost_violating_freq` to AR-W. Window length is the higher trace-length quantile. The absolute loop, splitting and crossing thresholds use the configured coefficients times the mean business-label frequency, rounded and floored at one. CV derives these input-dependent values on each training log while keeping the screened method parameters fixed.

Single-log model selection ranks successful candidates by decreasing F1, smaller model size (places plus transitions), and the predefined parameter ordering. Full-log selects one representative per method/cost variant; parameter screening retains up to three for the formal CV config. CLS is parameter-free. The historical selection CSV is described in [reference/README.md](../reference/README.md).

Validate a config and its input paths without running discovery:

```bash
python -m evaluation.run_evaluation --config evaluation/configs/full_log.json --validate-config
```

Add `--skip-path-checks` for schema-only validation. The current loader expects the preprocessing manifest and all XES files declared in it, even for full-log-only evaluation (see [data/README.md](../data/README.md)).

## Outputs

Results are written under the configured output directory and run name.

| File | Content |
| --- | --- |
| `model_results.csv` | Per-configuration full-log or screening results |
| `representative_models.csv` | Selected full-log representatives |
| `selected_models.csv` | Parameter screening ranks for CV |
| `outer_fold_results.csv` | Per-model, per-fold train/test results |
| `aggregate_results.csv` | CV means, sample standard deviations and valid counts |
| `selected_parameters.csv`, `fold_manifest.csv` | CV parameter and fold records |
| `run_context.json`, `configs/` | Input/source hashes, environment and effective settings |
| `models/` | Optional PNML and SVG exports |

### Metrics

| Metric group | Meaning |
| --- | --- |
| `raw_ts_states/arcs` | TS before self-loop isolation |
| `original_ts_states/arcs` | TS after isolation, before discovery |
| `final_ts_states/arcs` | TS after label splitting |
| `retained_self_loops` | Number of retained loop arcs, not total frequency |
| `strict_regions`, `approximate_regions` | Returned minimal strict regions and accepted approximate regions before place selection |
| `place_candidates`, `final_split_labels` | Region-derived candidates and all final TS labels (not only newly split labels) |
| `places`, `total_transitions`, `arcs` | Final Petri net complexity; transitions include technical and invisible transitions |
| `fitness`, `precision`, `f1` | Average trace alignment fitness, alignment precision and harmonic mean |
| `*_gap` | Signed training minus test quality measure |
| `*_n`, `*_mean`, `*_sd` | Valid sample count, mean and sample SD (zero for singleton) |
| `derived_window`, frequency thresholds | Input-dependent discovery parameters |
| `*_seconds`, `*_reused` | Stage runtimes and reuse indicators |

AR-specific structural fields are empty for methods without TS/regions. Missing measures are blank, not zero. CV aggregates each available measure separately; valid counts can differ across measures. CLS uses zero effective crossing thresholds. Full-log discovery timeout includes TS construction; CV constructs the TS before the discovery timeout. When conformance is reused across candidates, new computation time is zero.

## Resume

Completed component results are written to CSV. Status `ok` denotes a complete result; `partial`, `failed`, and `running` record incomplete cases with separate discovery, fitness and precision status fields. With `output.resume=true`, rerun the same command to skip successful configurations and retry incomplete ones. `--overwrite` reruns specified configurations and replaces their results. Use a new `run_name` if source, input, relevant environment or scientific settings change. Do not mix the original raw CSV schema into these runs. CV requires a completed screening selection or the historical CSV.
