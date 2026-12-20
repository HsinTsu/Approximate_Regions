"""Run full-log evaluation, parameter screening or cross-validation."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .config import COST_MODES, PARAMETER_NAMES, dataset_config, load_config, parameter_grid
from .data import FULL_LOG_EVALUATION, PARAMETER_SCREENING, resolve_single_log
from .discovery import ExperimentCache, LogInfo, ModelSpec, event_count, load_runtime_dependencies
from .execution import run_model
from .metrics import MODEL_FIELDS, QUALITY_FIELDS
from .selection import SELECTION_FIELDS, load_selected_models, parameter_tag, select_models
from .utils import ResultStore, complete_run, run_directory, safe_name, successful, write_csv

RESULT_FIELDS = [
    "candidate_id", "dataset", "input_file", "cases", "events", "method",
    "parameter_name", "parameter_value", "violation_cost_fn", "violation_cost_mode",
] + MODEL_FIELDS + QUALITY_FIELDS + ["status", "error"]


def execute_single_log(config, runtime, overwrite=False):
    role = FULL_LOG_EVALUATION if config["evaluation_type"] == "full_log" else PARAMETER_SCREENING
    inputs = {dataset: [resolve_single_log(dataset_config(config, dataset), role,
        Path(config["data_root"]))] for dataset in config["datasets"]}
    run_dir = run_directory(config, runtime, inputs, overwrite)
    store = ResultStore(run_dir / "model_results.csv", RESULT_FIELDS, ["candidate_id"],
        config["output"]["resume"] or overwrite)
    selection_path = run_dir / ("representative_models.csv" if role == FULL_LOG_EVALUATION else "selected_models.csv")
    with tempfile.TemporaryDirectory(prefix="evaluation_") as temporary_dir:
        for dataset, (input_path,) in inputs.items():
            log = runtime.xes_importer.apply(str(input_path))
            dataset_settings = dataset_config(config, dataset)
            temporary_path = Path(temporary_dir) / dataset
            temporary_path.mkdir()
            cache = ExperimentCache(runtime,
                [LogInfo(input_path.name, input_path, log, len(log), event_count(log))], temporary_path)
            evaluation_cache = {}  # Never reuse conformance values across datasets/logs.
            print(f"\nDataset: {dataset}", flush=True)
            for method, parameter, cost_function in parameter_grid(config):
                cost_mode = COST_MODES.get(cost_function, "")
                model_id = method + ("__" + cost_mode if cost_mode else "")
                candidate_id = f"{dataset}__{model_id}__{parameter_tag(parameter)}"
                base = {"candidate_id": candidate_id, "dataset": dataset, "input_file": input_path.name,
                        "cases": len(log), "events": event_count(log), "method": method,
                        "parameter_name": PARAMETER_NAMES[method], "parameter_value": parameter,
                        "violation_cost_fn": cost_function, "violation_cost_mode": cost_mode}
                previous = store.find(base)
                if successful(previous) and not overwrite:
                    print(f"  skip {model_id} {parameter}", flush=True)
                    continue
                model_spec = ModelSpec(model_id, method, PARAMETER_NAMES[method], parameter, cost_function, cost_mode)
                model_path = run_dir / "models" / dataset / f"{safe_name(model_id)}__{parameter_tag(parameter)}.pnml"
                row = run_model(base, model_spec, [0], log, [("", log)], dataset_settings, cache, runtime,
                                config, run_dir, model_path, store, None if overwrite else previous, evaluation_cache)
                print(f"  {model_id} {parameter}: {row['status']} F1={row.get('f1')}", flush=True)
    write_csv(selection_path, SELECTION_FIELDS,
        select_models(store.rows, config["model_selection"]["top_k"], config["evaluation_type"]))
    return run_dir


def execute(config, runtime=None, overwrite=False):
    runtime = runtime or load_runtime_dependencies()
    if config["evaluation_type"] == "cross_validation":
        from .cross_validation import execute_cross_validation
        run_dir = execute_cross_validation(config, runtime, overwrite)
    else:
        run_dir = execute_single_log(config, runtime, overwrite)
    complete_run(run_dir)
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--validate-config", action="store_true", help="Validate without running discovery")
    parser.add_argument("--skip-path-checks", action="store_true", help="Validate schema only")
    parser.add_argument("--overwrite", action="store_true",
        help="Rerun the specified candidates and replace their results")
    args = parser.parse_args(argv)
    if args.skip_path_checks and not args.validate_config:
        parser.error("--skip-path-checks requires --validate-config")
    config = load_config(args.config, check_paths=not args.skip_path_checks)
    if args.validate_config:
        if config["evaluation_type"] == "cross_validation" and not args.skip_path_checks:
            load_selected_models(config)
        print(f"Valid configuration: {args.config}")
        return 0
    print(f"Results: {execute(config, overwrite=args.overwrite)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
