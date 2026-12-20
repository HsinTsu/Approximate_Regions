"""Five-fold generalisation evaluation with fixed bucket-0 parameters."""
from __future__ import annotations

import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from .config import dataset_config
from .data import resolve_cv_folds
from .discovery import ExperimentCache, LogInfo, event_count
from .execution import run_model
from .metrics import MODEL_FIELDS, QUALITY_FIELDS, gap
from .selection import SELECTION_FIELDS, load_selected_models, parameter_tag
from .utils import ResultStore, number, run_directory, safe_name, successful, write_csv

FOLD_FIELDS = [
    "dataset", "outer_fold", "model_id", "selection_rank", "method", "parameter_name",
    "selected_parameter", "violation_cost_fn", "violation_cost_mode", "train_buckets",
    "test_bucket", "train_cases", "train_events", "test_cases", "test_events",
] + MODEL_FIELDS + [prefix + field for prefix in ("train_", "test_") for field in QUALITY_FIELDS] + ["fitness_gap",
    "precision_gap", "f1_gap", "status", "error"]
# Detailed effective parameters and raw TS statistics remain in the fold CSV.
# Aggregate only model quality, main structural diagnostics and stage runtimes.
AGGREGATE_METRICS = [
    prefix + field for prefix in ("train_", "test_")
    for field in ("fitness", "precision", "f1", "fitness_seconds", "precision_seconds")
] + [
    "fitness_gap", "precision_gap", "f1_gap",
    "places", "total_transitions", "arcs", "business_visible_transitions",
    "invisible_transitions", "strict_regions", "approximate_regions",
    "place_candidates", "final_split_labels", "original_ts_states", "original_ts_arcs",
    "final_ts_states", "final_ts_arcs", "preprocessing_seconds", "discovery_seconds",
]
AGGREGATE_FIELDS = ["dataset", "model_id", "method", "selection_rank", "selected_parameter",
    "violation_cost_fn", "successful_outer_folds", "partial_outer_folds", "failed_outer_folds",
    "required_outer_folds"] + [f"{metric}_{suffix}" for metric in AGGREGATE_METRICS for suffix in ("n", "mean", "sd")]


def aggregate_results(rows, required_folds):
    """As before, aggregate each available measure and report its own sample size."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["model_id"])].append(row)
    results = []
    for (dataset, model_id), folds in sorted(groups.items()):
        first = folds[0]
        if len({number(row.get("selected_parameter")) for row in folds}) != 1:
            raise ValueError(f"Different fixed parameters for {dataset}/{model_id}")
        aggregate = {field: first.get(field) for field in ("dataset", "model_id", "method", "selection_rank",
            "selected_parameter", "violation_cost_fn")}
        aggregate.update(successful_outer_folds=sum(row.get("status") == "ok" for row in folds),
                         partial_outer_folds=sum(row.get("status") == "partial" for row in folds),
                         failed_outer_folds=sum(row.get("status") == "failed" for row in folds),
                         required_outer_folds=required_folds[dataset])
        for metric in AGGREGATE_METRICS:
            values = [value for row in folds if (value := number(row.get(metric))) is not None]
            aggregate.update({metric + "_n": len(values), metric + "_mean": statistics.mean(values) if values else None,
                              metric + "_sd": statistics.stdev(values) if len(values) > 1 else 0.0 if values else None})
        results.append(aggregate)
    return results


def execute_cross_validation(config, runtime, overwrite=False):
    models_by_dataset, selected_rows = load_selected_models(config)
    inputs = {dataset: list(resolve_cv_folds(dataset_config(config, dataset), Path(config["data_root"]))) for dataset in config["datasets"]}
    if any(len(paths) != 5 for paths in inputs.values()):
        raise ValueError("The published protocol requires five CV folds")
    run_dir = run_directory(config, runtime, inputs, overwrite)
    resume = config["output"]["resume"] or overwrite
    store = ResultStore(run_dir / "outer_fold_results.csv", FOLD_FIELDS, ["dataset", "outer_fold", "model_id"], resume)
    selections = ResultStore(run_dir / "selected_parameters.csv", SELECTION_FIELDS, ["dataset", "model_id"], resume)
    for row in selected_rows:
        selections.upsert(row)
    ranks = {(row["dataset"], row["model_id"]): row["selection_rank"] for row in selected_rows}
    manifest = ResultStore(run_dir / "fold_manifest.csv", ["dataset", "fold", "file", "cases", "events"],
        ["dataset", "fold"], resume)
    required_folds = {row["dataset"]: 5 for row in manifest.rows}
    required_folds.update({dataset: len(paths) for dataset, paths in inputs.items()})
    with tempfile.TemporaryDirectory(prefix="cross_validation_") as temporary_dir:
        for dataset, paths in inputs.items():
            dataset_settings = dataset_config(config, dataset)
            folds = []
            for index, path in enumerate(paths, 1):
                log = runtime.xes_importer.apply(str(path))
                info = LogInfo(path.name, path, log, len(log), event_count(log))
                folds.append(info)
                manifest.upsert({"dataset": dataset, "fold": index, "file": str(path), "cases": info.cases,
                    "events": info.events})
            temporary_path = Path(temporary_dir) / dataset
            temporary_path.mkdir()
            cache = ExperimentCache(runtime, folds, temporary_path)
            print(f"\nDataset: {dataset}", flush=True)
            for test_index, test_fold in enumerate(folds):
                training_indices = [i for i in range(len(folds)) if i != test_index]
                training_log = cache.merged_log(training_indices)
                print(f"  Fold {test_index + 1}: {test_fold.name}", flush=True)
                for model_spec in models_by_dataset[dataset]:
                    parameter = model_spec.parameter
                    base = {"dataset": dataset, "outer_fold": test_index + 1, "model_id": model_spec.model_id,
                            "selection_rank": ranks[(dataset, model_spec.model_id)], "method": model_spec.method,
                            "parameter_name": model_spec.parameter_name, "selected_parameter": parameter,
                            "violation_cost_fn": model_spec.violation_cost_fn, "violation_cost_mode": model_spec.violation_cost_mode,
                            "train_buckets": ";".join(folds[i].name for i in training_indices), "test_bucket": test_fold.name,
                            "train_cases": len(training_log), "train_events": event_count(training_log),
                            "test_cases": test_fold.cases, "test_events": test_fold.events}
                    previous = store.find(base)
                    if successful(previous) and not overwrite:
                        # Recompute derived gaps if the process stopped after saving final quality values.
                        row = previous
                    else:
                        model_path = run_dir / "models" / dataset / f"fold_{test_index + 1}__{safe_name(model_spec.model_id)}__{parameter_tag(parameter)}.pnml"
                        row = run_model(base, model_spec, training_indices, training_log, [("train_", training_log), ("test_", test_fold.log)], dataset_settings,
                                        cache, runtime, config, run_dir, model_path, store, None if overwrite else previous)
                    for metric in ("fitness", "precision", "f1"):
                        row[metric + "_gap"] = gap(number(row.get("train_" + metric)), number(row.get("test_" + metric)))
                    store.upsert(row)
                    print(f"    {model_spec.model_id}: {row['status']} test F1={row.get('test_f1')}", flush=True)
                    write_csv(run_dir / "aggregate_results.csv", AGGREGATE_FIELDS,
                        aggregate_results(store.rows, required_folds))
    write_csv(run_dir / "aggregate_results.csv", AGGREGATE_FIELDS, aggregate_results(store.rows, required_folds))
    return run_dir
