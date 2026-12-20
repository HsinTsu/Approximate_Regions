"""Run one discovery and evaluate the resulting net on one or two logs."""
from __future__ import annotations

import time
from pathlib import Path

from .config import METHOD_APPROXIMATE, METHOD_CLASSICAL
from .discovery import DiscoveredModel, discover_model, log_with_start_and_end_event
from .metrics import MODEL_FIELDS, QUALITY_FIELDS, evaluate_model, marked_graph, model_metrics, model_signature, same_marked_graph
from .utils import OperationTimeout, file_hash, number, time_limit


def load_previous_model(previous, run_dir, runtime):
    """Resume a partial result only when its saved PNML is unchanged."""
    if previous.get("discovery_status") != "ok" or not previous.get("pnml_path"):
        return None
    path = run_dir / previous["pnml_path"]
    try:
        if not path.is_file() or file_hash(path) != previous.get("pnml_sha256"):
            return None
        net, initial_marking, final_marking = runtime.pm4py.read_pnml(str(path))
        if model_signature(net) != previous.get("model_signature"):
            return None
        return DiscoveredModel(net, initial_marking, final_marking,
                               {field: previous.get(field) for field in MODEL_FIELDS},
                               number(previous.get("discovery_seconds")))
    except Exception:
        return None


def save_model(model, path, runtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp.pnml")
    runtime.pm4py.write_pnml(model.net, model.initial_marking, model.final_marking, str(temporary_path))
    temporary_path.replace(path)


def run_model(base, model_spec, training_indices, training_log, evaluation_logs, dataset_config,
              cache, runtime, config, run_dir, model_path, store, previous=None, evaluation_cache=None):
    """Persist discovery and individual measures; an interruption preserves prior work.

    CV intentionally preprocesses its TS before starting the discovery timeout,
    matching the original timing protocol. Single-log runs include preprocessing
    within that timeout. `evaluation_cache` is local to one evaluation log.
    """
    previous = previous or {}
    row = {**base, "status": "running"}
    errors = []
    if not previous:
        store.upsert(row)
    model = load_previous_model(previous, run_dir, runtime)
    discovery_reused = model is not None
    started = time.perf_counter()
    if model is None:
        try:
            if config["evaluation_type"] == "cross_validation" and model_spec.method in {METHOD_APPROXIMATE, METHOD_CLASSICAL}:
                # Preserve the original CV timeout boundary and retain diagnostics on failure.
                ts, loops, preprocessing_seconds, metadata = cache.transition_system(training_indices, dataset_config)
                row.update({field: metadata.get(field) for field in MODEL_FIELDS if field in metadata})
                row.update(original_ts_states=len(ts.states), original_ts_arcs=len(ts.arcs),
                    retained_self_loops=len(loops), preprocessing_seconds=preprocessing_seconds)
            with time_limit(config["timeouts"]["discovery"], "model discovery"):
                model = discover_model(model_spec, training_indices, training_log,
                                       dataset_config, cache, runtime)
        except Exception as exc:
            error = f"discovery: {type(exc).__name__}: {exc}"
            if previous.get("status") in {"partial", "running"} and previous.get("discovery_status") == "ok":
                # A failed retry must not erase already completed measurements.
                row = {**previous, **base, "status": "partial",
                    "error": " | ".join(filter(None, [previous.get("error"), error]))}
            else:
                row.update(discovery_status="timeout" if isinstance(exc, OperationTimeout) else "failed",
                    discovery_seconds=time.perf_counter() - started, status="failed", error=error)
            store.upsert(row)
            return row
    row.update(model_metrics(model), discovery_status="ok", discovery_reused=discovery_reused)
    if discovery_reused:
        row.update({field: previous.get(field) for field in ("pnml_path", "pnml_sha256", "plot_path")})
        # Preserve completed measurements while retrying the missing components.
        for prefix, _ in evaluation_logs:
            row.update({prefix + field: previous.get(prefix + field) for field in QUALITY_FIELDS})
    if config["output"]["save_models"]:
        try:
            if not discovery_reused:
                # Save the model before alignment so interrupted evaluations are resumable.
                save_model(model, model_path, runtime)
                row.update(pnml_path=str(model_path.relative_to(run_dir)), pnml_sha256=file_hash(model_path))
            if config["output"]["save_plots"]:
                path = run_dir / row["pnml_path"]
                plot_path = path.with_suffix(".svg")
                if not discovery_reused or not plot_path.is_file():
                    runtime.pm4py.save_vis_petri_net(model.net, model.initial_marking, model.final_marking,
                        str(plot_path), rankdir="LR")
                row["plot_path"] = str(plot_path.relative_to(run_dir))
        except Exception as exc:
            errors.append(f"export: {type(exc).__name__}: {exc}")
    row["error"] = " | ".join(errors)
    store.upsert(row)

    activity_key = dataset_config["automatic_parameters"]["activity_key"]
    # The original topology signature is a fast prefilter; actual reuse requires
    # the same weighted/marked graph and the same log (local cache).
    graph = marked_graph(model) if evaluation_cache is not None else None
    signature = model.metadata.get("model_signature")
    for prefix, log in evaluation_logs:
        evaluation = None
        if evaluation_cache is not None and not discovery_reused:
            for previous_graph, previous_evaluation in evaluation_cache.get(signature, []):
                if same_marked_graph(graph, previous_graph):
                    evaluation = {**previous_evaluation, "fitness_reused": True, "precision_reused": True,
                                  "fitness_seconds": 0.0, "precision_seconds": 0.0, "evaluation_seconds": 0.0}
                    break
        if evaluation is None:
            augmented_log = log_with_start_and_end_event(log, runtime, activity_key)

            def checkpoint(values):
                row.update({prefix + field: values[field] for field in QUALITY_FIELDS if field in values})
                row["error"] = " | ".join(errors + ([prefix + values["error"]] if values.get("error") else []))
                store.upsert(row)

            evaluation = evaluate_model(model, augmented_log, runtime, config["timeouts"], config["conformance"],
                                        activity_key, previous if discovery_reused else None, prefix, checkpoint)
            if evaluation_cache is not None and evaluation["status"] == "ok":
                evaluation_cache.setdefault(signature, []).append((graph, dict(evaluation)))
        row.update({prefix + field: evaluation[field] for field in QUALITY_FIELDS})
        if evaluation["error"]:
            errors.append(prefix + evaluation["error"])
        row["error"] = " | ".join(errors)
        store.upsert(row)
    completed = sum(row.get(prefix + field + "_status") == "ok" for prefix, _ in evaluation_logs for field in ("fitness", "precision"))
    row["status"] = "ok" if completed == 2 * len(evaluation_logs) else "partial" if completed else "failed"
    store.upsert(row)
    return row
