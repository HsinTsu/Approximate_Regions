"""Rank successful screening candidates and load their fixed CV parameters."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .config import METHOD_APPROXIMATE, METHOD_CLASSICAL, METHOD_ILP, PARAMETER_NAMES, COST_MODES
from .discovery import ModelSpec
from .utils import number, read_csv

SELECTION_FIELDS = [
    "dataset", "model_id", "method", "selection_rank", "parameter_name",
    "selected_parameter", "violation_cost_fn", "violation_cost_mode", "fitness",
    "precision", "f1", "model_size", "pnml_path", "plot_path", "selection_status",
]


def parameter_tag(parameter):
    return "none" if parameter is None else f"{parameter:g}".replace(".", "p")


def selected_model_id(method, cost_function, parameter, rank):
    base = method + ("__" + COST_MODES[cost_function] if method == METHOD_APPROXIMATE else "")
    return base if rank == 1 else f"{base}__rank{rank}__{parameter_tag(parameter)}"


def select_models(rows, top_k, evaluation_type):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"], row.get("violation_cost_fn", ""))].append(row)
    selections = []
    for (dataset, method, cost_function), candidates in groups.items():
        base = {"dataset": dataset, "method": method, "parameter_name": PARAMETER_NAMES[method],
                "violation_cost_fn": cost_function, "violation_cost_mode": COST_MODES.get(cost_function, "")}
        successful = [row for row in candidates if all(row.get(field) == "ok" for field in ("status",
            "discovery_status", "fitness_status", "precision_status")) and number(row.get("f1")) is not None]
        if not successful:
            selections.append({**base, "model_id": method, "selection_status": "no_successful_result"})
            continue
        if method == METHOD_CLASSICAL:
            ranked = successful[:1]
        else:
            # Original ranking: descending F1, smaller |P|+|T|, less filtering.
            ranked = sorted(successful, key=lambda row: (-float(row["f1"]), float(row["places"]) + float(row["total_transitions"]), (-1 if method == METHOD_ILP else 1) * float(row["parameter_value"])))[:top_k]
        for rank, row in enumerate(ranked, 1):
            parameter = number(row.get("parameter_value"))
            status = ("selected_for_full_log_case_study" if evaluation_type == "full_log" else
                      "included_as_parameter_free_baseline" if method == METHOD_CLASSICAL else
                      "selected_by_screening_f1_within_cost_function" if method == METHOD_APPROXIMATE else
                      "selected_by_screening_f1")
            selections.append({**base, "model_id": selected_model_id(method, cost_function, parameter, rank),
                               "selection_rank": rank, "selected_parameter": parameter,
                               "fitness": row.get("fitness"), "precision": row.get("precision"), "f1": row.get("f1"),
                               "model_size": float(row["places"]) + float(row["total_transitions"]),
                               "pnml_path": row.get("pnml_path"), "plot_path": row.get("plot_path"), "selection_status": status})
    return selections


def load_selected_models(config):
    """Read original or refactored selected_models.csv, keeping every selected rank."""
    source = Path(config["screening_results_file"])
    context_path = source.parent / "run_context.json"
    if context_path.is_file():
        context = json.loads(context_path.read_text(encoding="utf-8"))
        if context["identity"]["evaluation_type"] != "parameter_screening" or context.get("status") != "complete":
            raise ValueError(f"Screening run is not complete: {source.parent}")
    rows = read_csv(source)
    required = {"dataset", "method", "parameter_name", "selected_parameter", "selection_status"}
    if not rows or required - rows[0].keys():
        raise ValueError("Screening CSV is empty or missing required selection fields")
    selected_statuses = {"selected_by_screening_f1", "selected_by_screening_f1_within_cost_function",
        "included_as_parameter_free_baseline"}
    models_by_dataset = {}
    selected_rows = []
    for dataset in config["datasets"]:
        dataset_rows = [row for row in rows if row["dataset"] == dataset and row["method"] in config["methods"]]
        models = []
        for row in dataset_rows:
            if row["selection_status"] not in selected_statuses:
                if row["method"] == METHOD_APPROXIMATE:
                    raise ValueError(f"No successful AR screening result for {dataset}: {row.get('violation_cost_fn')}")
                continue
            method = row["method"]
            if row["parameter_name"] != PARAMETER_NAMES[method]:
                raise ValueError(f"Wrong parameter name for {dataset}/{method}")
            cost_function = row.get("violation_cost_fn", "") if method == METHOD_APPROXIMATE else ""
            if method == METHOD_APPROXIMATE and cost_function not in COST_MODES:
                raise ValueError(f"Invalid violation cost function for {dataset}: {cost_function}")
            parameter = None if method == METHOD_CLASSICAL else number(row["selected_parameter"])
            if method != METHOD_CLASSICAL and (parameter is None or not 0 <= parameter <= 1):
                raise ValueError(f"Invalid parameter for {dataset}/{method}")
            rank = int(float(row.get("selection_rank") or 1))
            model_id = row.get("model_id") or selected_model_id(method, cost_function, parameter, rank)
            if any(model.model_id == model_id for model in models):
                raise ValueError(f"Duplicate selected model: {dataset}/{model_id}")
            models.append(ModelSpec(model_id, method, PARAMETER_NAMES[method], parameter, cost_function,
                COST_MODES.get(cost_function, "")))
            selected_rows.append({**row, "model_id": model_id, "selection_rank": rank,
                "selected_parameter": parameter})
        if METHOD_CLASSICAL in config["methods"] and not any(model.method == METHOD_CLASSICAL for model in models):
            models.append(ModelSpec(METHOD_CLASSICAL, METHOD_CLASSICAL, "", None))
            selected_rows.append({"dataset": dataset, "model_id": METHOD_CLASSICAL, "method": METHOD_CLASSICAL, "selection_rank": 1,
                                  "parameter_name": "", "selected_parameter": None, "selection_status": "included_as_parameter_free_baseline_without_successful_screening_result"})
        missing = set(config["methods"]) - {model.method for model in models}
        if missing:
            raise ValueError(f"No selected parameter for {dataset}: {sorted(missing)}")
        models_by_dataset[dataset] = sorted(models, key=lambda model: model.model_id)
    return models_by_dataset, selected_rows
