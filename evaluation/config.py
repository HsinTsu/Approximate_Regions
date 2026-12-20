"""Read and validate the common JSON configuration for all three experiments(full-log, parameter screening or 
cross-validation)."""
from __future__ import annotations

import json
from pathlib import Path

from jupyterlab_server import config

from .data import load_dataset_files, resolve_path
from .parameters import validate_automatic_parameters

METHOD_APPROXIMATE = "approximate_regions"
METHOD_CLASSICAL = "classical_label_splitting"
METHOD_INDUCTIVE = "inductive_miner"
METHOD_ILP = "ilp_miner"
PARAMETER_NAMES = {
    METHOD_APPROXIMATE: "approx_cost_threshold",
    METHOD_CLASSICAL: "",
    METHOD_INDUCTIVE: "noise_threshold",
    METHOD_ILP: "alpha",
}
COST_MODES = {
    "violation_cost_violating_freq_no_main": "target_independent",
    "violation_cost_violating_freq": "target_weighted_0p5",
}
EVALUATION_TYPES = {"full_log", "parameter_screening", "cross_validation"}
GRID_NAMES = {METHOD_APPROXIMATE: "thresholds", METHOD_INDUCTIVE: "noise_thresholds", METHOD_ILP: "alpha_values"}


def require_keys(config, required, optional=(), context="config"):
    """Validate that the config contains all required keys and no unknown keys."""
    if not isinstance(config, dict):
        raise ValueError(f"{context} must be an object")
    
    missing = set(required) - config.keys()
    unknown = config.keys() - set(required) - set(optional)

    if missing or unknown:
        raise ValueError(f"{context}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def load_config(path: Path, check_paths: bool = True) -> dict:
    """Resolve paths relative to the JSON file, and expose fixed method choices."""
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    require_keys(config,
        ("evaluation_type", "run_name", "data_root", "datasets", "methods", "automatic_parameters", "timeouts", "output"),
        ("model_selection", "screening_results_file", "conformance"))
    
    evaluation_type = config["evaluation_type"]
    if evaluation_type not in EVALUATION_TYPES:
        raise ValueError(f"Unsupported evaluation_type: {evaluation_type}")
    
    is_cv = evaluation_type == "cross_validation"

    name = config["run_name"]
    if not isinstance(name, str) or not name.strip() or Path(name).name != name or name in {".", ".."}:
        raise ValueError("run_name must be a single directory name")
    
    root = resolve_path(config["data_root"], path.parent)

    datasets = config["datasets"]
    if not isinstance(datasets, list) or not datasets or any(not isinstance(d, str) or not d.strip() or Path(d).name != d or d in {".", ".."} for d in datasets) or len(set(datasets)) != len(datasets):
        raise ValueError("datasets must be a list of unique dataset directory names")
    
    policy = {"activity_key": "concept:name", **config["automatic_parameters"]}
    validate_automatic_parameters(policy, "automatic_parameters")

    # Default conformance settings used in the thesis evaluation.
    conformance = {
        "fitness_multiprocessing": False,
        "precision_multiprocessing": False,
        **config.get("conformance", {})
    }
    require_keys(
        conformance,
        ("fitness_multiprocessing", "precision_multiprocessing"),
        context="conformance"
    )
    if any(not isinstance(value, bool) for value in conformance.values()):
        raise ValueError("Multiprocessing settings must be boolean")

    methods = config["methods"]
    if not isinstance(methods, dict) or not methods or set(methods) - PARAMETER_NAMES.keys():
        raise ValueError("methods must contain supported discovery methods")

    for method, settings in methods.items():

        requires_grid = not is_cv and method != METHOD_CLASSICAL

        required = (GRID_NAMES[method],) if requires_grid else ()
        optional = ()

        if requires_grid and method == METHOD_APPROXIMATE:
            required += ("violation_cost_functions",)

        if method == METHOD_INDUCTIVE:
            optional = ("multi_processing", "disable_fallthroughs")

        require_keys(settings, required, optional, method)

        # Parameter grid validation
        if requires_grid:

            grid = settings[GRID_NAMES[method]]

            if (
                not isinstance(grid, list)
                or not grid
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not 0 <= value <= 1
                    for value in grid
                )
                or len(set(grid)) != len(grid)
            ):
                raise ValueError(
                    f"{method}: parameter grid must contain unique numbers in [0,1]"
                )

            if method == METHOD_APPROXIMATE:

                costs = settings["violation_cost_functions"]

                if (
                    not isinstance(costs, list)
                    or not costs
                    or any(cost not in COST_MODES for cost in costs)
                    or len(set(costs)) != len(costs)
                ):
                    raise ValueError("Invalid violation_cost_functions")

        # Inductive Miner options
        if method == METHOD_INDUCTIVE:

            settings.setdefault("multi_processing", False)
            settings.setdefault("disable_fallthroughs", False)

            if any(not isinstance(settings[key], bool) for key in optional):
                raise ValueError("Inductive Miner flags must be boolean")
            
    require_keys(config["timeouts"], ("discovery", "fitness", "precision"), context="timeouts")
    for timeout in config["timeouts"].values():
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout,
            (int, float)) or timeout <= 0):
            raise ValueError("Timeouts must be positive seconds or null")
        
    output_defaults = {
        "resume": True,
        "save_models": not is_cv,
        "save_plots": False,
    }

    output = config["output"]
    require_keys(
        output,
        ("directory",),
        tuple(output_defaults),
        context="output"
    )

    output = {**output_defaults, **output}

    if any(not isinstance(output[key], bool) for key in output_defaults):
        raise ValueError("Output flags must be boolean")

    if output["save_plots"] and (not output["save_models"] or is_cv):
        raise ValueError("Plot export requires save_models and is available for single-log evaluation")

    output["directory"] = str(resolve_path(output["directory"], path.parent))

    if is_cv:
        if "model_selection" in config or "screening_results_file" not in config:
            raise ValueError("CV needs screening_results_file, not a model_selection grid")
        screening_path = resolve_path(config["screening_results_file"], path.parent)
        if check_paths and not screening_path.is_file():
            raise FileNotFoundError(screening_path)
        config["screening_results_file"] = str(screening_path)
    else:
        if "screening_results_file" in config or "model_selection" not in config:
            raise ValueError("Single-log evaluation needs model_selection.top_k")
        require_keys(config["model_selection"], ("top_k",), context="model_selection")
        top_k = config["model_selection"]["top_k"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        
    if check_paths:
        for dataset in datasets:
            load_dataset_files({"name": dataset, "data_directory": str(root / dataset)}, path.parent)
    return {**config, "data_root": str(root), "automatic_parameters": policy, "conformance": conformance,
        "output": output}


def dataset_config(config: dict, dataset: str) -> dict:
    inductive = config["methods"].get(METHOD_INDUCTIVE, {})
    return {
        "name": dataset,
        "data_directory": str(Path(config["data_root"]) / dataset),
        "automatic_parameters": config["automatic_parameters"],
        "inductive": {"multi_processing": inductive.get("multi_processing", False), "disable_fallthroughs": inductive.get("disable_fallthroughs", False)},
    }


def parameter_grid(config: dict):
    """Yield method, parameter, cost function in the published grid order."""
    for method, settings in config["methods"].items():
        if method == METHOD_CLASSICAL:
            yield method, None, ""
            continue
        for cost_function in settings.get("violation_cost_functions", [""]):
            for parameter in settings[GRID_NAMES[method]]:
                yield method, float(parameter), cost_function
