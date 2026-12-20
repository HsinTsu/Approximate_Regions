"""Shared TS construction and model discovery for the evaluation workflows."""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from .config import METHOD_APPROXIMATE, METHOD_CLASSICAL, METHOD_ILP, METHOD_INDUCTIVE
from .parameters import derive_discovery_parameters, derive_log_parameter_basis
from .metrics import net_statistics, START_LABEL, END_LABEL


@dataclass(frozen=True)
class LogInfo:
    name: str
    path: Path
    log: Any
    cases: int
    events: int


@dataclass(frozen=True)
class ModelSpec:
    """One method, cost formulation and fixed parameter (if applicable)."""

    model_id: str
    method: str
    parameter_name: str
    parameter: float | None
    violation_cost_fn: str = ""
    violation_cost_mode: str = ""


@dataclass
class DiscoveredModel:
    net: Any
    initial_marking: Any
    final_marking: Any
    metadata: dict[str, Any]
    discovery_seconds: float


class ExperimentCache:
    def __init__(self, runtime: SimpleNamespace, fold_infos: Sequence[LogInfo], temp_dir: Path) -> None:
        self.runtime = runtime
        self.fold_infos = list(fold_infos)
        self.temp_dir = temp_dir
        self._merged_logs: dict[tuple[int, ...], Any] = {}
        self._merged_paths: dict[tuple[int, ...], Path] = {}
        self._raw_ts_cache: dict[tuple[Any, ...], tuple[Any, float]] = {}
        self._ts_cache: dict[tuple[Any, ...], tuple[Any, Any, float, dict[str, Any]]] = {}

    def merged_log(self, indices: Sequence[int]) -> Any:
        key = tuple(sorted(indices))
        if not key:
            raise ValueError("Cannot merge an empty set of folds")
        if key not in self._merged_logs:
            template = self.fold_infos[key[0]].log
            metadata = {
                field: deepcopy(getattr(template, field, {}))
                for field in (
                    "attributes",
                    "extensions",
                    "classifiers",
                    "omni_present",
                    "properties",
                )
            }
            try:
                base = self.runtime.EventLog(**metadata)
            except TypeError:
                base = self.runtime.EventLog()
            for idx in key:
                for trace in self.fold_infos[idx].log:
                    # The cached merged log is read-only. Discovery/evaluation receives
                    # an augmented deep copy, while XES export only reads these traces.
                    base.append(trace)
            self._merged_logs[key] = base
        return self._merged_logs[key]

    def merged_xes_path(self, indices: Sequence[int]) -> Path:
        key = tuple(sorted(indices))
        if key not in self._merged_paths:
            path = self.temp_dir / ("folds_" + "_".join(str(i + 1) for i in key) + ".xes")
            self.runtime.xes_exporter.apply(self.merged_log(key), str(path))
            self._merged_paths[key] = path
        return self._merged_paths[key]

    def transition_system(
        self,
        indices: Sequence[int],
        dataset_config: Mapping[str, Any],
    ) -> tuple[Any, Any, float, dict[str, Any]]:
        policy = dataset_config["automatic_parameters"]
        log = self.merged_log(indices)
        basis = derive_log_parameter_basis(log, policy)
        raw_key = (
            tuple(sorted(indices)),
            policy["view"],
            basis.window,
            policy["activity_key"],
            policy["direction"],
        )
        if raw_key not in self._raw_ts_cache:
            build_started = time.perf_counter()
            merged_path = self.merged_xes_path(indices)
            raw_ts, _ = self.runtime.xes_to_ts(
                str(merged_path),
                view=policy["view"],
                window=basis.window,
                activity_key=policy["activity_key"],
                include_data=True,
                direction=policy["direction"],
                isolate_self_loop=False,
            )
            self._raw_ts_cache[raw_key] = (
                raw_ts,
                time.perf_counter() - build_started,
            )
        raw_ts, raw_build_seconds = self._raw_ts_cache[raw_key]
        state_count, raw_arc_count = _ts_size(raw_ts)
        derived = derive_discovery_parameters(basis, state_count, policy)
        key = (
            raw_key,
            float(policy["min_self_loop_freq_ratio_to_state"]),
            derived.min_self_loop_freq_amount,
        )
        if key not in self._ts_cache:
            isolate_started = time.perf_counter()
            ts, self_loop_arcs = self.runtime.isolate_self_loop_arcs(
                deepcopy(raw_ts),
                min_self_loop_freq_ratio_to_state=float(
                    policy["min_self_loop_freq_ratio_to_state"]
                ),
                min_self_loop_freq_amount_to_state=(
                    derived.min_self_loop_freq_amount
                ),
            )
            metadata = {
                **derived.as_metadata(),
                "raw_ts_states": state_count,
                "raw_ts_arcs": raw_arc_count,
                "retained_self_loops": len(self_loop_arcs),
                "window_quantile": float(policy["window_quantile"]),
                "c_loop": float(policy["c_loop"]),
                "c_split": float(policy["c_split"]),
                "c_cross": float(policy["c_cross"]),
                "min_self_loop_freq_ratio_to_state": float(
                    policy["min_self_loop_freq_ratio_to_state"]
                ),
                "min_main_behaviour_coverage_ratio": float(
                    policy["min_main_behaviour_coverage_ratio"]
                ),
                "min_crossing_freq_ratio": float(policy["min_crossing_freq_ratio"]),
            }
            self._ts_cache[key] = (
                ts,
                self_loop_arcs,
                raw_build_seconds + time.perf_counter() - isolate_started,
                metadata,
            )
        ts, self_loop_arcs, build_seconds, metadata = self._ts_cache[key]
        return deepcopy(ts), deepcopy(self_loop_arcs), build_seconds, dict(metadata)


def load_runtime_dependencies() -> SimpleNamespace:
    try:
        import pm4py
        from pm4py import fitness_alignments, precision_alignments
        from pm4py.objects.log.importer.xes import importer as xes_importer
        from pm4py.objects.log.exporter.xes import exporter as xes_exporter
        from pm4py.objects.log.obj import Event, EventLog

        from src.transition_system_builder import isolate_self_loop_arcs, xes_to_ts
        from src.regions_discovery import (
            approximate_label_splitting_algo,
            classical_label_splitting_algo,
        )
        from src.regions_selection import convert_regions_to_places
        from src.petri_net_builder import places_to_petri_net
        from src.violation_cost_fn import get_violation_cost_fn
    except ImportError as exc:
        raise RuntimeError(
            "Install the project requirements and run from the repository root."
        ) from exc

    return SimpleNamespace(
        pm4py=pm4py,
        fitness_alignments=fitness_alignments,
        precision_alignments=precision_alignments,
        xes_importer=xes_importer,
        xes_exporter=xes_exporter,
        Event=Event,
        EventLog=EventLog,
        xes_to_ts=xes_to_ts,
        isolate_self_loop_arcs=isolate_self_loop_arcs,
        approximate_label_splitting_algo=approximate_label_splitting_algo,
        classical_label_splitting_algo=classical_label_splitting_algo,
        convert_regions_to_places=convert_regions_to_places,
        places_to_petri_net=places_to_petri_net,
        get_violation_cost_fn=get_violation_cost_fn,
    )


def event_count(log: Any) -> int:
    return sum(len(trace) for trace in log)


def log_with_start_and_end_event(
    log: Any,
    runtime: SimpleNamespace,
    activity_key: str,
    timestamp_key: str = "time:timestamp",
    add_timestamp: bool = False,
    timestamp_delta: timedelta = timedelta(microseconds=1),
) -> Any:
    result = deepcopy(log)
    for trace in result:
        has_start = len(trace) > 0 and trace[0].get(activity_key) == START_LABEL
        has_end = len(trace) > 0 and trace[-1].get(activity_key) == END_LABEL
        start_data: dict[str, Any] = {activity_key: START_LABEL}
        end_data: dict[str, Any] = {activity_key: END_LABEL}
        if add_timestamp and len(trace) > 0:
            first_timestamp = trace[0].get(timestamp_key)
            last_timestamp = trace[-1].get(timestamp_key)
            if first_timestamp is not None:
                start_data[timestamp_key] = first_timestamp - timestamp_delta
            if last_timestamp is not None:
                end_data[timestamp_key] = last_timestamp + timestamp_delta
        if not has_start:
            trace.insert(0, runtime.Event(start_data))
        if not has_end:
            trace.append(runtime.Event(end_data))
    return result


def _ts_size(ts: Any) -> tuple[int, int]:
    states = len(getattr(ts, "states", []) or [])
    arcs = getattr(ts, "arcs", None)
    if arcs is None:
        arcs = getattr(ts, "transitions", []) or []
    return states, len(arcs)


def discover_custom_model(
    method: str,
    parameter: float | None,
    violation_cost_fn_name: str,
    training_indices: Sequence[int],
    dataset_config: Mapping[str, Any],
    cache: ExperimentCache,
    runtime: SimpleNamespace,
) -> DiscoveredModel:
    ts, self_loop_arcs, preprocessing_seconds, derived_metadata = cache.transition_system(
        training_indices,
        dataset_config,
    )
    started = time.perf_counter()
    original_states, original_arcs = _ts_size(ts)

    if method == METHOD_APPROXIMATE:
        if parameter is None:
            raise ValueError("Approximate regions require an APPROX_COST_THRESHOLD value")
        policy = dataset_config["automatic_parameters"]
        if not violation_cost_fn_name:
            raise ValueError("Approximate model is missing violation_cost_fn")
        violation_cost_fn = runtime.get_violation_cost_fn(violation_cost_fn_name)
        result = runtime.approximate_label_splitting_algo(
            ts,
            violation_cost_fn,
            approx_cost_threshold=float(parameter),
            min_main_behaviour_coverage_ratio=float(
                policy["min_main_behaviour_coverage_ratio"]
            ),
            min_freq_to_trigger_label_splitting=derived_metadata[
                "min_freq_to_trigger_label_splitting"
            ],
        )
        crossing_ratio = float(policy["min_crossing_freq_ratio"])
        crossing_amount = derived_metadata["min_crossing_freq_amount"]
    elif method == METHOD_CLASSICAL:
        result = runtime.classical_label_splitting_algo(ts)
        crossing_ratio = 0.0
        crossing_amount = 0
    else:
        raise ValueError(f"Unsupported custom method: {method}")

    strict_regions = result.minimal_strict_regions
    approximate_regions = result.approximate_regions
    final_ts = result.split_ts
    final_labels = final_ts.labels()
    places = runtime.convert_regions_to_places(
        final_ts,
        strict_regions,
        approximate_regions,
        min_crossing_freq_ratio=crossing_ratio,
        min_crossing_freq_amount=crossing_amount,
    )
    net, initial_marking, final_marking = runtime.places_to_petri_net(
        places,
        net_name=f"{dataset_config['name']}__{method}",
        labels=final_labels,
        self_loop_arcs=self_loop_arcs,
    )
    final_states, final_arcs = _ts_size(final_ts)
    discovery_seconds = time.perf_counter() - started
    metadata = {
        **derived_metadata,
        **net_statistics(net),
        "final_split_labels": len(final_labels),
        "strict_regions": len(strict_regions),
        "approximate_regions": len(approximate_regions),
        "place_candidates": len(places),
        "original_ts_states": original_states,
        "original_ts_arcs": original_arcs,
        "final_ts_states": final_states,
        "final_ts_arcs": final_arcs,
        "preprocessing_seconds": preprocessing_seconds,
        "effective_min_crossing_freq_ratio": crossing_ratio,
        "effective_min_crossing_freq_amount": crossing_amount,
    }
    return DiscoveredModel(
        net=net,
        initial_marking=initial_marking,
        final_marking=final_marking,
        metadata=metadata,
        discovery_seconds=discovery_seconds,
    )


def discover_baseline_model(
    method: str,
    parameter: float,
    training_log_with_boundaries: Any,
    dataset_config: Mapping[str, Any],
    runtime: SimpleNamespace,
) -> DiscoveredModel:
    activity_key = dataset_config["automatic_parameters"]["activity_key"]
    started = time.perf_counter()
    if method == METHOD_ILP:
        net, initial_marking, final_marking = runtime.pm4py.discover_petri_net_ilp(
            training_log_with_boundaries,
            alpha=float(parameter),
            activity_key=activity_key,
        )
    elif method == METHOD_INDUCTIVE:
        inductive_config = dataset_config["inductive"]
        net, initial_marking, final_marking = runtime.pm4py.discover_petri_net_inductive(
            training_log_with_boundaries,
            noise_threshold=float(parameter),
            multi_processing=bool(inductive_config["multi_processing"]),
            activity_key=activity_key,
            disable_fallthroughs=bool(inductive_config["disable_fallthroughs"]),
        )
    else:
        raise ValueError(f"Unsupported baseline method: {method}")

    discovery_seconds = time.perf_counter() - started
    metadata = {
        **net_statistics(net),
        "final_split_labels": None,
        "strict_regions": None,
        "approximate_regions": None,
        "place_candidates": None,
        "original_ts_states": None,
        "original_ts_arcs": None,
        "final_ts_states": None,
        "final_ts_arcs": None,
        "min_self_loop_freq_amount": None,
        "min_freq_to_trigger_label_splitting": None,
        "min_crossing_freq_amount": None,
        "derived_window": None,
        "derivation_event_count": None,
        "derivation_trace_count": None,
        "derivation_label_count": None,
        "derivation_state_count": None,
        "derivation_max_trace_length": None,
        "preprocessing_seconds": 0.0,
    }
    return DiscoveredModel(
        net=net,
        initial_marking=initial_marking,
        final_marking=final_marking,
        metadata=metadata,
        discovery_seconds=discovery_seconds,
    )


def discover_model(
    model_spec: ModelSpec,
    training_indices: Sequence[int],
    training_log: Any,
    dataset_config: Mapping[str, Any],
    cache: ExperimentCache,
    runtime: SimpleNamespace,
) -> DiscoveredModel:
    method = model_spec.method
    parameter = model_spec.parameter
    if method in {METHOD_APPROXIMATE, METHOD_CLASSICAL}:
        return discover_custom_model(
            method,
            parameter,
            model_spec.violation_cost_fn,
            training_indices,
            dataset_config,
            cache,
            runtime,
        )
    activity_key = dataset_config["automatic_parameters"]["activity_key"]
    augmented_train = log_with_start_and_end_event(training_log, runtime, activity_key)
    if parameter is None:
        raise ValueError(f"{method} requires a parameter value")
    return discover_baseline_model(
        method,
        parameter,
        augmented_train,
        dataset_config,
        runtime,
    )
