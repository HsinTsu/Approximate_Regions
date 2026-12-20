"""Structural metrics and alignment-based conformance checking."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from .utils import OperationTimeout, number, time_limit

START_LABEL = "__START__"
END_LABEL = "__END__"
TECHNICAL_BOUNDARY_LABELS = {START_LABEL, END_LABEL}


def f1_score(fitness: float, precision: float) -> float:
    denominator = fitness + precision
    return 0.0 if denominator == 0 else 2.0 * fitness * precision / denominator


def model_signature(net: Any) -> str:
    # Imported lazily so --validate-config does not require runtime packages.
    import networkx as nx

    graph = nx.DiGraph()
    for place in net.places:
        graph.add_node(id(place), kind="place")
    for transition in net.transitions:
        label = getattr(transition, "label", None)
        graph.add_node(
            id(transition),
            kind="transition:tau" if label is None else f"transition:{label}",
        )
    for arc in net.arcs:
        graph.add_edge(id(arc.source), id(arc.target))
    payload = json.dumps(
        {
            "places": len(net.places),
            "transitions": len(net.transitions),
            "arcs": len(net.arcs),
            "wl_hash": nx.weisfeiler_lehman_graph_hash(
                graph,
                node_attr="kind",
                iterations=max(3, len(graph)),
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def net_statistics(net: Any) -> dict[str, Any]:
    visible = [transition for transition in net.transitions if transition.label is not None]
    invisible = [transition for transition in net.transitions if transition.label is None]
    technical = [
        transition
        for transition in visible
        if str(transition.label) in TECHNICAL_BOUNDARY_LABELS
    ]
    business = [
        transition
        for transition in visible
        if str(transition.label) not in TECHNICAL_BOUNDARY_LABELS
    ]
    return {
        "places": len(net.places),
        "total_transitions": len(net.transitions),
        "visible_transitions": len(visible),
        "business_visible_transitions": len(business),
        "technical_boundary_transitions": len(technical),
        "invisible_transitions": len(invisible),
        "arcs": len(net.arcs),
        "unique_business_labels": len({str(transition.label) for transition in business}),
        "model_signature": model_signature(net),
    }


# Column names used consistently by single-log and fold-level results.
STRUCTURE_FIELDS = [
    "raw_ts_states", "raw_ts_arcs", "original_ts_states", "original_ts_arcs",
    "retained_self_loops", "final_ts_states", "final_ts_arcs", "final_split_labels",
    "strict_regions", "approximate_regions", "place_candidates", "places",
    "total_transitions", "business_visible_transitions", "technical_boundary_transitions",
    "invisible_transitions", "arcs", "unique_business_labels",
]
PARAMETER_FIELDS = [
    "derived_window", "derivation_label_count", "derivation_max_trace_length",
    "min_self_loop_freq_ratio_to_state", "min_self_loop_freq_amount",
    "min_freq_to_trigger_label_splitting", "min_main_behaviour_coverage_ratio",
    "min_crossing_freq_ratio", "min_crossing_freq_amount",
    "effective_min_crossing_freq_ratio", "effective_min_crossing_freq_amount",
]
QUALITY_FIELDS = [
    "fitness", "precision", "f1", "fitness_status", "precision_status",
    "fitness_seconds", "precision_seconds", "fitness_reused", "precision_reused",
]
MODEL_FIELDS = PARAMETER_FIELDS + STRUCTURE_FIELDS + [
    "model_signature", "preprocessing_seconds", "discovery_seconds",
    "discovery_status", "discovery_reused", "pnml_path", "pnml_sha256", "plot_path",
]


def model_metrics(model):
    """Return the useful diagnostics without duplicating derived/scaled fields."""
    return {**{field: model.metadata.get(field) for field in PARAMETER_FIELDS + STRUCTURE_FIELDS + ["model_signature", "preprocessing_seconds"]}, "discovery_seconds": model.discovery_seconds}


def evaluate_model(model, log, runtime, timeouts, conformance, activity_key, previous=None, prefix="", on_update=None):
    """Compute each measure independently; retain successful partial results."""
    previous = previous or {}
    result = {}
    errors = []
    started = time.perf_counter()
    for metric, measure in (("fitness", runtime.fitness_alignments), ("precision", runtime.precision_alignments)):
        prior_value = number(previous.get(prefix + metric)) if previous.get(prefix + metric + "_status") == "ok" else None
        reused = prior_value is not None
        status = "ok" if reused else "failed"
        value = prior_value
        error = ""
        seconds = number(previous.get(prefix + metric + "_seconds")) if reused else None
        if not reused:
            measure_started = time.perf_counter()
            try:
                with time_limit(timeouts[metric], f"alignment {metric}"):
                    raw_value = measure(
                        log, model.net, model.initial_marking, model.final_marking,
                        multi_processing=conformance[metric + "_multiprocessing"],
                        activity_key=activity_key,
                    )
                value = float(raw_value["average_trace_fitness"] if metric == "fitness" else raw_value)
                status = "ok"
            except OperationTimeout as exc:
                status = "timeout"
                error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            seconds = time.perf_counter() - measure_started
        result.update({metric: value, metric + "_status": status, metric + "_seconds": seconds,
            metric + "_reused": reused})
        if error:
            errors.append(f"{metric}: {error}")
        if on_update:
            on_update({**result, "error": " | ".join(errors)})
    fitness, precision = result["fitness"], result["precision"]
    result["f1"] = f1_score(fitness, precision) if fitness is not None and precision is not None else None
    completed = sum(result[metric + "_status"] == "ok" for metric in ("fitness", "precision"))
    result["status"] = ("failed", "partial", "ok")[completed]
    result["error"] = " | ".join(errors)
    result["evaluation_seconds"] = time.perf_counter() - started
    return result


def gap(training_value, test_value):
    return None if training_value is None or test_value is None else training_value - test_value


def marked_graph(model):
    """A weighted, labelled Petri net graph including both markings."""
    import networkx as nx

    graph = nx.MultiDiGraph()
    for place in model.net.places:
        graph.add_node(id(place), kind="place", initial=model.initial_marking.get(place, 0),
            final=model.final_marking.get(place, 0))
    for transition in model.net.transitions:
        graph.add_node(id(transition), kind="transition", label=transition.label)
    for arc in model.net.arcs:
        graph.add_edge(id(arc.source), id(arc.target), weight=getattr(arc, "weight", 1))
    return graph


def same_marked_graph(left, right):
    """Use exact isomorphism, not a topology hash alone, before metric reuse."""
    import networkx as nx

    def edge_weights(edges):
        return sorted(attributes.get("weight", 1) for attributes in edges.values())

    return nx.is_isomorphic(left, right, node_match=lambda a, b: a == b,
                            edge_match=lambda a, b: edge_weights(a) == edge_weights(b))
