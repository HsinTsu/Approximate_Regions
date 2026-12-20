"""Deterministic input-dependent parameters for the evaluation pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


TECHNICAL_LABELS = {"__START__", "__END__"}


@dataclass(frozen=True)
class LogParameterBasis:
    event_count: int
    trace_count: int
    label_count: int
    max_trace_length: int
    window: int


@dataclass(frozen=True)
class DerivedDiscoveryParameters:
    event_count: int
    trace_count: int
    label_count: int
    state_count: int
    max_trace_length: int
    window: int
    min_self_loop_freq_amount: int
    min_freq_to_trigger_label_splitting: int
    min_crossing_freq_amount: int

    def as_metadata(self) -> dict[str, int]:
        return {
            "derivation_event_count": self.event_count,
            "derivation_trace_count": self.trace_count,
            "derivation_label_count": self.label_count,
            "derivation_state_count": self.state_count,
            "derivation_max_trace_length": self.max_trace_length,
            "derived_window": self.window,
            "min_self_loop_freq_amount": self.min_self_loop_freq_amount,
            "min_freq_to_trigger_label_splitting": (
                self.min_freq_to_trigger_label_splitting
            ),
            "min_crossing_freq_amount": self.min_crossing_freq_amount,
        }


def validate_automatic_parameters(policy: Any, context: str) -> None:
    if not isinstance(policy, Mapping):
        raise ValueError(f"{context} must be an object")
    required = (
        "view",
        "direction",
        "activity_key",
        "window_quantile",
        "c_loop",
        "c_split",
        "c_cross",
        "min_self_loop_freq_ratio_to_state",
        "min_main_behaviour_coverage_ratio",
        "min_crossing_freq_ratio",
    )
    for key in required:
        if key not in policy:
            raise ValueError(f"Missing required configuration key: {context}.{key}")
    if policy["view"] != "set":
        raise ValueError(f"{context}.view must be 'set'")
    if policy["direction"] != "backward":
        raise ValueError(f"{context}.direction must be 'backward'")
    if not isinstance(policy["activity_key"], str) or not policy["activity_key"].strip():
        raise ValueError(f"{context}.activity_key must be a non-empty string")
    for key in ("window_quantile", "min_self_loop_freq_ratio_to_state", "min_crossing_freq_ratio"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
            raise ValueError(f"{context}.{key} must be in (0, 1]")
    coverage = policy["min_main_behaviour_coverage_ratio"]
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not 0 < float(coverage) <= 1:
        raise ValueError(
            f"{context}.min_main_behaviour_coverage_ratio must be in (0, 1]"
        )
    for key in ("c_loop", "c_split", "c_cross"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
            raise ValueError(f"{context}.{key} must be a positive number")


def _business_trace_length(trace: Any, activity_key: str) -> int:
    return sum(
        1
        for event in trace
        if str(event.get(activity_key, "")) not in TECHNICAL_LABELS
    )


def _higher_quantile(values: list[int], probability: float) -> int:
    if not values:
        raise ValueError("Cannot derive a window from an empty trace collection")
    ordered = sorted(values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return int(ordered[index])


def derive_log_parameter_basis(
    log: Any,
    policy: Mapping[str, Any],
) -> LogParameterBasis:
    activity_key = str(policy["activity_key"])
    trace_lengths = [_business_trace_length(trace, activity_key) for trace in log]
    if not trace_lengths or sum(trace_lengths) <= 0:
        raise ValueError("The discovery input must contain at least one business event")
    labels = {
        str(event.get(activity_key))
        for trace in log
        for event in trace
        if event.get(activity_key) is not None
        and str(event.get(activity_key)) not in TECHNICAL_LABELS
    }
    if not labels:
        raise ValueError(f"No business labels were found using activity key {activity_key!r}")
    event_count = sum(trace_lengths)
    max_trace_length = max(trace_lengths)
    window = max(
        1,
        min(
            max_trace_length,
            _higher_quantile(trace_lengths, float(policy["window_quantile"])),
        ),
    )
    return LogParameterBasis(
        event_count=event_count,
        trace_count=len(trace_lengths),
        label_count=len(labels),
        max_trace_length=max_trace_length,
        window=window,
    )


def derive_discovery_parameters(
    basis: LogParameterBasis,
    state_count: int,
    policy: Mapping[str, Any],
) -> DerivedDiscoveryParameters:
    """Derive global frequency floors from the mean business-label frequency.

    The initial TS state count is retained for diagnostics and reproducibility;
    it does not scale any of the three absolute thresholds.
    """
    if state_count <= 0:
        raise ValueError("state_count must be positive")
    mean_label_frequency = basis.event_count / basis.label_count
    loop_amount = max(
        1,
        int(round(float(policy["c_loop"]) * mean_label_frequency)),
    )
    split_amount = max(
        1,
        int(round(float(policy["c_split"]) * mean_label_frequency)),
    )
    crossing_amount = max(
        1,
        int(round(float(policy["c_cross"]) * mean_label_frequency)),
    )
    return DerivedDiscoveryParameters(
        event_count=basis.event_count,
        trace_count=basis.trace_count,
        label_count=basis.label_count,
        state_count=state_count,
        max_trace_length=basis.max_trace_length,
        window=basis.window,
        min_self_loop_freq_amount=loop_amount,
        min_freq_to_trigger_label_splitting=split_amount,
        min_crossing_freq_amount=crossing_amount,
    )
