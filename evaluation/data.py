#!/usr/bin/env python3
"""Clean XES metadata and create deterministic evaluation data splits.

The cleaned XES files retain only:

* trace ``concept:name``;
* event ``concept:name``; and
* event ``time:timestamp`` when present.

For every input log, the script writes one complete cleaned log and six
trace-level random partitions: 20% for parameter screening and five 16%
cross-validation buckets. Assignment is reproducible for a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TextIO
from xml.sax.saxutils import quoteattr


XES_NAMESPACE = "http://www.xes-standard.org/"
TRACE_NAME_KEY = "concept:name"
EVENT_NAME_KEY = "concept:name"
TIMESTAMP_KEY = "time:timestamp"
BUCKET_PROPORTIONS = (0.20, 0.16, 0.16, 0.16, 0.16, 0.16)
BUCKET_NAMES = tuple(f"bucket_{index}.xes" for index in range(6))


@dataclass(frozen=True)
class DatasetJob:
    name: str
    input_path: Path
    output_root: Path
    seed: int


@dataclass(frozen=True)
class CleanEvent:
    name: str
    timestamp: str | None


class XesWriter:
    """Small streaming writer for the deliberately minimal XES format."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: TextIO | None = None

    def __enter__(self) -> "XesWriter":
        self._handle = self.path.open("w", encoding="utf-8", newline="\n")
        self._handle.write('<?xml version="1.0" encoding="utf-8" ?>\n')
        self._handle.write(
            '<log xes.version="1849-2016" xes.features="nested-attributes" '
            f'xmlns="{XES_NAMESPACE}">\n'
        )
        self._handle.write(
            '\t<extension name="Concept" prefix="concept" '
            'uri="http://www.xes-standard.org/concept.xesext" />\n'
        )
        self._handle.write(
            '\t<extension name="Time" prefix="time" '
            'uri="http://www.xes-standard.org/time.xesext" />\n'
        )
        return self

    def write_trace(self, trace_name: str, events: Sequence[CleanEvent]) -> None:
        if self._handle is None:
            raise RuntimeError("XES writer is not open")

        self._handle.write("\t<trace>\n")
        self._handle.write(
            f"\t\t<string key={quoteattr(TRACE_NAME_KEY)} "
            f"value={quoteattr(trace_name)} />\n"
        )
        for event in events:
            self._handle.write("\t\t<event>\n")
            self._handle.write(
                f"\t\t\t<string key={quoteattr(EVENT_NAME_KEY)} "
                f"value={quoteattr(event.name)} />\n"
            )
            if event.timestamp is not None:
                self._handle.write(
                    f"\t\t\t<date key={quoteattr(TIMESTAMP_KEY)} "
                    f"value={quoteattr(event.timestamp)} />\n"
                )
            self._handle.write("\t\t</event>\n")
        self._handle.write("\t</trace>\n")

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._handle is None:
            return
        if exc_type is None:
            self._handle.write("</log>\n")
        self._handle.close()
        self._handle = None


def local_name(tag: str) -> str:
    """Return an XML element name without its namespace."""

    return tag.rsplit("}", 1)[-1]


def count_traces(path: Path) -> int:
    """Count traces without loading the complete XES document into memory."""

    count = 0
    for _, element in ET.iterparse(path, events=("end",)):
        if local_name(element.tag) == "trace":
            count += 1
        element.clear()
    return count


def largest_remainder_sizes(total: int) -> list[int]:
    """Convert the configured proportions to integer sizes that sum to total."""

    exact = [total * proportion for proportion in BUCKET_PROPORTIONS]
    sizes = [math.floor(value) for value in exact]
    remaining = total - sum(sizes)
    ranked = sorted(
        range(len(exact)),
        key=lambda index: (-(exact[index] - sizes[index]), index),
    )
    for index in ranked[:remaining]:
        sizes[index] += 1
    return sizes


def create_assignments(trace_count: int, seed: int) -> tuple[list[int], list[int]]:
    """Return one deterministic bucket assignment per original trace index."""

    sizes = largest_remainder_sizes(trace_count)
    shuffled_indices = list(range(trace_count))
    random.Random(seed).shuffle(shuffled_indices)

    assignments = [-1] * trace_count
    cursor = 0
    for bucket_index, bucket_size in enumerate(sizes):
        for trace_index in shuffled_indices[cursor : cursor + bucket_size]:
            assignments[trace_index] = bucket_index
        cursor += bucket_size

    if any(bucket_index < 0 for bucket_index in assignments):
        raise RuntimeError("Not every trace received a bucket assignment")
    return assignments, sizes


def direct_attribute(element: ET.Element, key: str) -> str | None:
    """Read a direct XES attribute without searching nested events."""

    for child in element:
        if local_name(child.tag) == "event":
            continue
        if child.attrib.get("key") == key:
            return child.attrib.get("value")
    return None


def clean_trace(element: ET.Element, trace_index: int) -> tuple[str, list[CleanEvent], int]:
    """Extract the minimal retained data from one trace."""

    trace_name = direct_attribute(element, TRACE_NAME_KEY)
    if trace_name is None:
        raise ValueError(
            f"Trace {trace_index} has no direct {TRACE_NAME_KEY!r} attribute"
        )

    events: list[CleanEvent] = []
    missing_timestamps = 0
    for child in element:
        if local_name(child.tag) != "event":
            continue
        event_name = direct_attribute(child, EVENT_NAME_KEY)
        if event_name is None:
            raise ValueError(
                f"Trace {trace_index} contains an event without "
                f"{EVENT_NAME_KEY!r}"
            )
        timestamp = direct_attribute(child, TIMESTAMP_KEY)
        if timestamp is None:
            missing_timestamps += 1
        events.append(CleanEvent(name=event_name, timestamp=timestamp))

    return trace_name, events, missing_timestamps


def iter_trace_elements(path: Path) -> Iterable[ET.Element]:
    """Yield complete trace elements while clearing discarded log metadata."""

    inside_trace = False
    for event, element in ET.iterparse(path, events=("start", "end")):
        tag = local_name(element.tag)
        if event == "start" and tag == "trace":
            inside_trace = True
        elif event == "end" and tag == "trace":
            yield element
            element.clear()
            inside_trace = False
        elif event == "end" and not inside_trace:
            element.clear()


def safe_dataset_name(name: str) -> str:
    """Create a stable directory name while preventing path traversal."""

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid dataset name: {name!r}")
    return cleaned


def expected_output_paths(dataset_dir: Path) -> list[Path]:
    return [
        dataset_dir / "full_log.xes",
        *(dataset_dir / name for name in BUCKET_NAMES),
        dataset_dir / "preprocessing_manifest.json",
    ]


def process_dataset(job: DatasetJob, overwrite: bool) -> dict[str, object]:
    """Clean and split one XES log, returning its reproducibility manifest."""

    input_path = job.input_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input XES file does not exist: {input_path}")

    dataset_name = safe_dataset_name(job.name)
    output_root = job.output_root.expanduser().resolve()
    dataset_dir = output_root / dataset_name
    output_root.mkdir(parents=True, exist_ok=True)

    existing = [path for path in expected_output_paths(dataset_dir) if path.exists()]
    if existing and not overwrite:
        joined = "\n  ".join(str(path) for path in existing)
        raise FileExistsError(
            "Output files already exist. Use --overwrite to replace only the "
            f"generated files:\n  {joined}"
        )

    trace_count = count_traces(input_path)
    if trace_count == 0:
        raise ValueError(f"Input log contains no traces: {input_path}")
    assignments, expected_sizes = create_assignments(trace_count, job.seed)

    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{dataset_name}_", dir=output_root)
    )
    full_temp = temporary_dir / "full_log.xes"
    bucket_temps = [temporary_dir / name for name in BUCKET_NAMES]

    actual_trace_counts = [0] * len(BUCKET_NAMES)
    actual_event_counts = [0] * len(BUCKET_NAMES)
    total_events = 0
    missing_timestamps = 0

    try:
        with XesWriter(full_temp) as full_writer:
            bucket_contexts = [XesWriter(path) for path in bucket_temps]
            bucket_writers = [context.__enter__() for context in bucket_contexts]
            try:
                processed_traces = 0
                for trace_index, element in enumerate(iter_trace_elements(input_path)):
                    trace_name, events, missing = clean_trace(element, trace_index)
                    bucket_index = assignments[trace_index]

                    full_writer.write_trace(trace_name, events)
                    bucket_writers[bucket_index].write_trace(trace_name, events)

                    event_count = len(events)
                    total_events += event_count
                    missing_timestamps += missing
                    actual_trace_counts[bucket_index] += 1
                    actual_event_counts[bucket_index] += event_count
                    processed_traces += 1
            except BaseException:
                for context in reversed(bucket_contexts):
                    context.__exit__(*sys.exc_info())
                raise
            else:
                for context in reversed(bucket_contexts):
                    context.__exit__(None, None, None)

        if processed_traces != trace_count:
            raise RuntimeError(
                f"Trace count changed between passes: {trace_count} -> "
                f"{processed_traces}"
            )
        if actual_trace_counts != expected_sizes:
            raise RuntimeError(
                f"Unexpected split sizes: {actual_trace_counts}; "
                f"expected {expected_sizes}"
            )

        manifest: dict[str, object] = {
            "dataset": dataset_name,
            "source_file": str(input_path),
            "random_seed": job.seed,
            "sampling_unit": "trace",
            "retained_trace_attributes": [TRACE_NAME_KEY],
            "retained_event_attributes": [EVENT_NAME_KEY, TIMESTAMP_KEY],
            "full_log": {
                "file": "full_log.xes",
                "traces": trace_count,
                "events": total_events,
            },
            "splits": [
                {
                    "file": BUCKET_NAMES[index],
                    "role": (
                        "parameter_screening"
                        if index == 0
                        else "cross_validation_fold"
                    ),
                    "target_proportion": BUCKET_PROPORTIONS[index],
                    "traces": actual_trace_counts[index],
                    "events": actual_event_counts[index],
                }
                for index in range(len(BUCKET_NAMES))
            ],
            "events_without_timestamp": missing_timestamps,
        }
        manifest_temp = temporary_dir / "preprocessing_manifest.json"
        manifest_temp.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Stream-parse every generated XES document before it replaces a prior
        # generated file. This validates XML well-formedness without loading a
        # potentially large complete log into memory.
        generated_counts = [
            count_traces(path) for path in [full_temp, *bucket_temps]
        ]
        expected_generated_counts = [trace_count, *expected_sizes]
        if generated_counts != expected_generated_counts:
            raise RuntimeError(
                f"Generated XES trace counts are {generated_counts}; "
                f"expected {expected_generated_counts}"
            )

        dataset_dir.mkdir(parents=True, exist_ok=True)
        for source in [full_temp, *bucket_temps, manifest_temp]:
            os.replace(source, dataset_dir / source.name)
    finally:
        try:
            temporary_dir.rmdir()
        except OSError:
            # Leave a non-empty temporary directory intact for diagnosis.
            pass

    print(f"Prepared {dataset_name}: {trace_count} traces, {total_events} events")
    print(f"Output directory: {dataset_dir}")
    return manifest


def jobs_from_config(config_path: Path) -> list[DatasetJob]:
    config_path = config_path.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise ValueError("The preprocessing config must be a JSON object")

    config_dir = config_path.parent
    output_root_raw = config.get("output_root")
    if not isinstance(output_root_raw, str) or not output_root_raw.strip():
        raise ValueError("Config field 'output_root' must be a non-empty string")
    output_root = resolve_path(output_root_raw, config_dir)
    default_seed = int(config.get("seed", 42))

    datasets = config.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Config field 'datasets' must be a non-empty list")

    jobs: list[DatasetJob] = []
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, Mapping):
            raise ValueError(f"datasets[{index}] must be an object")
        name = dataset.get("name")
        input_raw = dataset.get("input")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"datasets[{index}].name must be a non-empty string")
        if not isinstance(input_raw, str) or not input_raw.strip():
            raise ValueError(f"datasets[{index}].input must be a non-empty string")
        jobs.append(
            DatasetJob(
                name=name,
                input_path=resolve_path(input_raw, config_dir),
                output_root=output_root,
                seed=int(dataset.get("seed", default_seed)),
            )
        )
    return jobs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Remove nonessential XES metadata and create a cleaned full log "
            "plus deterministic 20/16/16/16/16/16 trace-level splits."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Batch JSON configuration")
    source.add_argument("--input", type=Path, help="One input XES file")
    parser.add_argument("--dataset-name", help="Dataset name for --input mode")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Parent output directory for --input mode",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for --input mode (default: 42)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace previously generated files for the same dataset",
    )
    return parser


FULL_LOG_EVALUATION = "full_log_evaluation"
PARAMETER_SCREENING = "parameter_screening"
CROSS_VALIDATION = "cross_validation"
SINGLE_LOG_ROLES = {FULL_LOG_EVALUATION, PARAMETER_SCREENING}
EVALUATION_ROLES = SINGLE_LOG_ROLES | {CROSS_VALIDATION}
MANIFEST_FILENAME = "preprocessing_manifest.json"


@dataclass(frozen=True)
class ResolvedDatasetFiles:
    dataset: str
    data_directory: Path
    manifest_path: Path
    full_log: Path
    screening_log: Path
    cv_folds: tuple[Path, ...]
    full_log_traces: int
    full_log_events: int


def resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def _require(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required field: {context}.{key}")
    return mapping[key]


def _positive_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context} must be a positive integer")
    return value


def _manifest_file(data_directory: Path, raw_name: Any, context: str) -> Path:
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError(f"{context} must be a non-empty filename")
    relative = Path(raw_name)
    if relative.is_absolute() or len(relative.parts) != 1:
        raise ValueError(f"{context} must be a filename inside the dataset directory")
    return data_directory / relative


def load_dataset_files(
    dataset_config: Mapping[str, Any],
    config_dir: Path,
    *,
    check_paths: bool = True,
) -> ResolvedDatasetFiles:
    """Resolve files from one preprocessing manifest and validate its roles."""

    dataset = str(_require(dataset_config, "name", "dataset")).strip()
    if not dataset:
        raise ValueError("dataset.name must be a non-empty string")
    raw_directory = _require(dataset_config, "data_directory", f"dataset[{dataset}]")
    if not isinstance(raw_directory, str) or not raw_directory.strip():
        raise ValueError(f"dataset[{dataset}].data_directory must be a non-empty string")
    data_directory = resolve_path(raw_directory, config_dir)
    manifest_path = data_directory / MANIFEST_FILENAME

    if not manifest_path.is_file():
        if check_paths:
            raise FileNotFoundError(f"Preprocessing manifest does not exist: {manifest_path}")
        # Schema-only validation cannot infer custom manifest filenames, so use
        # the fixed convention produced by prepare_evaluation_logs.py.
        return ResolvedDatasetFiles(
            dataset=dataset,
            data_directory=data_directory,
            manifest_path=manifest_path,
            full_log=data_directory / "full_log.xes",
            screening_log=data_directory / "bucket_0.xes",
            cv_folds=tuple(data_directory / f"bucket_{index}.xes" for index in range(1, 6)),
            full_log_traces=1,
            full_log_events=1,
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid preprocessing manifest: {manifest_path}") from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Preprocessing manifest must contain a JSON object: {manifest_path}")
    manifest_dataset = str(_require(manifest, "dataset", "manifest"))
    if manifest_dataset != dataset:
        raise ValueError(
            f"Dataset mismatch: config uses {dataset!r}, but {manifest_path} "
            f"declares {manifest_dataset!r}"
        )

    full_entry = _require(manifest, "full_log", "manifest")
    if not isinstance(full_entry, Mapping):
        raise ValueError("manifest.full_log must be an object")
    full_log = _manifest_file(
        data_directory,
        _require(full_entry, "file", "manifest.full_log"),
        "manifest.full_log.file",
    )
    full_traces = _positive_int(
        _require(full_entry, "traces", "manifest.full_log"),
        "manifest.full_log.traces",
    )
    full_events = _positive_int(
        _require(full_entry, "events", "manifest.full_log"),
        "manifest.full_log.events",
    )

    splits = _require(manifest, "splits", "manifest")
    if not isinstance(splits, list) or not splits:
        raise ValueError("manifest.splits must be a non-empty list")
    screening_logs: list[Path] = []
    cv_folds: list[tuple[str, Path]] = []
    split_traces = 0
    seen_files: set[str] = set()
    for index, split in enumerate(splits):
        context = f"manifest.splits[{index}]"
        if not isinstance(split, Mapping):
            raise ValueError(f"{context} must be an object")
        raw_file = _require(split, "file", context)
        path = _manifest_file(data_directory, raw_file, f"{context}.file")
        if path.name in seen_files:
            raise ValueError(f"Duplicate split filename in manifest: {path.name}")
        seen_files.add(path.name)
        split_traces += _positive_int(_require(split, "traces", context), f"{context}.traces")
        role = str(_require(split, "role", context))
        if role == PARAMETER_SCREENING:
            screening_logs.append(path)
        elif role == "cross_validation_fold":
            cv_folds.append((path.name, path))
        else:
            raise ValueError(f"Unsupported split role {role!r} in {context}")

    if len(screening_logs) != 1:
        raise ValueError(
            f"Expected exactly one parameter-screening split, found {len(screening_logs)}"
        )
    if len(cv_folds) < 3:
        raise ValueError(f"Expected at least three cross-validation folds, found {len(cv_folds)}")
    if split_traces != full_traces:
        raise ValueError(
            f"Split trace counts sum to {split_traces}, but full log contains {full_traces}"
        )

    cv_folds.sort(key=lambda item: item[0])
    result = ResolvedDatasetFiles(
        dataset=dataset,
        data_directory=data_directory,
        manifest_path=manifest_path,
        full_log=full_log,
        screening_log=screening_logs[0],
        cv_folds=tuple(path for _, path in cv_folds),
        full_log_traces=full_traces,
        full_log_events=full_events,
    )
    if check_paths:
        missing = [path for path in (result.full_log, result.screening_log, *result.cv_folds) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Preprocessed XES files declared by the manifest are missing:\n  "
                + "\n  ".join(str(path) for path in missing)
            )
    return result


def resolve_single_log(
    dataset_config: Mapping[str, Any],
    evaluation_role: str,
    config_dir: Path,
    *,
    check_paths: bool = True,
) -> Path:
    if evaluation_role not in SINGLE_LOG_ROLES:
        raise ValueError(
            f"Single-log evaluation role must be one of {sorted(SINGLE_LOG_ROLES)}, "
            f"found {evaluation_role!r}"
        )
    files = load_dataset_files(dataset_config, config_dir, check_paths=check_paths)
    return files.full_log if evaluation_role == FULL_LOG_EVALUATION else files.screening_log


def resolve_cv_folds(
    dataset_config: Mapping[str, Any],
    config_dir: Path,
    *,
    check_paths: bool = True,
) -> Sequence[Path]:
    return load_dataset_files(dataset_config, config_dir, check_paths=check_paths).cv_folds


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.config is not None:
        if args.dataset_name is not None or args.output_root is not None:
            parser.error("--dataset-name and --output-root apply only to --input")
        jobs = jobs_from_config(args.config)
    else:
        if args.dataset_name is None or args.output_root is None:
            parser.error("--input requires --dataset-name and --output-root")
        jobs = [
            DatasetJob(
                name=args.dataset_name,
                input_path=args.input,
                output_root=args.output_root,
                seed=args.seed,
            )
        ]

    for job in jobs:
        process_dataset(job, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
