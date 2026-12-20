"""Shared time limits and atomic result storage."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import signal
from contextlib import contextmanager
from pathlib import Path


class OperationTimeout(TimeoutError):
    pass


@contextmanager
def time_limit(seconds, operation):
    if seconds is None:
        yield
        return

    def handler(signum, frame):
        raise OperationTimeout(f"{operation} exceeded {seconds:g} seconds")

    previous_handler = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def number(value):
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.10g}" if math.isfinite(value) else ""
    return value


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    """Replace a CSV only after its complete new contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in fields})
    temporary_path.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def safe_name(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value).strip("_") or "dataset"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib,
            "file_digest") else _stream_hash(file)


def _stream_hash(file):
    # Python 3.10, the original project environment, has no file_digest.
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


class ResultStore:
    """One row per experiment identity; checkpoint every completed attempt."""

    def __init__(self, path, fields, key_fields, resume=True):
        self.path = Path(path)
        self.fields = list(fields)
        self.key_fields = tuple(key_fields)
        self._rows = {}
        if resume and self.path.is_file():
            with self.path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames != self.fields:
                    raise ValueError(f"Incompatible CSV schema: {self.path}. Use a new run directory.")
                for row in reader:
                    key = self.key(row)
                    if key in self._rows:
                        raise ValueError(f"Duplicate experiment key {key} in {self.path}")
                    self._rows[key] = row

    def key(self, row):
        return tuple(str(row[field]) for field in self.key_fields)

    @property
    def rows(self):
        return list(self._rows.values())

    def find(self, row):
        return self._rows.get(self.key(row))

    def upsert(self, row):
        self._rows[self.key(row)] = dict(row)
        write_csv(self.path, self.fields, self.rows)


def successful(row):
    return row is not None and row.get("status") == "ok"


def run_directory(config, runtime, input_files, overwrite=False):
    """Permit subset/grid reruns, but reject different inputs or scientific settings.

    Each dataset is recorded once. Config snapshots are retained only when they
    change. A changed implementation or input requires a new run name.
    """
    import importlib.metadata
    import os
    import platform

    directory = Path(config["output"]["directory"]) / config["run_name"]
    if directory.exists() and any(directory.iterdir()) and not (config["output"]["resume"] or overwrite):
        raise FileExistsError(f"Run directory already exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    source_root = Path(__file__).resolve().parents[1]
    source_files = sorted([*source_root.joinpath("evaluation").glob("*.py"), *source_root.joinpath("src").glob("*.py")])
    versions = {}
    for package in ("pm4py", "networkx", "numpy", "pandas", "scipy", "cvxopt", "graphviz", "lxml"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    identity = {
        "evaluation_type": config["evaluation_type"],
        "automatic_parameters": config["automatic_parameters"],
        "conformance": config["conformance"],
        "inductive": {key: config["methods"].get("inductive_miner", {}).get(key,
            False) for key in ("multi_processing", "disable_fallthroughs")},
        "source_hash": fingerprint({str(path.relative_to(source_root)): file_hash(path) for path in source_files}),
        "python": platform.python_version(), "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "packages": versions,
        "pm4py_runtime": getattr(runtime.pm4py, "__version__", "unknown"),
    }
    if config["evaluation_type"] == "cross_validation":
        identity["screening_source_hash"] = file_hash(config["screening_results_file"])
    datasets = {dataset: {Path(path).name: file_hash(path) for path in paths} for dataset, paths in input_files.items()}
    context_path = directory / "run_context.json"
    if context_path.exists():
        context = json.loads(context_path.read_text(encoding="utf-8"))
        if identity != context["identity"]:
            raise ValueError("Run context changed (code, environment or experiment settings). Choose a new run_name.")
        for dataset, files in datasets.items():
            if dataset in context["inputs"] and files != context["inputs"][dataset]:
                raise ValueError(f"Input files changed for {dataset}. Choose a new run_name.")
        context["inputs"].update(datasets)
    else:
        if any(directory.iterdir()):
            raise ValueError(f"Existing outputs without run_context.json: {directory}. Use a new run_name.")
        context = {"identity": identity, "inputs": datasets}
    context["status"] = "running"
    write_json(context_path, context)
    # Keep one complete resolved config per distinct invocation configuration.
    snapshot = directory / "configs" / (fingerprint(config)[:16] + ".json")
    if not snapshot.exists():
        write_json(snapshot, config)
    return directory


def complete_run(run_dir):
    path = Path(run_dir) / "run_context.json"
    context = json.loads(path.read_text(encoding="utf-8"))
    context["status"] = "complete"
    write_json(path, context)
