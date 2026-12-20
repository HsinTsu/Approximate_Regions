"""Self-contained evaluation smoke tests using synthetic logs and a mock runtime.

These tests check execution logic, not the scientific quality of discovered nets.
Run from the repository root with ``python -m unittest discover -s tests -v``.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace

from evaluation import data, discovery, metrics, parameters, selection
from evaluation.config import load_config, parameter_grid
from evaluation.run_evaluation import execute
from evaluation.utils import ResultStore, file_hash, read_csv

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "evaluation" / "configs" / "tests_examples"


class Log(list):
    def __init__(self, iterable=(), **metadata):
        super().__init__(iterable)
        self.__dict__.update(metadata)


class Trace(list):
    def __init__(self, name, events):
        super().__init__(events)
        self.attributes = {"concept:name": name}


def read_log(path):
    log = Log()
    for trace in ET.parse(path).getroot():
        if data.local_name(trace.tag) != "trace":
            continue
        name = data.direct_attribute(trace, "concept:name")
        events = [{attribute.get("key"): attribute.get("value") for attribute in event} for event in trace if data.local_name(event.tag) == "event"]
        log.append(Trace(name, events))
    return log


@dataclasses.dataclass(frozen=True)
class Arc:
    source: str
    label: str
    target: str
    freq: int


class TS:
    def __init__(self, states, arcs):
        self.states = set(states)
        self.arcs = set(arcs)

    def labels(self):
        return {arc.label for arc in self.arcs}


class Node:
    def __init__(self, name, label=None):
        self.name = name
        self.label = label


class NetArc:
    def __init__(self, source, target, weight=1):
        self.source = source
        self.target = target
        self.weight = weight


def make_net(label="a", initial_tokens=1, weight=1):
    p, q, t = Node("p"), Node("q"), Node("t", label)
    net = SimpleNamespace(places={p, q}, transitions={t}, arcs={NetArc(p, t, weight), NetArc(t, q)})
    return net, {p: initial_tokens}, {q: 1}


class FakeRuntime:
    """Record discovery arguments and provide deterministic small test doubles."""
    def __init__(self):
        self.calls = []
        self.exported_logs = {}
        self.fail_precision = False
        self.fail_discovery = False
        self.Event = dict
        self.EventLog = Log
        self.xes_importer = SimpleNamespace(apply=read_log)
        self.xes_exporter = SimpleNamespace(apply=self.export_xes)
        self.pm4py = SimpleNamespace(__version__="test-double", discover_petri_net_inductive=self.inductive,
                                     discover_petri_net_ilp=self.ilp, write_pnml=self.write_pnml,
                                     read_pnml=self.read_pnml, save_vis_petri_net=lambda *a, **k: None)

    def export_xes(self, log, path):
        Path(path).write_text("mock export")
        self.exported_logs[path] = log

    def xes_to_ts(self, path, **kwargs):
        self.calls.append(("TS", dict(kwargs), len(self.exported_logs[path])))
        return TS({"s0", "s1"}, {Arc("s0", "a", "s1", 10), Arc("s1", "b", "s1", 3)}), set()

    def isolate_self_loop_arcs(self, ts, **kwargs):
        self.calls.append(("loops", dict(kwargs)))
        loops = {arc for arc in ts.arcs if arc.source == arc.target}
        return TS(ts.states, ts.arcs - loops), loops

    def get_violation_cost_fn(self, name):
        return name

    def approximate_label_splitting_algo(self, ts, cost, **kwargs):
        self.calls.append(("AR", cost, dict(kwargs), sorted(ts.labels())))
        if self.fail_discovery:
            raise RuntimeError("synthetic discovery failure")
        return SimpleNamespace(minimal_strict_regions={frozenset({"s0"})}, approximate_regions={frozenset({"s1"})}, split_ts=ts)

    def classical_label_splitting_algo(self, ts):
        self.calls.append(("CLS", sorted(ts.labels())))
        return SimpleNamespace(minimal_strict_regions={frozenset({"s0"})}, approximate_regions=set(), split_ts=ts)

    def convert_regions_to_places(self, ts, strict_regions, approximate_regions, **kwargs):
        self.calls.append(("places", len(strict_regions), len(approximate_regions), dict(kwargs)))
        return list(strict_regions | approximate_regions)

    def places_to_petri_net(self, places, **kwargs):
        self.calls.append(("PN", len(places), sorted(kwargs["labels"]), len(kwargs["self_loop_arcs"]), kwargs.get("invalid_cleanup", True)))
        return make_net()

    def inductive(self, log, **kwargs):
        self.calls.append(("IM", len(log), dict(kwargs), log[0][0]["concept:name"], log[0][-1]["concept:name"]))
        return make_net()

    def ilp(self, log, **kwargs):
        self.calls.append(("ILP", len(log), dict(kwargs), log[0][0]["concept:name"], log[0][-1]["concept:name"]))
        return make_net()

    def fitness_alignments(self, log, net, im, fm, **kwargs):
        self.calls.append(("fitness", len(log), dict(kwargs)))
        assert all(trace[0]["concept:name"] == "__START__" and trace[-1]["concept:name"] == "__END__" for trace in log)
        # Distinguish average trace fitness from log_fitness.
        return {"average_trace_fitness": .8 + len(log) / 100000, "log_fitness": .4}

    def precision_alignments(self, log, net, im, fm, **kwargs):
        self.calls.append(("precision", len(log), dict(kwargs)))
        if self.fail_precision:
            raise RuntimeError("synthetic precision failure")
        return .9

    def write_pnml(self, net, im, fm, path):
        # File-backed test double allows restart/resume testing without PM4Py.
        Path(path).write_text(json.dumps({"label": next(iter(net.transitions)).label, "initial_tokens": next(iter(im.values())), "weight": next(arc.weight for arc in net.arcs if arc.target in net.transitions)}))

    def read_pnml(self, path):
        return make_net(**json.loads(Path(path).read_text()))


def prepare_log(root, dataset="synthetic", count=50):
    raw = root / f"{dataset}.xes"
    with data.XesWriter(raw) as writer:
        for index in range(count):
            labels = ("a", "c", "b") if index % 5 == 0 else ("a", "b")
            writer.write_trace(str(index), [data.CleanEvent(label, None) for label in labels])
    return raw


def prepare_dataset(root, dataset="synthetic", count=50):
    raw = prepare_log(root, dataset, count)
    data.process_dataset(data.DatasetJob(dataset, raw, root / "processed", 42), False)
    return root / "processed" / dataset


def config_for(name, output_directory, data_root, datasets=("synthetic",)):
    config = load_config(CONFIGS / name, check_paths=False)
    config["data_root"] = str(data_root)
    config["datasets"] = list(datasets)
    config["output"].update(directory=str(output_directory), save_models=False, save_plots=False)
    return config


class EvaluationTests(unittest.TestCase):
    def test_published_configs(self):
        for name in ("full_log.json", "parameter_screening.json"):
            config = load_config(CONFIGS / name, check_paths=False)
            self.assertEqual(len(config["datasets"]) * len(list(parameter_grid(config))), 150)
        for path in CONFIGS.glob("*.json"):
            load_config(path, check_paths=False)
        config = load_config(CONFIGS / "cross_validation.json", check_paths=False)
        config["screening_results_file"] = str(ROOT / "reference" / "appendix_selected_models.csv")
        models, _ = selection.load_selected_models(config)
        self.assertEqual(sum(len(items) for items in models.values()), 64)

    def test_data_and_parameter_derivation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = prepare_dataset(root)
            raw = root / "synthetic.xes"
            data.process_dataset(data.DatasetJob("synthetic", raw, root / "repeat", 42), False)
            for path in dataset.glob("*.xes"):
                self.assertEqual(file_hash(path), file_hash(root / "repeat" / "synthetic" / path.name))
            full_log = read_log(dataset / "full_log.xes")
            buckets = [read_log(dataset / f"bucket_{index}.xes") for index in range(6)]
            self.assertEqual([len(bucket) for bucket in buckets], [10, 8, 8, 8, 8, 8])
            trace_ids = [trace.attributes["concept:name"] for bucket in buckets for trace in bucket]
            self.assertEqual(len(set(trace_ids)), 50)
            self.assertEqual(set(trace_ids), {trace.attributes["concept:name"] for trace in full_log})
            policy = load_config(CONFIGS / "pizza_full_log.json", check_paths=False)["automatic_parameters"]
            basis = parameters.derive_log_parameter_basis(full_log, policy)
            self.assertEqual((basis.event_count, basis.trace_count, basis.label_count, basis.window), (110, 50, 3, 3))
            derived = parameters.derive_discovery_parameters(basis, 1, policy)
            self.assertEqual((derived.min_self_loop_freq_amount, derived.min_freq_to_trigger_label_splitting,
                              derived.min_crossing_freq_amount), (4, 4, 1))
            files = data.load_dataset_files({"name": "synthetic", "data_directory": str(dataset)}, root)
            self.assertEqual(len(files.cv_folds), 5)

    def test_mock_workflows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = prepare_dataset(root)
            for name in ("pizza_full_log.json", "pizza_screening.json"):
                config = config_for(name, root / "out", dataset.parent)
                runtime = FakeRuntime()
                directory = execute(config, runtime)
                rows = read_csv(directory / "model_results.csv")
                self.assertEqual(len(rows), 7)
                self.assertTrue(all(row["status"] == "ok" for row in rows))
                self.assertEqual(sum(call[0] == "TS" for call in runtime.calls), 1)
                resumed = FakeRuntime()
                execute(config, resumed)
                self.assertEqual(resumed.calls, [])
            cv = config_for("pizza_cv.json", root / "out", dataset.parent)
            cv["screening_results_file"] = str(directory / "selected_models.csv")
            cv_dir = execute(cv, FakeRuntime())
            rows = read_csv(cv_dir / "outer_fold_results.csv")
            self.assertEqual(len(rows), 25)
            self.assertEqual(len(read_csv(cv_dir / "aggregate_results.csv")), 5)
            for row in rows:
                self.assertEqual(row["status"], "ok")
                self.assertEqual((int(row["train_cases"]), int(row["test_cases"])), (32, 8))
                self.assertNotIn(row["test_bucket"], row["train_buckets"].split(";"))
                self.assertNotIn("bucket_0.xes", row["train_buckets"])
            cv["methods"] = {"inductive_miner": {"multi_processing": False, "disable_fallthroughs": False}}
            runtime = FakeRuntime()
            execute(cv, runtime, overwrite=True)
            self.assertEqual(sum(call[0] == "IM" for call in runtime.calls), 5)
            self.assertEqual(len(read_csv(cv_dir / "outer_fold_results.csv")), 25)

    def test_partial_resume_from_saved_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = prepare_dataset(root)
            config = config_for("pizza_full_log.json", root / "out", dataset.parent)
            config["methods"] = {"inductive_miner": {"noise_thresholds": [.2], "multi_processing": False, "disable_fallthroughs": False}}
            config["output"]["save_models"] = True
            runtime = FakeRuntime()
            runtime.fail_precision = True
            directory = execute(config, runtime)
            row = read_csv(directory / "model_results.csv")[0]
            self.assertEqual(row["status"], "partial")
            self.assertEqual(row["fitness_status"], "ok")
            runtime = FakeRuntime()
            execute(config, runtime)
            row = read_csv(directory / "model_results.csv")[0]
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["discovery_reused"], "true")
            self.assertEqual(row["fitness_reused"], "true")
            self.assertEqual([call[0] for call in runtime.calls], ["precision"])

    def test_interrupted_metric_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = prepare_dataset(root)
            config = config_for("pizza_screening.json", root / "out", dataset.parent)
            config["methods"] = {"inductive_miner": {"noise_thresholds": [.2], "multi_processing": False, "disable_fallthroughs": False}}
            config["output"]["save_models"] = True
            runtime = FakeRuntime()
            def interrupt(*args, **kwargs):
                raise KeyboardInterrupt("test interrupted precision")
            runtime.precision_alignments = interrupt
            with self.assertRaises(KeyboardInterrupt):
                execute(config, runtime)
            directory = root / "out" / config["run_name"]
            row = read_csv(directory / "model_results.csv")[0]
            self.assertEqual(row["status"], "running")
            self.assertEqual(row["fitness_status"], "ok")
            self.assertEqual(json.loads((directory / "run_context.json").read_text())["status"], "running")
            self.assertFalse((directory / "selected_models.csv").exists())
            runtime = FakeRuntime()
            execute(config, runtime)
            self.assertEqual([call[0] for call in runtime.calls], ["precision"])
            self.assertEqual(read_csv(directory / "model_results.csv")[0]["status"], "ok")
            self.assertEqual(json.loads((directory / "run_context.json").read_text())["status"], "complete")
            self.assertTrue((directory / "selected_models.csv").is_file())


    def test_timeout_and_marked_graph(self):
        from evaluation.utils import OperationTimeout, time_limit
        with self.assertRaises(OperationTimeout):
            with time_limit(.01, "test"):
                time.sleep(.1)
        a, b, c = [discovery.DiscoveredModel(*make_net(**kwargs), {}, 0) for kwargs in ({}, {"initial_tokens": 2}, {"weight": 2})]
        self.assertEqual(metrics.model_signature(a.net), metrics.model_signature(b.net))
        self.assertFalse(metrics.same_marked_graph(metrics.marked_graph(a), metrics.marked_graph(b)))
        self.assertFalse(metrics.same_marked_graph(metrics.marked_graph(a), metrics.marked_graph(c)))
        self.assertTrue(metrics.same_marked_graph(metrics.marked_graph(a), metrics.marked_graph(discovery.DiscoveredModel(*make_net(), {}, 0))))


    def test_atomic_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            store = ResultStore(path, ["id", "value"], ["id"])
            store.upsert({"id": "a", "value": 1})
            store.upsert({"id": "b", "value": 2})
            store.upsert({"id": "a", "value": 3})
            resumed = ResultStore(path, ["id", "value"], ["id"])
            self.assertEqual(len(resumed.rows), 2)
            self.assertEqual(resumed.find({"id": "a"})["value"], "3")
            self.assertFalse(path.with_suffix(".csv.tmp").exists())


    def test_cross_dataset_cache_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset, count in (("small", 10), ("larger", 20)):
                raw = root / (dataset + ".xes")
                with data.XesWriter(raw) as writer:
                    for i in range(count):
                        writer.write_trace(str(i), [data.CleanEvent("a", None), data.CleanEvent("b", None)])
                data.process_dataset(data.DatasetJob(dataset, raw, root / "processed", 42), False)
            config = config_for("pizza_full_log.json", root / "out", root / "processed")
            config["datasets"] = ["small", "larger"]
            config["methods"] = {"inductive_miner": {"noise_thresholds": [.2, .4], "multi_processing": False, "disable_fallthroughs": False}}
            runtime = FakeRuntime()
            directory = execute(config, runtime)
            rows = read_csv(directory / "model_results.csv")
            self.assertEqual(len(rows), 4)
            self.assertEqual([row["fitness_reused"] for row in rows], ["false", "true", "false", "true"])
            self.assertNotEqual(rows[0]["fitness"], rows[2]["fitness"])
            self.assertEqual(sum(call[0] == "fitness" for call in runtime.calls), 2)
            changed_file = root / "processed" / "small" / "full_log.xes"
            changed_file.write_text(changed_file.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Input files changed"):
                execute(config, FakeRuntime())


if __name__ == "__main__":
    unittest.main()
