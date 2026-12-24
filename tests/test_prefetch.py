import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch
import urllib.error

from PIL import Image

PACKAGE = "prefetch_tests_package"
ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package


def module(name):
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", ROOT / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


planning = module("planning")
provider = module("provider")
worker_module = module("worker")
adapter = module("tools/adapt_workflow")


def queued(number, token):
    return (number, str(number), {"p": {"class_type": planning.PROMPT_NODE,
            "inputs": {"request_json": json.dumps({"token": token})}}}, {}, ["p"])


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.running, self.pending, self.calls = [], [], []

        def generate(request, cancelled, event):
            self.calls.append(request["token"])
            event("api_attempt")
            return {"response": request["token"]}

        self.worker = worker_module.PrefetchWorker(lambda: (list(self.running), list(self.pending)), generate)

    def consume(self, token):
        return self.worker.wait(token, lambda: None, timeout=0.2)

    def test_ten_thousand_pending_jobs_do_not_generate_until_execution(self):
        self.pending = [queued(i, str(i)) for i in range(10000)]
        self.worker.run_once()
        self.assertEqual(self.calls, [])

    def test_only_one_job_ahead_and_only_after_current_consumed(self):
        self.running = [queued(0, "a")]
        self.pending = [queued(i, str(i)) for i in range(1, 100)]
        self.worker.run_once()
        self.worker.run_once()
        self.assertEqual(self.calls, ["a"])
        self.consume("a")
        for _ in range(5):
            self.worker.run_once()
        self.assertEqual(self.calls, ["a", "1"])
        self.running = [self.pending.pop(0)]
        self.consume("1")
        self.worker.run_once()
        self.assertEqual(self.calls, ["a", "1", "2"])
        self.assertEqual(len(self.worker.results), 2)

    def test_cancel_queue_does_not_start_remaining_jobs(self):
        self.running = [queued(0, "a")]
        self.pending = [queued(1, "b"), queued(2, "c")]
        self.worker.run_once()
        self.consume("a")
        self.worker.run_once()
        self.pending.clear()
        self.worker.run_once()
        self.assertEqual(self.calls, ["a", "b"])
        self.assertNotIn("b", self.worker.results)

    def test_follows_actual_priority_queue_head(self):
        self.running = [queued(0, "a")]
        self.pending = [queued(9, "later"), queued(1, "next")]
        self.worker.run_once()
        self.consume("a")
        self.worker.run_once()
        self.assertEqual(self.calls, ["a", "next"])

    def test_no_lookahead_across_unrelated_workflow(self):
        self.running = [queued(0, "a")]
        self.pending = [(1, "other", {}, {}, []), queued(2, "b")]
        self.worker.run_once()
        self.consume("a")
        self.worker.run_once()
        self.assertEqual(self.calls, ["a"])

    def test_unused_prompt_node_does_not_spend_quota(self):
        item = list(queued(0, "unused"))
        item[2]["other"] = {"class_type": "PreviewImage", "inputs": {}}
        item[4] = ["other"]
        self.running = [tuple(item)]
        self.worker.run_once()
        self.assertEqual(self.calls, [])

    def test_error_stops_workflow_and_does_not_prefetch(self):
        def fail(*args):
            raise provider.ProviderError("HTTP 429")
        self.worker.generate = fail
        self.running = [queued(0, "a")]
        self.pending = [queued(1, "b")]
        self.worker.run_once()
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.consume("a")
        self.worker.run_once()
        self.assertEqual(self.worker.counts["started"], 1)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.queued_outputs = Mock(return_value=None)
        self.planner = planning.Planner(self.queued_outputs)

    def test_disconnected_incomplete_prefetch_node_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "image.png")
            path.write_bytes(b"image")
            graph = {
                "p": {"class_type": planning.PROMPT_NODE,
                      "inputs": {"image_path": str(path), "user_input": "selected scenario"}},
                "unused": {"class_type": planning.PROMPT_NODE, "inputs": {}},
                "render": {"class_type": "NBPrefetchTestRender", "inputs": {"prompt": ["p", 0]}},
            }
            result = self.planner.prepare(graph, "client", ["render"])
            request = planning.request_from_graph(result, ["render"])
            self.assertEqual(request["image_path"], str(path))
            self.assertEqual(request["user_input"], "selected scenario")
            self.assertEqual(result["unused"], graph["unused"])
            self.assertNotIn("request_json", graph["p"]["inputs"])
            self.queued_outputs.assert_not_called()

    def test_two_connected_prefetch_nodes_report_actual_problem(self):
        graph = {"a": {"class_type": planning.PROMPT_NODE, "inputs": {}},
                 "b": {"class_type": planning.PROMPT_NODE, "inputs": {}},
                 "render": {"class_type": "Output", "inputs": {"a": ["a", 0], "b": ["b", 0]}}}
        with self.assertRaisesRegex(planning.PlanningError, "Multiple connected"):
            self.planner.prepare(graph, "client", ["render"])

    def test_unused_prefetch_nodes_do_not_prepare_requests(self):
        graph = {"p": {"class_type": planning.PROMPT_NODE, "inputs": {}},
                 "other": {"class_type": "Output", "inputs": {}}}
        for outputs in (["other"], []):
            with self.subTest(outputs=outputs):
                self.assertEqual(self.planner.prepare(graph, "client", outputs), graph)

    def test_partial_execution_ignores_other_connected_prompt_branch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "image.png")
            path.write_bytes(b"image")
            graph = {"p": {"class_type": planning.PROMPT_NODE, "inputs": {"image_path": str(path)}},
                     "other_prompt": {"class_type": planning.PROMPT_NODE, "inputs": {}},
                     "render": {"class_type": "Output", "inputs": {"prompt": ["p", 0]}},
                     "other_output": {"class_type": "Output", "inputs": {"prompt": ["other_prompt", 0]}}}
            result = self.planner.prepare(graph, "client", ["render"])
            self.assertIsNotNone(planning.request_from_graph(result, ["render"]))
            self.assertNotIn("request_json", result["other_prompt"]["inputs"])

    def test_uses_queued_outputs_from_any_image_source_and_creates_fresh_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder, name) for name in ("first.jpg", "second.jpg")]
            for path in paths:
                path.write_bytes(b"image")
            self.queued_outputs.side_effect = [("first", str(paths[0])), ("second", str(paths[1]))]
            graph = {"q": {"class_type": "Custom Image Source", "inputs": {}},
                     "p": {"class_type": planning.PROMPT_NODE,
                           "inputs": {"image_path": ["q", 1], "user_input": ["q", 0], "seed": 42}}}
            first = self.planner.prepare(graph, "client")
            request = planning.request_from_graph(first)
            self.assertEqual(request["image_path"], str(paths[0]))
            self.assertEqual(request["user_input"], "first")
            second = self.planner.prepare(first, "client")
            second_request = planning.request_from_graph(second)
            self.assertNotEqual(request["token"], second_request["token"])
            self.assertEqual(second_request["image_path"], str(paths[1]))
            self.assertEqual(second["q"], graph["q"])
            self.assertEqual(second["p"]["inputs"]["image_path"], ["q", 1])
            self.assertEqual(self.queued_outputs.call_count, 2)
            self.queued_outputs.assert_called_with(graph["q"], client_id="client", node_id="q")

    def test_only_selected_scenario_is_resolved_without_global_rng_changes(self):
        import random
        graph = {"r": {"class_type": "Random Number", "inputs": {"seed": 42, "minimum": 1,
                  "maximum": 1, "number_type": "integer"}},
                 "s": {"class_type": "CR Text Input Switch (4 way)",
                       "inputs": {"Input": ["r", 2], "text1": "chosen", "text2": ["gpu", 0]}},
                 "gpu": {"class_type": "KSampler", "inputs": {}}}
        state = random.getstate()
        self.assertEqual(planning.SelectionGraph(graph).value(["s", 0]), "chosen")
        self.assertEqual(random.getstate(), state)

    def test_rejects_arbitrary_node_execution(self):
        graph = {"x": {"class_type": "KSampler", "inputs": {}}}
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            planning.SelectionGraph(graph).value(["x", 0])


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "test.png"
        Image.new("RGB", (2048, 512), "red").save(self.path)
        self.request = {"image_path": str(self.path), "image_fingerprint": planning.fingerprint(self.path),
                        "endpoint_profile": "default", "model": "vision-model", "user_input": "Color?",
                        "max_retries": 0}
        profile_patch = patch.object(provider, "load_profile", return_value={
            "base_url": "https://private.example/v1", "api_key": "private-test-credential"})
        profile_patch.start()
        self.addCleanup(profile_patch.stop)

    def test_changed_image_is_rejected_before_any_api_attempt(self):
        self.path.write_bytes(b"changed")
        attempts = []
        with self.assertRaisesRegex(provider.ProviderError, "Image changed"):
            provider.generate(self.request, lambda: False, attempts.append)
        self.assertEqual(attempts, [])

    def test_http_error_does_not_expose_private_url_key_or_response(self):
        error = urllib.error.HTTPError("https://private.example/key", 401,
                                       "private-test-credential", {}, io.BytesIO(b"private response body"))
        with patch.object(provider.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(provider.ProviderError) as caught:
                provider.generate(self.request, lambda: False, lambda event: None)
        self.assertIn("HTTP 401", str(caught.exception))
        self.assertNotIn("private", str(caught.exception))

    def test_cancellation_prevents_retry_after_rate_limit(self):
        attempts = []
        self.request["max_retries"] = 2
        error = urllib.error.HTTPError("https://private.example", 429, "rate limit", {}, io.BytesIO(b"rate limited"))
        cancelled = False

        def limited(*args, **kwargs):
            nonlocal cancelled
            cancelled = True
            raise error

        with patch.object(provider.urllib.request, "urlopen", side_effect=limited):
            with self.assertRaisesRegex(provider.ProviderError, "cancelled"):
                provider.generate(self.request, lambda: cancelled, attempts.append)
        self.assertEqual(attempts, ["api_attempt"])


class AdapterTests(unittest.TestCase):
    def test_llm_connections_follow_names_in_both_frontend_save_formats(self):
        formats = [["images", "video", "user_input", "seed"],
                   ["images", "video", "endpoint", "model", "preset", "system_message",
                    "user_input", "temperature", "reasoning", "max_tokens", "top_p", "seed"]]
        for names in formats:
            with self.subTest(input_order=names):
                llm = {"id": 50, "type": "MNeMiC_LLMAPI", "inputs": [
                    {"name": name, "type": "STRING", "link": {"images": 79, "user_input": 47,
                     "seed": 70}.get(name)} for name in names], "outputs": [],
                    "widgets_values_named": {"model": "test-model", "system_message": "system",
                        "user_input": "user", "temperature": 0.8, "reasoning": "default",
                        "max_tokens": 0, "top_p": 1, "seed": 42, "max_retries": 2}}
                graph = {"id": "scenario", "inputNode": {"id": -10}, "inputs": [{}, {}, {}],
                    "nodes": [llm], "links": [
                        {"id": link, "origin_id": origin, "origin_slot": 0, "target_id": 50,
                         "target_slot": names.index(name), "type": "STRING"}
                        for link, origin, name in [(79, 71, "images"), (47, 62, "user_input"),
                                                   (70, -10, "seed")]]}
                workflow = {"nodes": [
                    {"id": 229, "type": "scenario", "inputs": [{}, {}, {}]},
                    {"id": 160, "type": "FolderBatch Image Queue", "outputs": [{"links": []}],
                     "widgets_values": ["private-folder", "*.png", 0]}],
                    "links": [], "definitions": {"subgraphs": [graph]}}
                # A saved workflow can have no outer links yet while still having
                # links inside its prompt subgraph.
                workflow["links"] = [[1, 160, 0, 229, 2, "STRING"]]
                result = adapter.adapt(workflow)
                links = result["definitions"]["subgraphs"][0]["links"]
                self.assertEqual(next(link for link in links if link["id"] == 47)["target_slot"], 1)
                self.assertEqual(next(link for link in links if link["id"] == 70)["target_slot"], 2)


if __name__ == "__main__":
    unittest.main()
