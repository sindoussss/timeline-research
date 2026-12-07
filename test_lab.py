import json
import threading
import tempfile
import unittest
from contextlib import closing, redirect_stderr
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from lab import Lab, build_server, guard_reason, read_verification


class ResourceTests(unittest.TestCase):
    def test_cpu_only_worker_runs_without_gpu_telemetry(self):
        sample = {"ac_power": True, "cpu_util": 10}
        self.assertIsNone(guard_reason(sample))
        self.assertIsNotNone(guard_reason({**sample, "ac_power": False}))
        self.assertIsNotNone(guard_reason({**sample, "cpu_util": None}))
        self.assertIsNotNone(guard_reason({**sample, "cpu_util": 45}))


class DashboardServiceTests(unittest.TestCase):
    def test_automatic_cycle_records_a_calculation_with_no_model_connection(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            with (patch("papers.search_papers", return_value=[]), patch("papers.search_arxiv", return_value=[]),
                  patch("papers.search_openalex", return_value=[]), patch("papers.search_semantic_scholar", return_value=[]),
                  patch("papers.fetch_abstracts", return_value={}),
                  patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("lab.read_gpu_temperature", return_value=55),
                  patch("lab.ollama_models", create=True, side_effect=AssertionError("Ollama was contacted"))):
                lab._cycle()
            state = lab.snapshot()
            self.assertFalse(state["execution"]["model_enabled"])
            self.assertEqual(state["stats"]["cycles"], 1)
            self.assertEqual(state["tests"][0]["status"], "pass")
            self.assertTrue(state["tests"][0]["verification"]["passed"])
            self.assertEqual(lab._pending_reviews(), [state["tests"][0]["id"]])

    def test_manual_check_works_while_paused_and_preserves_next_scan(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.action("pause")
            original = lab.next_run
            with patch("lab.read_health", return_value={"ac_power": False, "cpu_util": 8}):
                code, response = lab.manual_check("gravity_clock", {"height_m": 10})
            self.assertEqual(code, 200, response)
            self.assertAlmostEqual(response["check"]["data"]["delta_ps"], 94.306, places=3)
            self.assertEqual(lab.next_run, original)
            self.assertEqual(lab.snapshot()["stats"], {"cycles": 0, "papers": 0, "checks": 1})
            self.assertEqual(lab.snapshot()["mode"], "paused")

    def test_pause_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Lab(Path(directory))
            first.action("pause")
            self.assertEqual(first.snapshot()["mode"], "paused")
            first.close()
            second = Lab(Path(directory))
            self.assertEqual(second.snapshot()["mode"], "paused")
            second.close()

    def test_run_request_cannot_override_pause_or_cpu_hold(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Lab(Path(directory))
            lab.action("pause")
            self.assertFalse(lab.action("run")[0])
            lab.action("resume")
            lab.resource_hold = "CPU busy"
            self.assertFalse(lab.action("run")[0])
            lab.close()

    def test_http_state_and_control_require_local_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Lab(Path(directory))
            server = build_server(lab, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                lab.export_memory()
                with urlopen(url + "/api/state", timeout=3) as response:
                    self.assertEqual(json.load(response)["stats"]["cycles"], 0)
                with urlopen(url + "/api/results", timeout=3) as response:
                    results = json.load(response)
                self.assertIsNone(results["ablation"])              # No experiment has run in a new lab.
                self.assertEqual(results["harness"], [])
                self.assertFalse((Path(directory) / "ablation.sqlite3").exists())   # Reading creates nothing.
                with redirect_stderr(None):
                    with urlopen(url + "/", timeout=3) as response:
                        self.assertIn(b"TimeLine", response.read())
                    with urlopen(url + "/research-memory.md", timeout=3) as response:
                        self.assertIn(b"No completed cycles yet", response.read())
                for headers in ({}, {"X-Research-Console": "1", "Origin": "https://example.com"}):
                    request = Request(url + "/api/action", data=b'{"action":"pause"}', headers=headers)
                    with self.assertRaises(HTTPError) as failure:
                        urlopen(request, timeout=3)
                    self.assertEqual(failure.exception.code, 403)
                    failure.exception.close()
                headers = {"X-Research-Console": "1", "Content-Type": "application/json"}
                request = Request(url + "/api/action", data=b'{"action":"pause"}', headers=headers)
                with urlopen(request, timeout=3) as response:
                    self.assertTrue(json.load(response)["ok"])
                unsupported = Request(url + "/api/checks", data=b'{"tool":"unsupported","args":{}}', headers=headers)
                with self.assertRaises(HTTPError) as failure:
                    urlopen(unsupported, timeout=3)
                self.assertEqual(failure.exception.code, 400)
                failure.exception.close()
                self.assertEqual(lab.snapshot()["mode"], "paused")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                lab.close()

    def test_model_note_cannot_act_as_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "verified-result.json").write_text('{"status":"verified","model":"science-qwen"}')
            result = read_verification(folder)
            self.assertIsNone(result)

    def test_saved_check_figure_is_generated_on_request_and_cached(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Predicted +94.306 ps", {
                "result": {"height_m": 10, "duration_s": 86400, "delta_ps": 94.30643851101502},
            })
            check = lab.snapshot()["tests"][0]
            self.assertIsNone(check["plot"]["url"])
            with patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}):
                code, result = lab.generate_plot(check["id"])
            self.assertEqual(code, 200, result)
            png = lab.plot_bytes(check["id"])
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(lab.snapshot()["tests"][0]["plot"]["url"], result["url"])
            lab.active = True
            self.assertEqual(lab.generate_plot(check["id"])[0], 200)

    def test_failed_check_and_active_worker_prevent_new_figures(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            result = {"height_m": 10, "duration_s": 86400, "delta_ps": 94.30643851101502}
            lab.record_cycle({"name": "gravity_clock", "status": "fail"}, "Timed out", {"result": result})
            self.assertEqual(lab.generate_plot(1)[0], 422)
            lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Predicted +94.306 ps", {"result": result})
            lab.active = True
            self.assertEqual(lab.generate_plot(2)[0], 409)

    def test_memory_reopens_from_sqlite_and_exports_sources_and_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with closing(Lab(folder)) as lab:
                result = {"name": "gravity_clock", "status": "pass"}
                past = {"query": "optical clocks and redshift", "note": "Maybe a clock swap helps.", "model": "qwen-test",
                        "result": {"delta_ps": 94.306}, "sources": [{"title": "Optical Clocks and Relativity", "url": "https://doi.org/10.1126/science.1192720"}]}
                lab.record_cycle(result, "Predicted +94.306 ps", past)
                lab.record_cycle({"name": "causality_check", "status": "fail"}, "Missing assumptions", {"query": "wormhole chronology"})
                lab.export_memory()
            with closing(Lab(folder)) as reopened:
                self.assertIn("Maybe a clock swap helps.", reopened.recall("optical clocks and redshift"))
            notebook = (folder / "research-memory.md").read_text(encoding="utf-8")
            self.assertIn("Predicted +94.306 ps", notebook)
            self.assertIn("https://doi.org/10.1126/science.1192720", notebook)
            self.assertIn("Missing assumptions", notebook)


if __name__ == "__main__":
    unittest.main()
