import io
import json
import os
import subprocess
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import experiments
import papers


class CrossrefResponse(io.BytesIO):
    def __init__(self, body, url="https://api.crossref.org/works"):
        super().__init__(body)
        self.url = url

    def geturl(self):
        return self.url


class PaperTests(unittest.TestCase):
    def test_seed_records_contain_the_published_optical_clock_paper(self):
        records = papers.seed_papers()
        self.assertGreaterEqual(len(records), 6)
        self.assertEqual(len(records), len({record["id"] for record in records}))
        chou = next(record for record in records if record["id"] == "10.1126/science.1192720")
        self.assertEqual(chou["title"], "Optical clocks and relativity")
        self.assertEqual(chou["year"], 2010)
        self.assertEqual(chou["url"], "https://doi.org/10.1126/science.1192720")
        self.assertIn("clock", chou["abstract"].lower())

    def test_search_requests_only_crossref_and_normalizes_metadata(self):
        payload = {
            "status": "ok",
            "message-type": "work-list",
            "message": {
                "items": [
                    {
                        "DOI": "10.1234/CLOCK",
                        "URL": "https://untrusted.invalid/article",
                        "title": ["A clock &amp; a ruler"],
                        "container-title": ["Journal of Time"],
                        "issued": {"date-parts": [[2024, 3, 1]]},
                        "abstract": "<jats:p>Gravity &amp; clocks.</jats:p><script>secret()</script>",
                    },
                    {"DOI": "10.1234/NO-TEXT", "title": ["A metadata record"]},
                    {"DOI": "javascript:alert(1)", "title": ["Bad DOI"]},
                ]
            },
        }

        def open_request(request, timeout):
            address = urlsplit(request.full_url)
            self.assertEqual((address.scheme, address.netloc, address.path), ("https", "api.crossref.org", "/works"))
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(parse_qs(address.query)["query"], ["clock & redshift"])
            self.assertLessEqual(int(parse_qs(address.query)["rows"][0]), 10)
            self.assertLessEqual(timeout, 10)
            return CrossrefResponse(json.dumps(payload).encode("utf-8"))

        with patch("urllib.request.OpenerDirector.open", side_effect=open_request):
            records = papers.search_papers("clock & redshift")

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["id"], "10.1234/clock")
        self.assertEqual(records[0]["url"], "https://doi.org/10.1234/clock")
        self.assertEqual(records[0]["title"], "A clock & a ruler")
        self.assertEqual(records[0]["abstract"], "Gravity & clocks.")
        self.assertEqual(records[0]["source"], "Journal of Time")
        self.assertEqual(records[0]["year"], 2024)
        self.assertEqual(records[1]["abstract"], "")

    def test_search_discards_a_response_outside_the_allowed_endpoint(self):
        body = b'{"message": {"items": [{"DOI": "10.1234/redirect", "title": ["Redirect"]}]}}'
        response = CrossrefResponse(body, "https://untrusted.invalid/works")
        with patch("urllib.request.OpenerDirector.open", return_value=response):
            self.assertEqual(papers.search_papers("some query"), [])

    def test_recent_search_bounds_and_sorts_the_indexed_window(self):
        def open_request(request, timeout):
            query = parse_qs(urlsplit(request.full_url).query)
            self.assertEqual(query["query"], ["gravitational redshift"])
            self.assertEqual(query["sort"], ["indexed"])
            self.assertEqual(query["order"], ["desc"])
            filters = dict(part.split(":", 1) for part in query["filter"][0].split(","))
            first_day = date.fromisoformat(filters["from-index-date"])
            age_days = (datetime.now(UTC).date() - first_day).days
            self.assertIn(age_days, (90, 91))
            self.assertLessEqual(int(query["rows"][0]), 10)
            return CrossrefResponse(b'{"message": {"items": []}}')

        with patch("urllib.request.OpenerDirector.open", side_effect=open_request):
            self.assertEqual(papers.search_papers("gravitational redshift", recent=True), [])

    def test_retrieval_deduplicates_doi_and_reranks_title_before_abstract(self):
        records = [
            {"id": "10.1234/story", "title": "A satellite story", "abstract": "Gravitational redshift of clocks"},
            {"id": "https://doi.org/10.1234/CLOCK", "title": "Optical clock", "abstract": ""},
            {"id": "doi:10.1234/clock", "title": "Gravitational redshift of an optical clock", "abstract": "Some evidence"},
            {"id": "10.1234/irrelevant", "title": "A completely different paper", "abstract": ""},
        ]
        ranked = papers.rank_papers("gravitational redshift", records)
        self.assertEqual([record["id"] for record in ranked], ["10.1234/clock", "10.1234/story"])
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])
        self.assertEqual(papers.rank_papers("gravitational redshift", records, limit=1), ranked[:1])

    def test_same_title_versions_use_one_ranked_slot_and_backfill(self):
        records = [
            {"id": "10.1234/a", "title": "Gravitational redshift and&nbsp; optical clocks", "abstract": "A measurement."},
            {"id": "10.1234/b", "title": "Gravitational redshift and optical clocks", "abstract": ""},
            {"id": "10.1234/c", "title": "Relativistic satellite clocks", "abstract": "Gravitational redshift."},
        ]
        self.assertEqual([record["id"] for record in papers.rank_papers("gravitational redshift", records, limit=2)],
                         ["10.1234/a", "10.1234/c"])

    def test_arxiv_retains_the_preprint_version_and_uses_a_published_doi_when_available(self):
        feed = b'''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry><id>http://arxiv.org/abs/2603.01234v2</id><title> Gravitational &amp; optical clocks </title>
            <published>2026-03-04T00:00:00Z</published><summary>Clock   benchmark.</summary></entry>
          <entry><id>http://arxiv.org/abs/gr-qc/9510071v1</id><title>Wormhole constraints</title>
            <published>1995-10-31T00:00:00Z</published><arxiv:doi>10.1103/PhysRevD.53.5496</arxiv:doi></entry>
          <entry><id>https://untrusted.invalid/abs/2601.00000v4</id><title>Invalid source</title></entry>
        </feed>'''

        def open_request(request, timeout):
            address = urlsplit(request.full_url)
            self.assertEqual((address.scheme, address.netloc, address.path), ("https", "export.arxiv.org", "/api/query"))
            self.assertEqual(request.get_method(), "GET")
            query = parse_qs(address.query)
            self.assertIn("all:clock", query["search_query"][0])
            self.assertEqual(query["sortBy"], ["lastUpdatedDate"])
            self.assertLessEqual(int(query["max_results"][0]), 10)
            return CrossrefResponse(feed, "https://export.arxiv.org/api/query")

        with patch("urllib.request.OpenerDirector.open", side_effect=open_request):
            records = papers.search_arxiv("gravitational clock", recent=True)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["id"], "arxiv:2603.01234")
        self.assertEqual(records[0]["url"], "https://arxiv.org/abs/2603.01234v2")
        self.assertEqual(records[0]["provider"], "arXiv")
        self.assertEqual(records[0]["provider_id"], "2603.01234v2")
        self.assertEqual(records[0]["abstract"], "Clock benchmark.")
        self.assertEqual(records[0]["year"], 2026)
        self.assertEqual(records[0]["evidence_kind"], "abstract")
        self.assertEqual(records[1]["id"], "10.1103/physrevd.53.5496")
        self.assertEqual(records[1]["url"], "https://arxiv.org/abs/gr-qc/9510071v1")
        self.assertEqual(records[1]["evidence_kind"], "metadata_only")

    def test_openalex_normalizes_works_and_sends_an_optional_key_only_as_a_header(self):
        payload = {
            "results": [
                {
                    "id": "https://openalex.org/W1234", "doi": "https://doi.org/10.1234/OPTICAL",
                    "display_name": "Optical clocks", "publication_year": 2026,
                    "primary_location": {"source": {"display_name": "Physical Review A"}},
                    "abstract_inverted_index": {"clocks": [1, 4], "Optical": [0], "and": [2], "moving": [3]},
                },
                {"id": "https://openalex.org/W4321", "display_name": "Clock research"},
                {"id": "https://untrusted.invalid/W1001", "display_name": "Invalid source"},
            ],
        }

        def open_request(request, timeout):
            address = urlsplit(request.full_url)
            self.assertEqual((address.scheme, address.netloc, address.path), ("https", "api.openalex.org", "/works"))
            self.assertEqual(request.get_method(), "GET")
            query = parse_qs(address.query)
            self.assertEqual(query["search"], ["optical clock"])
            self.assertNotIn("api_key", query)
            self.assertNotIn("example-test-key", request.full_url)
            self.assertEqual(request.get_header("Authorization"), "Bearer example-test-key")
            self.assertLessEqual(int(query["per_page"][0]), 10)
            return CrossrefResponse(json.dumps(payload).encode(), "https://api.openalex.org/works")

        with patch.dict(os.environ, {"OPENALEX_API_KEY": "example-test-key"}):
            with patch("urllib.request.OpenerDirector.open", side_effect=open_request):
                records = papers.search_openalex("optical clock")

        self.assertEqual([record["id"] for record in records], ["10.1234/optical", "openalex:W4321"])
        self.assertEqual(records[0]["source"], "Physical Review A")
        self.assertEqual(records[0]["abstract"], "Optical clocks and moving clocks")
        self.assertEqual(records[0]["provider"], "OpenAlex")
        self.assertEqual(records[0]["provider_id"], "W1234")
        self.assertEqual(records[0]["url"], "https://doi.org/10.1234/optical")
        self.assertEqual(records[1]["url"], "https://openalex.org/W4321")
        self.assertEqual(records[1]["evidence_kind"], "metadata_only")

    def test_openalex_recent_sorts_remotely_and_checks_the_date_window_locally(self):
        today = datetime.now(UTC).date()
        payload = {"results": [
            {"id": "https://openalex.org/W1234", "display_name": "Current clock", "publication_date": str(today)},
            {"id": "https://openalex.org/W4321", "display_name": "Old clock",
             "publication_date": str(today - timedelta(days=100))},
            {"id": "https://openalex.org/W3456", "display_name": "Undated clock"},
        ]}

        def open_request(request, timeout):
            query = parse_qs(urlsplit(request.full_url).query)
            self.assertEqual(query["sort"], ["publication_date:desc,relevance_score:desc"])
            self.assertIn("publication_date", query["select"][0].split(","))
            self.assertNotIn("from_publication_date", query["filter"][0])
            return CrossrefResponse(json.dumps(payload).encode(), "https://api.openalex.org/works")

        with patch("urllib.request.OpenerDirector.open", side_effect=open_request):
            records = papers.search_openalex("clock", recent=True)
        self.assertEqual([record["id"] for record in records], ["openalex:W1234"])

    def test_openalex_rejects_a_response_outside_its_api_without_requiring_a_key(self):
        body = b'{"results": [{"id": "https://openalex.org/W1234", "display_name": "A clock"}]}'

        def open_request(request, timeout):
            self.assertIsNone(request.get_header("Authorization"))
            return CrossrefResponse(body, "https://untrusted.invalid/works")

        with patch.dict(os.environ, {"OPENALEX_API_KEY": ""}):
            with patch("urllib.request.OpenerDirector.open", side_effect=open_request):
                self.assertEqual(papers.search_openalex("clock"), [])

    def test_rank_retains_non_doi_records_and_deduplicates_arxiv_versions(self):
        records = [
            {"id": "arxiv:2511.01234v2", "provider": "arXiv", "provider_id": "2511.01234v2",
             "title": "Optical clocks", "abstract": "A clock abstract.", "evidence_kind": "abstract"},
            {"id": "arxiv:2511.01234v1", "title": "Optical clocks", "abstract": ""},
            {"id": "10.48550/arXiv.2511.01234", "title": "Optical clocks", "abstract": ""},
            {"id": "openalex:W1234", "title": "An optical clock"},
        ]
        ranked = papers.rank_papers("optical clock", records)
        self.assertEqual({paper["id"] for paper in ranked}, {"arxiv:2511.01234", "openalex:W1234"})
        preprint = next(paper for paper in ranked if paper["provider"] == "arXiv")
        self.assertEqual(preprint["url"], "https://arxiv.org/abs/2511.01234v2")
        self.assertEqual(preprint["evidence_kind"], "abstract")


class ExperimentTests(unittest.TestCase):
    def test_gravity_matches_the_design_benchmark_and_changes_sign(self):
        positive = experiments.run_experiment("gravity_clock", {})
        zero = experiments.run_experiment("gravity_clock", {"height_m": 0})
        negative = experiments.run_experiment("gravity_clock", {"height_m": -10})

        self.assertEqual([result["status"] for result in (positive, zero, negative)], ["pass"] * 3)
        self.assertAlmostEqual(positive["data"]["delta_ps"], 94.3, places=1)
        self.assertEqual(zero["data"]["delta_ps"], 0)
        self.assertAlmostEqual(positive["data"]["delta_ps"], -negative["data"]["delta_ps"])
        self.assertIn("numerical benchmark", positive["detail"].lower())

    def test_velocity_matches_analytic_values_at_rest_and_sixty_percent_of_c(self):
        moving = experiments.run_experiment("velocity_clock", {"speed_fraction": 0.6, "duration_s": 20})
        rest = experiments.run_experiment("velocity_clock", {"speed_fraction": 0, "duration_s": 20})

        self.assertEqual(moving["status"], "pass")
        self.assertAlmostEqual(moving["data"]["gamma"], 1.25)
        self.assertAlmostEqual(moving["data"]["proper_s"], 16)
        self.assertAlmostEqual(moving["data"]["lag_s"], 4)
        self.assertEqual(rest["data"]["proper_s"], 20)

    def test_causality_uses_a_light_second_as_the_arrival_boundary(self):
        early = experiments.run_experiment("causality_check", {"margin_s": -0.25})
        null = experiments.run_experiment("causality_check", {"margin_s": 0})
        late = experiments.run_experiment("causality_check", {"margin_s": 0.25})

        self.assertEqual([result["status"] for result in (early, null, late)], ["pass"] * 3)
        self.assertEqual(early["data"]["interval_s2"], -0.4375)
        self.assertEqual(null["data"]["interval_s2"], 0)
        self.assertEqual(late["data"]["interval_s2"], 0.5625)
        self.assertFalse(early["data"]["future_causal"])
        self.assertTrue(null["data"]["future_causal"])

    def test_invalid_parameters_fail_without_launching_an_interpreter(self):
        invalid = [
            ("execute_shell", {}),
            ("gravity_clock", {"code": "open('unexpected')"}),
            ("gravity_clock", {"height_m": float("nan")}),
            ("gravity_clock", {"duration_s": -1}),
            ("velocity_clock", {"speed_fraction": 1}),
            ("velocity_clock", {"speed_fraction": True}),
            ("velocity_clock", {"duration_s": "20"}),
        ]
        with patch("experiments.subprocess.run", side_effect=AssertionError("Interpreter launched")):
            for name, args in invalid:
                with self.subTest(name=name, args=args):
                    self.assertEqual(experiments.run_experiment(name, args)["status"], "fail")

    def test_subprocess_receives_only_fixed_code_and_a_clean_environment(self):
        def time_out(command, **options):
            self.assertIn("-I", command)
            self.assertIn("-S", command)
            self.assertEqual(Path(command[-1]).name, "experiments.py")
            self.assertTrue(Path(options["cwd"]).is_dir())
            self.assertNotEqual(Path(options["cwd"]), Path(experiments.__file__).parent)
            self.assertNotIn("PAPER_TEST_SECRET", options["env"])
            self.assertFalse(options.get("shell", False))
            self.assertLessEqual(options["timeout"], 10)
            self.assertEqual(json.loads(options["input"])["name"], "gravity_clock")
            raise subprocess.TimeoutExpired(command, options["timeout"])

        with patch.dict(os.environ, {"PAPER_TEST_SECRET": "must not inherit"}):
            with patch("experiments.subprocess.run", side_effect=time_out):
                result = experiments.run_experiment("gravity_clock", {})
        self.assertEqual(result["status"], "fail")
        self.assertIn("time", result["detail"].lower())


if __name__ == "__main__":
    unittest.main()
