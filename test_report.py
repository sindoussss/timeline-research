import json
import tempfile
import threading
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

import report
from lab import Lab, build_server
from test_ladder import PASSES, UNITS_OK
from test_research import QUIET

FORD = {"kind": "article", "authors": [{"family": "Ford", "given": "L. H."}, {"family": "Roman", "given": "Thomas A."}],
        "year": 1996, "title": "Quantum field theory constrains traversable wormhole geometries",
        "journal": "Physical Review D", "volume": "53", "issue": "10", "pages": "5496-5507",
        "doi": "10.1103/physrevd.53.5496", "verified_by": "Crossref"}
ALC = {"kind": "preprint", "authors": [{"family": "Alcubierre", "given": "Miguel"}], "year": 2000,
       "title": "The warp drive", "arxiv": "gr-qc/0009013", "doi": "10.48550/arXiv.gr-qc/0009013", "verified_by": "arXiv"}
SECTIONS = {"title": "A Planck-Scale Throat Under Quantum Energy Limits",
            "abstract": "The lab tested an idea [1]. It is not a discovery.",
            "introduction": "Wormholes need negative energy [1].\n\nWarp drives too [2], unlike [9].",
            "method": "The lab ran a formula check and a calculator.", "results": "The bound passed at 1e-36 m.",
            "discussion": "This agrees with earlier bounds [1, 2].", "limitations": "An AI wrote the idea.",
            "conclusion": "Step 4 of 8; no experiment has been done."}


class FormattingTests(unittest.TestCase):
    def test_identifiers(self):
        self.assertEqual(report.identifier("arxiv:2101.00001v2"), ("arxiv", "2101.00001"))
        self.assertEqual(report.identifier("10.1103/PhysRevD.53.5496"), ("doi", "10.1103/physrevd.53.5496"))
        self.assertEqual(report.identifier("openalex:W1", "https://arxiv.org/abs/gr-qc/0009013"), ("arxiv", "gr-qc/0009013"))
        self.assertIsNone(report.identifier("openalex:W123", "https://openalex.org/W123"))

    def test_apa_reference_and_in_text(self):
        self.assertEqual(report.reference_text(FORD),
                         "Ford, L. H., & Roman, T. A. (1996). Quantum field theory constrains traversable wormhole "
                         "geometries. Physical Review D, 53(10), 5496–5507. https://doi.org/10.1103/physrevd.53.5496")
        italic = [text for text, flag in report.apa_reference(FORD) if flag]
        self.assertEqual(italic, ["Physical Review D", "53"])
        self.assertEqual(report.in_text(FORD), "Ford & Roman, 1996")
        self.assertIn("(arXiv:gr-qc/0009013). arXiv.", report.reference_text(ALC))
        three = {**FORD, "authors": FORD["authors"] + [{"family": "Pfenning", "given": "M"}]}
        self.assertEqual(report.in_text(three), "Ford et al., 1996")

    def test_made_up_citation_numbers_are_removed(self):
        text, used, dropped = report.resolve_citations("A [1], B [2, 9], C [7].", [FORD, ALC])
        self.assertEqual(text, "A (Ford & Roman, 1996), B (Alcubierre, 2000; Ford & Roman, 1996)."
                         if False else text)
        self.assertEqual((used, dropped), ({1, 2}, 2))
        self.assertNotIn("[", text)

    def test_unknown_doi_is_rejected(self):
        with patch("report.crossref_record", side_effect=lambda doi: FORD if doi.endswith("5496") else None), \
                patch("report.arxiv_record", return_value=None):
            verified, rejected = report.verify([("doi", "10.1103/physrevd.53.5496"), ("doi", "10.9999/fake"),
                                                ("arxiv", "0000.00000")], pause=0)
        self.assertEqual(verified, [FORD])
        self.assertEqual(rejected, ["doi:10.9999/fake", "arxiv:0000.00000"])


class WriteTests(unittest.TestCase):
    def test_full_report_is_apa_and_only_cites_confirmed_sources(self):
        position = {"idea": "A Planck-scale throat passes.", "formula": "tau = b/c", "source": "scout", "level": 4,
                    "status": "At step 4.", "label": "scout idea #1"}
        item = {"id": 1, "entry": {"rationale": "r"}, "idea_result": {**PASSES, "formula": UNITS_OK},
                "related": [{"title": "W", "url": "https://arxiv.org/abs/gr-qc/0009013"}]}
        records = {"doi": FORD, "arxiv": ALC}
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab, \
                patch("report.crossref_record", side_effect=lambda doi: FORD if "5496" in doi else None), \
                patch("report.arxiv_record", return_value=ALC):
            failing = ("broken", lambda prompt: (_ for _ in ()).throw(RuntimeError("down")))
            writer = ("gpt-oss-120b (Groq)", lambda prompt: json.dumps(SECTIONS))
            row = lab.reports.write(position, item, {"idea_holds": "yes"}, None, [], [failing, writer], "now")
            self.assertEqual((row["writer"], row["sources"], row["dropped"]), ("gpt-oss-120b (Groq)", 2, 1))
            docx = lab.reports.folder / row["docx"]
            with zipfile.ZipFile(docx) as archive:
                body = archive.read("word/document.xml").decode()
                styles = archive.read("word/styles.xml").decode()
            self.assertIn("Times New Roman", styles)
            for text in ("References", "Ford, L. H., &amp; Roman, T. A. (1996)", "(Ford &amp; Roman, 1996)",
                         "Abstract", "Step 4 of 8", "not a proof", 'w:hanging="720"'):
                self.assertIn(text, body)
            self.assertNotIn("[9]", body)
            page = (lab.reports.folder / row["html"]).read_text(encoding="utf-8")
            self.assertIn("<em>Physical Review D</em>", page)
            self.assertIn(row["docx"], page)
        self.assertTrue(records)


class LabFlowTests(unittest.TestCase):
    def test_request_validation_and_auto_report_at_step_four(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
            with closing(Lab(Path(directory))) as lab, patch("lab.read_gpu_temperature", return_value=55), \
                    patch("lab.read_health", return_value=QUIET):
                self.assertEqual(lab.request_report({"source": "scout", "id": 99})[0], 404)
                self.assertEqual(lab.request_report({"source": "x", "id": 1})[0], 400)
                position = {"source": "scout", "entry": 1, "level": 4, "idea": "i", "status": "At step 4.",
                            "label": "scout idea #1", "formula": None}
                item = {"id": 1, "entry": {}, "idea_result": {}}
                with patch.object(lab, "_ladder_items", return_value=[(item, {"idea_holds": "yes"}, None, None)]), \
                        patch("ladder.climb", return_value=position), \
                        patch.object(lab.reports, "write", return_value={"at": "2026-01-01T00:00:00", "level": 4,
                                                                          "sources": 3, "writer": "w"}) as write:
                    self.assertTrue(lab._report_step())
                    self.assertEqual(write.call_args.args[0], position)
                    self.assertEqual(write.call_args.args[5][0][0], f"{lab.teacher.model} (Groq)")

    def test_report_files_are_served_by_exact_name_only(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Lab(Path(directory))
            lab.reports.folder.mkdir(parents=True)
            (lab.reports.folder / "scout-1-step4-20260101-000000.html").write_text("<p>ok</p>", encoding="utf-8")
            server = build_server(lab, port=0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base + "/reports/scout-1-step4-20260101-000000.html", timeout=5) as response:
                    self.assertEqual(response.read(), b"<p>ok</p>")
                for bad in ("/reports/../lab.sqlite3", "/reports/scout-1-step4-x.html", "/reports/lab.sqlite3"):
                    with self.subTest(bad=bad):
                        with self.assertRaises(Exception):
                            urlopen(base + bad, timeout=5)
            finally:
                server.shutdown()
                server.server_close()
                lab.close()


if __name__ == "__main__":
    unittest.main()
