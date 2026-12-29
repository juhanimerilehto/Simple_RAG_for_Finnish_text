"""Independent PDF fixtures and an optional audit of the two historical editions."""

import json
from pathlib import Path
import tempfile
import time
import unittest

import fitz

import engine


class TextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdf(
            "old",
            "1. Palvelut\nKuljetus on sallittu.\nMaksu on 5 euroa.\nPoistuva varauma.",
            "2. Muut\nMuu teksti.",
        )
        self.pdf(
            "new",
            "1. Palvelut\nKuljetus ei ole sallittu.\nLisäys saapui.",
            "2. Muut\nMaksu on 5 euroa.\nMuu teksti.",
        )

    def pdf(self, name, *texts):
        with fitz.open() as pdf:
            for text in texts:
                page = pdf.new_page()
                page.insert_textbox((45, 45, 520, 790), text, fontsize=12)
            pdf.save(self.root / (name + ".pdf"))

    def test_folder_search_keeps_readable_files_and_flags_skipped_pdf(self):
        (self.root / "damaged.pdf").write_bytes(b"Invalid")
        result = engine.run({"path": str(self.root), "question": "kuljetus"}, self.root)
        self.assertEqual(len(result["documents"]), 2)
        self.assertEqual(result["skipped"], 1)
        self.assertIn("damaged.pdf", result["warnings"][0])
        with self.assertRaises((ValueError, RuntimeError)):
            engine.run({"path": str(self.root), "op": "compare"}, self.root)

    def test_compare_negation_movement_additions_removals(self):
        result = engine.run({"op": "compare"}, self.root)
        items = {c["kind"]: c for c in result["changes"]}
        self.assertTrue(items["changed"]["negation_changed"])
        self.assertEqual(items["changed"]["new"]["quote"], "Kuljetus ei ole sallittu.")
        self.assertEqual(items["moved"]["old"]["page"], 1)
        self.assertEqual(items["moved"]["new"]["page"], 2)
        self.assertEqual(items["added"]["new"]["quote"], "Lisäys saapui.")
        self.assertEqual(items["removed"]["old"]["quote"], "Poistuva varauma.")
        self.assertEqual(result["counts"]["unchanged"], 1)
        self.assertEqual(len(result["changes"]), 4)

    def test_numbered_sentences_are_searchable_cited_and_compared(self):
        self.pdf("earlier", "1. Vierailu sallitaan.\n2. Poikkeuksia ei ole.")
        self.pdf("later", "1. Vierailu kielletään.\n2. Poikkeuksia ei ole.")
        pair = {
            "old": str(self.root / "earlier.pdf"),
            "new": str(self.root / "later.pdf"),
        }
        result = engine.run(dict(pair, question="Vierailu?"), self.root)
        self.assertEqual(
            [a["quote"] for a in result["answers"]],
            ["Vierailu sallitaan.", "Vierailu kielletään."],
        )
        for answer in result["answers"]:
            page = engine.run(dict(pair, **answer, op="page"), self.root)
            self.assertTrue(page["matched"])
        diff = engine.run(dict(pair, op="compare"), self.root)
        self.assertEqual(diff["counts"]["unchanged"], 1)
        self.assertEqual(diff["counts"]["changed"], 1)

    def test_single_file_folder_pair_and_short_lists(self):
        self.pdf("short", "3. Ehdot\n- Ei koskaan.\n- Paitsi iltaisin.")
        args = {"path": str(self.root / "short.pdf"), "question": "Milloin iltaisin?"}
        one = engine.run(args, self.root)
        self.assertEqual(len(one["answers"]), 1)
        answer = one["answers"][0]
        self.assertEqual(answer["quote"], "Paitsi iltaisin.")
        self.assertEqual(len(answer["hits"]), 1)
        args["path"] = str(self.root)
        docs = engine.run(args, self.root)
        self.assertEqual(len(docs["answers"]), 3)
        self.assertEqual(sum(r["abstained"] for r in docs["answers"]), 2)
        pair = engine.run(
            {
                "old": str(self.root / "new.pdf"),
                "new": str(self.root / "old.pdf"),
                "question": "kuljetus",
            },
            self.root,
        )
        self.assertIn("ei ole", pair["answers"][0]["quote"])
        self.assertEqual(pair["answers"][1]["quote"], "Kuljetus on sallittu.")

    def test_abstain_and_no_unsupported_numbers(self):
        for question in (
            "Mikä on Saturnuksen halkaisija?",
            "Mitä?",
            "Onko maksu 999 euroa?",
        ):
            results = engine.run({"question": question}, self.root)
            for answer in results["answers"]:
                self.assertTrue(answer["abstained"])
                self.assertIsNone(answer["page"])
                self.assertEqual(answer["quote"], "")
                self.assertEqual(answer["hits"], [])

    def test_invalid_page_and_paths(self):
        with self.assertRaises(FileNotFoundError):
            engine.run({"path": str(self.root / "missing.pdf")}, self.root)
        with self.assertRaises(ValueError):
            engine.run({"old": str(self.root / "new.pdf")}, self.root)
        with self.assertRaises(ValueError):
            engine.run({"op": "page", "id": "old", "page": 3}, self.root)
        with self.assertRaises(ValueError):
            engine.run({"op": "page", "id": "../new", "page": 1}, self.root)
        result = engine.run(
            {"op": "page", "id": "old", "page": 1, "quote": "Invented"}, self.root
        )
        self.assertFalse(result["matched"])

    def test_no_false_changes_from_scans(self):
        self.pdf("blank", "")
        result = engine.run(
            {"path": str(self.root / "blank.pdf"), "question": "Maksu?"}, self.root
        )
        self.assertTrue(result["warnings"])
        self.assertTrue(result["answers"][0]["abstained"])
        with self.assertRaisesRegex(ValueError, "extractable"):
            engine.run(
                {
                    "op": "compare",
                    "old": str(self.root / "old.pdf"),
                    "new": str(self.root / "blank.pdf"),
                },
                self.root,
            )


DATA = Path(__file__).resolve().parents[2] / "datasets/07"


@unittest.skipUnless(
    (DATA / "reference.json").is_file(), "Historical corpus not installed"
)
class EditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = json.loads(
            (DATA / "reference.json").read_text(encoding="utf-8-sig")
        )

    def test_retrieval_both_modes_and_highlights(self):
        for semantic in [False, True]:
            scores = 0
            elapsed = []
            for item in self.labels:
                t = time.perf_counter()
                result = engine.run(
                    {"question": item["question"], "semantic": semantic}, DATA
                )
                elapsed.append(round(time.perf_counter() - t, 3))
                self.assertEqual(
                    result["method"], "lexical+lsa" if semantic else "lexical"
                )
                for a in result["answers"]:
                    key = a["id"]
                    self.assertEqual(a["page"], item[key + "_page"])
                    self.assertEqual(a["section"], item[key + "_section"])
                    self.assertIn(item[key + "_excerpt"], a["quote"])
                    self.assertFalse(a["abstained"])
                    self.assertEqual(
                        len(a["hits"]), len({h["quote"] for h in a["hits"]})
                    )
                    scores += 1
                    if not semantic:
                        page = engine.run(dict(a, op="page"), DATA)
                        self.assertTrue(page["matched"])
                        self.assertTrue(
                            page["image"].startswith("data:image/png;base64,")
                        )
                        self.assertIn(a["quote"], page["text"])
            print(
                result["method"],
                "first-hit exact pages, sections and excerpts",
                scores,
                "times",
                elapsed,
            )

    def test_changed_source_requires_fresh_search(self):
        hit = engine.run({}, DATA)["answers"][0]
        with self.assertRaisesRegex(ValueError, "PDF changed"):
            engine.run(dict(hit, op="page", sha256="stale"), DATA)

    def test_alignment(self):
        t = time.perf_counter()
        diff = engine.run({"op": "compare"}, DATA)
        print("corpus alignment", diff["counts"], round(time.perf_counter() - t, 3))
        for r in self.labels:
            pairs = [
                c
                for c in diff["changes"]
                if c["kind"] == "changed"
                and r["old_excerpt"] in c["old"]["quote"]
                and r["new_excerpt"] in c["new"]["quote"]
            ]
            self.assertEqual(len(pairs), 1, r["id"])

    def test_unsupported(self):
        for q in [
            "Paljonko maksaa matka Marsiin?",
            "Miten verotetaan bitcoinia?",
            "Miten ladataan sähköauto?",
            "Missä sijaitsee Eiffel-torni?",
        ]:
            result = engine.run({"question": q}, DATA)
            self.assertTrue(all(x["abstained"] for x in result["answers"]), q)


if __name__ == "__main__":
    unittest.main()
