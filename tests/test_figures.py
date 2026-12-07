"""Offline unit tests for scripts/build_figures.py and committed SVG assets."""

from __future__ import annotations

import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts import build_figures as bf


class FigureBuilderTests(unittest.TestCase):
    def test_lin_map_endpoints_and_zero_span(self) -> None:
        self.assertAlmostEqual(bf.lin_map(0.0, 0.0, 10.0, 100.0, 200.0), 100.0)
        self.assertAlmostEqual(bf.lin_map(10.0, 0.0, 10.0, 100.0, 200.0), 200.0)
        self.assertAlmostEqual(bf.lin_map(5.0, 5.0, 5.0, 100.0, 200.0), 150.0)

    def test_esc_escapes_xml_specials_and_quotes(self) -> None:
        self.assertEqual(bf.esc('<a & "b">'), "&lt;a &amp; &quot;b&quot;&gt;")

    def test_load_json_missing_explains_gitignored_evals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            with self.assertRaises(FileNotFoundError) as ctx:
                bf.load_json(missing)
            self.assertIn("gitignored", str(ctx.exception))

    def test_svg_scaffold_produces_valid_xml(self) -> None:
        parts = bf.svg_open(400, 200, "Sample & Title")
        bf.svg_header(parts, 400, "Kicker", "Main Title", "Sub <text>")
        bf.svg_footer(parts, 400, 200, "Left source", "Right note")
        parts.append("</svg>")
        root = ET.fromstring("\n".join(parts))
        self.assertEqual(root.attrib["viewBox"], "0 0 400 200")

    def test_committed_svgs_are_valid_xml_and_hygienic(self) -> None:
        svgs = sorted(bf.OUT_DIR.glob("fig*.svg"))
        self.assertEqual(len(svgs), 6)
        private_rx = re.compile(
            r"(?:^|[\s\"'(=])/(?:home|mnt|Users)/|tinker://[0-9a-f]{8}-[0-9a-f]{4}",
            re.IGNORECASE,
        )
        for idx, path in enumerate(svgs, start=1):
            text = path.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"), path.name)
            self.assertIn(f"Figure {idx}", text, path.name)
            self.assertNotIn("\u2014", text, f"em-dash in {path.name}")
            self.assertNotIn("\u2013", text, f"en-dash in {path.name}")
            self.assertNotIn("!", text, f"exclamation mark in {path.name}")
            self.assertIsNone(private_rx.search(text), f"private pattern in {path.name}")

    def test_markdown_docs_hygiene_and_relative_links(self) -> None:
        docs = [bf.ROOT / "README.md", bf.ROOT / "docs" / "APPENDIX.md", bf.ROOT / "docs" / "REPORT.md"]
        private_rx = re.compile(
            r"(?:^|[\s\"'(=])/(?:home|mnt|Users)/|tinker://[0-9a-f]{8}-[0-9a-f]{4}|TINKER_DX|DX_LOG|tinker_hop_feedback",
            re.IGNORECASE,
        )
        bang_rx = re.compile(r"!(?!\[)")

        def _anchors(md_path: Path) -> set[str]:
            txt = md_path.read_text(encoding="utf-8")
            out = set(re.findall(r'<a\s+id="([^"]+)"', txt))
            for m in re.finditer(r"^#{1,6}\s+(.+)$", txt, re.M):
                slug = re.sub(r"[`*_~]", "", m.group(1).strip().lower())
                slug = re.sub(r"[^\w\s-]", "", slug)
                slug = re.sub(r"\s+", "-", slug)
                out.add(slug)
            return out

        for doc in docs:
            text = doc.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"em-dash in {doc.name}")
            self.assertNotIn("\u2013", text, f"en-dash in {doc.name}")
            self.assertIsNone(bang_rx.search(text), f"non-image '!' in {doc.name}")
            self.assertIsNone(private_rx.search(text), f"disallowed reference in {doc.name}")
            for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
                href = m.group(1)
                if href.startswith(("http://", "https://", "mailto:")):
                    continue
                rel, _, anc = href.partition("#")
                target = (doc.parent / rel).resolve() if rel else doc.resolve()
                self.assertTrue(target.exists(), f"broken link {href!r} in {doc.name}")
                if anc and target.suffix == ".md":
                    self.assertIn(anc, _anchors(target), f"broken anchor {href!r} in {doc.name}")

    def test_committed_svgs_match_builder_when_local_evals_present(self) -> None:
        required = [
            bf.EVALS / "bayes_econ_study.json",
            bf.EVALS / "macro_v3_master_report.json",
            bf.EVALS / "macro_v3_sealed_test.json",
            bf.EVALS / "macro_v3_runs" / "mini_dpo_nodate" / "summary.json",
            bf.EVALS / "macro_v3_runs" / "small_rl_cispo_probs_bayes" / "summary.json",
        ]
        if not all(p.exists() for p in required):
            return
        bayes, master, sealed, dpo_run, rl_run = (bf.load_json(p) for p in required)
        expected = {
            "fig1_econometric_regime.svg": bf.build_fig1(bayes),
            "fig2_contamination_counterfactual.svg": bf.build_fig2(master),
            "fig3_override_mechanics.svg": bf.build_fig3_override_mechanics(master, sealed),
            "fig4_sealed_test_rps.svg": bf.build_fig4_sealed_test(sealed),
            "fig5_sft_lr_overfitting.svg": bf.build_fig5(master),
            "fig6_dpo_and_rl_curves.svg": bf.build_fig6(dpo_run, rl_run),
        }
        for fname, content in expected.items():
            committed = (bf.OUT_DIR / fname).read_text(encoding="utf-8")
            self.assertEqual(committed, content, f"stale SVG {fname}; rerun scripts/build_figures.py")


if __name__ == "__main__":
    unittest.main()
