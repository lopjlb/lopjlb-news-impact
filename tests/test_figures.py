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
            self.assertIsNone(private_rx.search(text), f"private pattern in {path.name}")


if __name__ == "__main__":
    unittest.main()
