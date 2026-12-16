# -*- coding: utf-8 -*-
"""Every number in README.md must come from a script, slot by slot.

README.md is rendered from docs/readme_template.md: each {{key}} slot is
replaced by the string a script wrote for that key
(eval/reanalysis_numbers.json, eval/keigo_followup_posthoc.json). These tests check that

1. README.md is exactly the rendering of the template with the current
   numbers, so each number sits where its own key put it (a stale or
   hand-edited value fails);
2. the template itself contains no decimals, fractions or percentages,
   so every such number in the README comes from a slot;
3. the only integers written directly in the template are design
   constants listed below (sizes of the constructed datasets, model
   sizes, the n grid, scale ends); every count that is a result is a
   slot.
"""
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from render_readme import SLOT, load, render  # noqa: E402

DECIMAL_OR_FRACTION = re.compile(
    r"(?<![\w.])[+\-−]?\d+\.\d+|(?<![\w.])\d+/\d+(?![\w/])|\d%")
INTEGER = re.compile(r"(?<![\w.\-/])\d[\d,]*(?![\w.%/])")
DESIGN_CONSTANTS = {
    # dataset construction: 340 pairs = 200 ja + 60 en + 40 keigo + 40
    # injection; 120 keigo pairs, 10 scenarios, 4 kinds; the follow-up's
    # 192 v3 pairs (16 per cell from 8 templates) and 48 labelled pairs;
    # 25 hypotheses
    "340", "200", "60", "40", "120", "10", "4", "192", "16", "8", "48",
    "25", "12",
    # judge and scale constants: 1-10 points, n grid, 3 repeats,
    # call counts in the repair table, "2 tasks"
    "1", "2", "3", "6", "32", "128",
    # protocol: temperature 0, repeat 0, rates per 100 characters
    "0", "100",
    # the errata: its date and the task tokens it quotes ("34", "3,776")
    "2026", "34", "3,776",
}


# Method constants written as text: the CI level and the chance level.
METHOD_CONSTANTS = ("95%", "− 0.5")


class TestReadmeNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template, cls.strings = load()

    def test_readme_is_the_rendered_template(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertEqual(readme, render(self.template, self.strings),
                         "README.md is stale: run make reproduce")

    def test_template_has_no_literal_results(self):
        text = SLOT.sub("", self.template)
        for const in METHOD_CONSTANTS:
            text = text.replace(const, "")
        self.assertEqual(DECIMAL_OR_FRACTION.findall(text), [])
        stray = sorted(set(INTEGER.findall(text)) - DESIGN_CONSTANTS)
        self.assertEqual(stray, [], "integers in the template that are not "
                                    "design constants: use a slot")

    def test_every_slot_has_a_value(self):
        keys = {m.strip() for m in SLOT.findall(self.template)}
        self.assertEqual(sorted(keys - set(self.strings)), [])

    def test_unknown_slot_is_an_error(self):
        with self.assertRaises(KeyError):
            render("{{no.such.key}}", self.strings)

    def test_no_unqualified_preregistration_claim(self):
        self.assertNotIn("事前登録 25", self.template)
        self.assertNotIn("preregistration.md", self.template)


if __name__ == "__main__":
    unittest.main()
