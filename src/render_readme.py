# -*- coding: utf-8 -*-
"""Fill docs/readme_template.md and write README.md. The strings are the
"readme" blocks that src/reanalysis.py writes to
eval/reanalysis_numbers.json and src/posthoc_keigo_followup.py writes to
eval/keigo_followup_posthoc.json. Every number in the README comes from here; an unknown key
is an error.

Usage: python3 src/render_readme.py [--check]   (--check: exit 1 if
README.md differs from the rendering, write nothing)
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "docs", "readme_template.md")
NUMBERS = [os.path.join(ROOT, "eval", name) for name in
           ("reanalysis_numbers.json", "keigo_followup_posthoc.json")]
README = os.path.join(ROOT, "README.md")
SLOT = re.compile(r"\{\{([^{}]+)\}\}")


def render(template, strings):
    def fill(m):
        key = m.group(1).strip()
        if key not in strings:
            raise KeyError(f"README template asks for unknown key {key!r}")
        return strings[key]
    return SLOT.sub(fill, template)


def load():
    with open(TEMPLATE, encoding="utf-8") as f:
        template = f.read()
    strings = {}
    for path in NUMBERS:
        with open(path, encoding="utf-8") as f:
            block = json.load(f)["readme"]
        clash = strings.keys() & block.keys()
        if clash:
            raise KeyError(f"README keys defined twice: {sorted(clash)}")
        strings.update(block)
    return template, strings


def main(argv):
    template, strings = load()
    text = render(template, strings)
    if "--check" in argv:
        with open(README, encoding="utf-8") as f:
            same = f.read() == text
        print("README.md is up to date" if same else "README.md is stale")
        return 0 if same else 1
    with open(README, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
