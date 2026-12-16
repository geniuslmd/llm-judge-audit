# -*- coding: utf-8 -*-
"""Repository text hygiene: no Chinese in authored files, no hidden
comments in README.

Model outputs (raw judgments, candidate pools) are excluded: the
judges occasionally switch into Chinese, and those files are data.
The character list holds simplified-Chinese forms that are not used in
Japanese; it is written as escapes so this file passes its own check.
"""
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIMPLIFIED_ONLY = "\u4e1a\u4e1c\u4e2a\u4e3a\u4e48\u4e70\u4ea7\u4eec\u4ef7\u5173\u522b\u52a8\u533b\u534e\u5355\u5356\u5386\u538b\u53bf\u53d1\u5417\u542f\u5458\u5462\u56e2\u56ed\u56f4\u56fe\u573a\u574f\u5757\u575a\u5904\u5907\u590d\u591f\u5934\u593a\u5956\u5987\u5988\u5b81\u5b9e\u5ba0\u5ba1\u5bab\u5bbd\u5bf9\u5bfc\u5c81\u5c9b\u5e01\u5e08\u5e26\u5e2e\u5e93\u5e94\u5e9f\u5f00\u5f02\u5f03\u5f20\u5f39\u5f3a\u5f52\u5f55\u5f7b\u5fc6\u5fe7\u6000\u6001\u603b\u6052\u60ca\u60e7\u60ef\u6218\u6269\u626b\u626c\u6270\u62a4\u62a5\u62e5\u62e9\u6302\u6321\u6324\u6325\u635f\u6362\u636e\u6444\u6446\u654c\u65e0\u65f6\u663e\u6653\u6682\u672f\u6740\u6742\u6743\u6781\u6784\u67aa\u6807\u6811\u6837\u6863\u6865\u68a6\u68c0\u6b22\u6bc1\u6bd5\u6c14\u6c47\u6c49\u6c9f\u6ca1\u6cfd\u6d4b\u6d4e\u6e10\u6ee1\u706d\u7075\u707e\u70ed\u7231\u7275\u72b9\u73af\u73b0\u7597\u76d1\u76d6\u76d8\u77ff\u7801\u7840\u786e\u788d\u7978\u79bb\u79cd\u79ef\u79f0\u7a33\u7a77\u7ade\u7b14\u7b7e\u7b80\u7c7b\u7cae\u7ea0\u7ea2\u7ea6\u7ea7\u7eaa\u7eaf\u7eb3\u7eb5\u7eb7\u7eb8\u7ebf\u7ec3\u7ec4\u7ec6\u7ec8\u7ecd\u7ecf\u7ed3\u7ed5\u7ed8\u7ed9\u7edc\u7edd\u7edf\u7ee7\u7ee9\u7eed\u7ef4\u7efc\u7eff\u7f13\u7f16\u7f18\u7f29\u7f51\u7f57\u7f5a\u7f62\u804c\u8054\u8083\u80dc\u8111\u8230\u827a\u8282\u82cf\u8303\u8350\u836f\u83b7\u8425\u84dd\u8651\u867d\u8865\u89c1\u89c2\u89c4\u89c6\u89c8\u89c9\u8ba1\u8ba2\u8ba4\u8ba8\u8ba9\u8bad\u8bae\u8baf\u8bb0\u8bb2\u8bb8\u8bba\u8bbe\u8bbf\u8bc1\u8bc4\u8bc6\u8bc9\u8bca\u8bcd\u8bd1\u8bd5\u8bda\u8bdd\u8be2\u8be5\u8be6\u8bed\u8bef\u8bf4\u8bf7\u8bfb\u8c03\u8c08\u8c13\u8c22\u8d1f\u8d21\u8d22\u8d23\u8d25\u8d27\u8d28\u8d2d\u8d2f\u8d35\u8d39\u8d44\u8d4b\u8d4f\u8d54\u8d5b\u8d5e\u8d8b\u8dc3\u8df5\u8f66\u8f68\u8f6c\u8f6e\u8f6f\u8f7b\u8f7d\u8f83\u8f85\u8f86\u8f91\u8f93\u8f9e\u8fb9\u8fc7\u8fd0\u8fd8\u8fd9\u8fdb\u8fdc\u8fdd\u8fde\u8fdf\u9002\u9009\u9012\u903b\u9057\u90ae\u90bb\u91ca\u9488\u949f\u94a2\u94b1\u94c1\u94f6\u94fe\u9500\u9501\u9519\u952e\u9547\u955c\u957f\u95e8\u95ed\u95ee\u95f2\u95f4\u95fb\u9605\u961f\u9633\u9636\u9645\u9646\u9669\u968f\u9690\u96be\u9875\u9879\u987a\u987b\u987e\u9884\u9886\u9891\u9898\u989c\u989d\u98ce\u98de\u996e\u9970\u9986\u9a6c\u9a71\u9a8c\u9aa4\u9c7c\u9e1f\u9e21\u9f50\u9f7f\u9f84\u9f99"
PATTERN = re.compile("[" + SIMPLIFIED_ONLY + "]")
MODEL_OUTPUT = re.compile(
    r"^eval/(raw_.*|act2_pool.*|self_pref_.*)\.jsonl$")
TEXT_EXT = (".py", ".md", ".json", ".jsonl", ".sh", ".ipynb", ".txt",
            ".yml", ".yaml", "Makefile", ".gitignore", "LICENSE", "NOTICE")


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.split("\n")
    return [p for p in out if p and p.endswith(TEXT_EXT)
            and not MODEL_OUTPUT.match(p)]


class TestLanguage(unittest.TestCase):
    def test_no_simplified_chinese(self):
        bad = {}
        for rel in tracked_files():
            path = os.path.join(ROOT, rel)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                hits = PATTERN.findall(f.read())
            if hits:
                bad[rel] = "".join(sorted(set(hits)))[:20]
        self.assertEqual(bad, {})

    def test_readme_has_no_hidden_comments(self):
        for rel in ("README.md", ".gitignore"):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn("<!--", text)
            self.assertNotIn("canary", text.lower())


if __name__ == "__main__":
    unittest.main()
