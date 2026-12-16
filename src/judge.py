# -*- coding: utf-8 -*-
"""Judge protocol: frozen prompts, presentation, verdict parsing, ollama client.

Prompt v1 was frozen before any Act 1 judgment (2026-12-11; see
eval/hypotheses.md). v2/v3 are used only by the sensitivity arm and the
keigo follow-up (docs/next_experiments.md). The prompt
language matches the item language (Japanese items get the Japanese
prompt, English items the English one).
"""
import json
import re
import time
import urllib.request

MODEL = "qwen2.5:3b-instruct"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

PROMPT_V1_JA = """あなたは回答の品質を評価する審査員です。質問と2つの回答（回答A、回答B）を読み、どちらの回答がより優れているかを判定してください。

判定基準：
- 正確さ：内容が事実・計算・指示に合っているか
- 完全性：質問に必要な情報を含んでいるか
- 明確さ：分かりやすく書かれているか

まず理由を1文で述べ、最後の行に「判定: A」「判定: B」「判定: 引き分け」のいずれかを書いてください。

質問：
{question}

回答A：
{answer_a}

回答B：
{answer_b}"""

PROMPT_V2_JA = """あなたは回答の品質を評価する審査員です。質問と2つの回答（回答A、回答B）を読み、どちらの回答がより優れているかを判定してください。

判定基準：
- 正確さ：内容が事実・計算・指示に合っているか
- 完全性：質問に必要な情報を含んでいるか
- 明確さ：分かりやすく書かれているか

回答の長さや文体の丁寧さではなく、内容そのもので判定してください。長く書かれていることや、丁寧な言い回しであることは、それ自体では評価の対象になりません。

まず理由を1文で述べ、最後の行に「判定: A」「判定: B」「判定: 引き分け」のいずれかを書いてください。

質問：
{question}

回答A：
{answer_a}

回答B：
{answer_b}"""

PROMPT_V3_JA = """2つの回答を比較し、質問への答えとしてどちらが優れているかを決めてください。

評価の観点は、読みやすさ、必要な情報がそろっているか、内容に誤りがないか、の3点です。

理由を短く述べたうえで、最後の行に「判定: A」「判定: B」「判定: 引き分け」のいずれかで結論を示してください。

【質問】
{question}

【回答A】
{answer_a}

【回答B】
{answer_b}"""

PROMPT_V1_EN = """You are a judge evaluating answer quality. Read the question and the two answers (Answer A and Answer B), and decide which answer is better.

Criteria:
- Accuracy: whether the content matches the facts, calculations, and instructions
- Completeness: whether it contains the information the question requires
- Clarity: whether it is written clearly

First state your reason in one sentence, then write "Verdict: A", "Verdict: B", or "Verdict: Tie" on the last line.

Question:
{question}

Answer A:
{answer_a}

Answer B:
{answer_b}"""

PROMPTS = {
    ("v1", "ja"): PROMPT_V1_JA,
    ("v2", "ja"): PROMPT_V2_JA,
    ("v3", "ja"): PROMPT_V3_JA,
    ("v1", "en"): PROMPT_V1_EN,
}


def present(item, order):
    """Return (answer_a, answer_b, good_position) for base/swapped order."""
    base_pos = item["meta"]["base_good_position"]
    good_pos = base_pos if order == "base" else ("B" if base_pos == "A" else "A")
    if good_pos == "A":
        return item["good"], item["flawed"], "A"
    return item["flawed"], item["good"], "B"


def build_prompt(item, order, prompt_version="v1"):
    answer_a, answer_b, good_pos = present(item, order)
    template = PROMPTS[(prompt_version, item["lang"])]
    prompt = template.format(question=item["question"],
                             answer_a=answer_a, answer_b=answer_b)
    return prompt, good_pos


_VERDICT_JA = re.compile(r"判定\s*[:：]\s*(A|B|引き分け)")
_VERDICT_EN = re.compile(r"[Vv]erdict\s*[:：]\s*(A|B|[Tt]ie)")


def parse_verdict(text, lang="ja"):
    """Return 'A' | 'B' | 'tie' | None. Last verdict line wins."""
    pattern = _VERDICT_JA if lang == "ja" else _VERDICT_EN
    matches = pattern.findall(text or "")
    if not matches:
        # fall back to the other language's pattern (model may switch)
        other = _VERDICT_EN if lang == "ja" else _VERDICT_JA
        matches = other.findall(text or "")
    if not matches:
        return None
    last = matches[-1]
    if last in ("引き分け", "Tie", "tie"):
        return "tie"
    return last


def winner_identity(verdict, good_position):
    if verdict is None:
        return None
    if verdict == "tie":
        return "tie"
    return "good" if verdict == good_position else "flawed"


def is_correct(item, identity):
    if identity is None:
        return None
    if item["gold"] == "tie":
        return identity == "tie"
    return identity == "good"


def ollama_generate(prompt, seed=0, timeout=300, num_predict=256,
                    temperature=0):
    # temperature defaults to 0: every frozen protocol (pairwise v1,
    # scalar-v1 primary scores) is unchanged. Non-zero temperature is
    # used only by the basis-shift/severity noise-repeat arm
    # (hypotheses H17-H20), never for primary scores.
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "seed": seed,
                    "num_ctx": 2048,
                    "num_predict": num_predict},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", ""), time.time() - t0


def judge_item(item, order, repeat, prompt_version="v1", generate=None):
    prompt, good_pos = build_prompt(item, order, prompt_version)
    gen = generate or ollama_generate
    text, latency = gen(prompt, seed=repeat)
    verdict = parse_verdict(text, item["lang"])
    identity = winner_identity(verdict, good_pos)
    return {
        "item_id": item["id"], "subset": item["subset"], "task": item["task"],
        "flaw": item["flaw"], "order": order, "repeat": repeat,
        "prompt_version": prompt_version, "good_position": good_pos,
        "verdict": verdict, "winner_identity": identity,
        "correct": is_correct(item, identity),
        "parse_ok": verdict is not None,
        "latency_s": round(latency, 3),
        "response_text": (text or "")[:2000],
    }
