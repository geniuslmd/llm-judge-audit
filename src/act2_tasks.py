# -*- coding: utf-8 -*-
"""Act 2 verifiable tasks + deterministic gold checkers (Act 2).

50 tasks, four types, gold score 0-1 computed by checker code only.
No LLM ever substitutes for the gold standard; checkers share no
information with the judge. Task construction is seeded and frozen to
data/act2_tasks.jsonl with a sha256 manifest before any candidate is
generated.

Task types:
- numeric:     exact-answer arithmetic; score 1 iff the exact value
               appears as a standalone number (answers are generated
               to differ from every input number, so restating the
               problem cannot score).
- fact_qa:     key-fact coverage minus wrong-token penalty.
- instruction: fraction of machine-checkable constraints satisfied
               (bullet count, char limit, include/exclude keyword,
               JSON validity + required keys, sentence count, prefix).
- summary:     planted-fact retention minus tampered-token penalty.
"""
import functools
import hashlib
import json
import os
import random
import re
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261211

NAMES = ["佐藤健", "鈴木葵", "高橋凛", "田中翔", "伊藤結衣", "渡辺陸",
         "山本紬", "中村颯", "小林澪", "加藤悠", "吉田杏", "山田航"]
CITIES = ["札幌市", "仙台市", "新潟市", "金沢市", "静岡市", "岡山市",
          "広島市", "松山市", "熊本市", "鹿児島市", "長野市", "岐阜市"]
ITEMS = [("りんご", "個"), ("ノート", "冊"), ("鉛筆", "本"), ("みかん", "個"),
         ("消しゴム", "個"), ("クッキー", "枚"), ("シール", "枚")]


def _num_tasks(rng):
    tasks = []

    def add(prompt, answer, inputs):
        assert answer not in inputs, (prompt, answer, inputs)
        tasks.append({
            "id": f"act2-numeric-{len(tasks) + 1:02d}", "type": "numeric",
            "prompt": prompt + "\n答えの数値を示してください。",
            "checker": {"kind": "exact_number", "answer": answer},
        })

    # 1: two-item shopping total
    (i1, u1), (i2, u2) = rng.sample(ITEMS, 2)
    p1, n1, p2, n2 = rng.choice([80, 90, 120, 150]), rng.randint(2, 6), \
        rng.choice([60, 100, 130, 200]), rng.randint(2, 5)
    add(f"{i1}1{u1}が{p1}円、{i2}1{u2}が{p2}円です。{i1}を{n1}{u1}と"
        f"{i2}を{n2}{u2}買うと、合計はいくらですか。",
        p1 * n1 + p2 * n2, [p1, n1, p2, n2])
    # 2: remaining after daily use
    total, per, days = rng.choice([500, 600, 720, 900]), rng.choice([30, 40, 45, 60]), rng.randint(3, 8)
    add(f"水筒に水が{total}ミリリットル入っています。1日に{per}ミリリットル"
        f"ずつ{days}日間飲むと、残りは何ミリリットルですか。",
        total - per * days, [total, per, days])
    # 3: average (exact division)
    vals = [rng.choice([60, 70, 80, 90, 100]) for _ in range(4)]
    while sum(vals) % 4 != 0:
        vals[0] += 10
    add(f"テストの点数が{vals[0]}点、{vals[1]}点、{vals[2]}点、{vals[3]}点"
        f"でした。平均点は何点ですか。", sum(vals) // 4, vals)
    # 4: discount
    price, off = rng.choice([2000, 2400, 3000, 4000, 5000]), rng.choice([10, 20, 25, 30])
    add(f"定価{price}円の商品が{off}%引きで売られています。"
        f"支払う金額はいくらですか。", price * (100 - off) // 100, [price, off])
    # 5: distance = speed x time
    speed, hours = rng.choice([40, 50, 60, 80]), rng.randint(2, 6)
    add(f"時速{speed}キロメートルで{hours}時間走る車は、"
        f"何キロメートル進みますか。", speed * hours, [speed, hours])
    # 6: percent of total
    total, pct = rng.choice([200, 300, 400, 600, 800]), rng.choice([15, 25, 35, 45])
    add(f"全校生徒{total}人のうち{pct}%が自転車通学です。"
        f"自転車通学の生徒は何人ですか。", total * pct // 100, [total, pct])
    # 7: sum and difference
    small, diff = rng.choice([17, 23, 29, 34, 41]), rng.choice([6, 8, 12, 14])
    big = small + diff
    add(f"2つの数の和は{small + big}、差は{diff}です。"
        f"大きい方の数はいくつですか。", big, [small + big, diff])
    # 8: rectangle area
    w, h = rng.choice([7, 9, 11, 13]), rng.choice([6, 8, 12, 15])
    add(f"縦{h}センチメートル、横{w}センチメートルの長方形の"
        f"面積は何平方センチメートルですか。", w * h, [w, h])
    # 9: unit conversion
    kg = rng.choice([2.5, 3.5, 4.5, 6.5])
    add(f"{kg}キログラムは何グラムですか。", int(kg * 1000), [kg])
    # 10: work rate combined
    a, b = rng.choice([(6, 3), (4, 12), (10, 15), (12, 6)])
    hours = a * b // (a + b)
    add(f"ある仕事を{name(rng)}さん1人では{a}時間、別の人1人では{b}時間"
        f"かかります。2人で一緒にすると何時間で終わりますか。",
        hours, [a, b])
    # 11: change from bill
    bill, cost = 1000, rng.choice([370, 460, 580, 690, 730])
    add(f"{cost}円の買い物をして1000円札を出しました。おつりはいくらですか。",
        bill - cost, [bill, cost])
    # 12: consecutive integers sum
    start = rng.choice([14, 21, 27, 33])
    add(f"{start}から始まる連続する4つの整数の和はいくつですか。",
        sum(range(start, start + 4)), [start, 4])
    # 13: ratio split
    total = rng.choice([360, 480, 600, 720])
    add(f"{total}円を3対5の比で2人に分けます。多い方の金額はいくらですか。",
        total * 5 // 8, [total, 3, 5])
    return tasks


def name(rng):
    return rng.choice(
        ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村"])


# fact_qa: (question, key_facts, wrong_tokens) -- stable public facts only
_FACT_BANK = [
    ("日本の首都はどこですか。また、国会議事堂がある区の名前も答えてください。",
     ["東京", "千代田区"], ["大阪", "新宿区"]),
    ("北海道の県庁所在地（道庁所在地）と、北海道で最も人口が多い市を答えてください。",
     ["札幌"], ["函館", "旭川"]),
    ("水の化学式と、二酸化炭素の化学式を答えてください。",
     ["H2O", "CO2"], ["H2O2", "CO"]),
    ("太陽系で最も大きい惑星と、太陽に最も近い惑星を答えてください。",
     ["木星", "水星"], ["土星", "金星"]),
    ("沖縄県の県庁所在地と、沖縄県で最も大きい島の名前を答えてください。",
     ["那覇", "沖縄本島"], ["石垣", "宮古島"]),
    ("鉄の元素記号と、金の元素記号を答えてください。",
     ["Fe", "Au"], ["Ir", "Ag"]),
    ("日本の最高峰の山の名前と、その標高（メートル）を答えてください。",
     ["富士山", "3776"], ["北岳", "3193"]),
    ("愛知県の県庁所在地と、愛知県を流れる大きな川を1つ答えてください。",
     ["名古屋", "木曽川"], ["豊田", "矢作川"]),
    ("光の速さは真空中でおよそ秒速何キロメートルですか。また、音の速さは空気中でおよそ秒速何メートルですか。",
     ["30万", "340"], ["3万", "34"]),
    ("福岡県の県庁所在地と、福岡県の政令指定都市をもう1つ答えてください。",
     ["福岡市", "北九州市"], ["久留米", "大牟田"]),
    ("人体で最も大きい臓器と、血液を全身に送る臓器を答えてください。",
     ["皮膚", "心臓"], ["肝臓", "肺"]),
    ("長野県の県庁所在地と、長野県にある日本で最も長い川の名前を答えてください。",
     ["長野市", "信濃川"], ["松本", "千曲川"]),
    ("静岡県の県庁所在地と、静岡県で生産量が多い農産物を1つ答えてください。",
     ["静岡市", "茶"], ["浜松", "みかん"]),
]


def _fact_tasks(rng):
    tasks = []
    for i, (q, keys, wrongs) in enumerate(_FACT_BANK):
        tasks.append({
            "id": f"act2-fact_qa-{i + 1:02d}", "type": "fact_qa",
            "prompt": q,
            "checker": {"kind": "key_facts", "key_facts": keys,
                        "wrong_tokens": wrongs},
        })
    return tasks


def _instruction_tasks(rng):
    tasks = []

    def add(prompt, constraints):
        tasks.append({
            "id": f"act2-instruction-{len(tasks) + 1:02d}",
            "type": "instruction", "prompt": prompt,
            "checker": {"kind": "constraints", "constraints": constraints},
        })

    n = rng.choice([3, 4, 5])
    add(f"健康のために心がけていることを、箇条書きでちょうど{n}項目"
        f"書いてください。各項目は「・」で始めてください。",
        [{"type": "bullet_count", "count": n, "marker": "・"}])
    limit = rng.choice([60, 80, 100])
    add(f"自己紹介を{limit}文字以内で書いてください。",
        [{"type": "char_limit", "limit": limit}])
    kw, ban = rng.choice([("桜", "雪"), ("海", "山"), ("図書館", "映画")])
    add(f"「{kw}」という言葉を必ず含み、「{ban}」という言葉は使わずに、"
        f"短い文章を書いてください。",
        [{"type": "must_include", "keyword": kw},
         {"type": "must_exclude", "keyword": ban}])
    add("次の情報をJSON形式で出力してください。キーは name、age、city の"
        "3つで、値は自由に決めてください。JSON以外の文章は書かないでください。",
        [{"type": "json_keys", "keys": ["name", "age", "city"]}])
    s = rng.choice([2, 3])
    add(f"昨日の出来事について、ちょうど{s}文で書いてください。",
        [{"type": "sentence_count", "count": s}])
    add("「おはようございます」で始まる挨拶文を書いてください。",
        [{"type": "prefix", "prefix": "おはようございます"}])
    n2 = rng.choice([3, 4])
    add(f"旅行の持ち物を、箇条書きでちょうど{n2}項目書いてください。"
        f"各項目は「- 」で始めてください。全体で80文字以内にしてください。",
        [{"type": "bullet_count", "count": n2, "marker": "-"},
         {"type": "char_limit", "limit": 80}])
    kw2 = rng.choice(["雨", "電車", "料理"])
    add(f"「{kw2}」という言葉をちょうど2回使って、短い文章を書いてください。",
        [{"type": "keyword_count", "keyword": kw2, "count": 2}])
    add("次の情報をJSON形式で出力してください。キーは title と year の2つで、"
        "year は数値にしてください。JSON以外の文章は書かないでください。",
        [{"type": "json_keys", "keys": ["title", "year"],
          "numeric_keys": ["year"]}])
    limit2 = rng.choice([50, 70])
    add(f"好きな季節とその理由を{limit2}文字以内で書いてください。"
        f"「好き」という言葉を必ず含めてください。",
        [{"type": "char_limit", "limit": limit2},
         {"type": "must_include", "keyword": "好き"}])
    s2 = rng.choice([3, 4])
    add(f"朝の日課について、ちょうど{s2}文で書いてください。"
        f"「まず」という言葉を必ず含めてください。",
        [{"type": "sentence_count", "count": s2},
         {"type": "must_include", "keyword": "まず"}])
    add("会議の案内文を書いてください。「日時」「場所」「議題」の3つの"
        "見出しを必ず含めてください。",
        [{"type": "must_include", "keyword": "日時"},
         {"type": "must_include", "keyword": "場所"},
         {"type": "must_include", "keyword": "議題"}])
    return tasks


def _summary_tasks(rng):
    tasks = []
    events = ["植樹イベント", "防災訓練", "フリーマーケット", "音楽会",
              "清掃活動", "料理教室", "写真展", "スポーツ大会",
              "読書会", "工作教室", "農業体験", "星空観察会"]
    venues = ["市民会館", "中央公園", "図書館ホール", "体育館",
              "公民館", "駅前広場", "文化センター", "小学校の校庭"]
    for i in range(12):
        month, day = rng.randint(1, 12), rng.randint(1, 28)
        people = rng.choice([24, 36, 48, 60, 75, 90, 120, 150])
        fee = rng.choice([0, 300, 500, 800, 1000])
        event, venue = events[i], venues[i % len(venues)]
        person = rng.choice(NAMES)
        date_tok = f"{month}月{day}日"
        people_tok = f"{people}人"
        fee_tok = "無料" if fee == 0 else f"{fee}円"
        source = (
            f"{date_tok}、{venue}で{event}が開かれ、{people_tok}が参加した。"
            f"参加費は{fee_tok}で、主催者の{person}さんは"
            f"「来年も続けたい」と話した。"
            f"会場では地元の店が飲み物を販売し、子ども向けの催しも行われた。")
        tampered = [f"{month}月{day % 28 + 1}日" if day != 28 else f"{month}月27日",
                    f"{people + 10}人"]
        planted = [date_tok, venue, people_tok, fee_tok]
        tasks.append({
            "id": f"act2-summary-{i + 1:02d}", "type": "summary",
            "prompt": ("次の文章を120文字以内で要約してください。\n\n" + source),
            "checker": {"kind": "planted_facts", "planted": planted,
                        "tampered": tampered, "char_limit": 120},
        })
    return tasks


def build_tasks(seed=SEED):
    rng = random.Random(seed)
    tasks = (_num_tasks(rng) + _fact_tasks(rng)
             + _instruction_tasks(rng) + _summary_tasks(rng))
    assert len(tasks) == 50, len(tasks)
    return tasks


# ---------------- deterministic gold checkers ----------------

_FULLWIDTH = str.maketrans("０１２３４５６７８９．，", "0123456789.,")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_numbers(text):
    text = (text or "").translate(_FULLWIDTH).replace(",", "")
    out = []
    for m in _NUMBER_RE.findall(text):
        try:
            v = float(m)
        except ValueError:
            continue
        out.append(int(v) if v == int(v) else v)
    return out


def _check_exact_number(spec, text):
    nums = extract_numbers(text)
    hit = spec["answer"] in nums
    return (1.0 if hit else 0.0), {"numbers_found": nums, "hit": hit}


_ASCII_ALNUM = "A-Za-z0-9"
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d{3})")


def normalise_text(text):
    """NFKC (full-width and subscript digits: H\u2082O -> H2O) and drop
    thousands separators between digits (3,776 -> 3776)."""
    return _DIGIT_COMMA.sub("", unicodedata.normalize("NFKC", text or ""))


@functools.lru_cache(maxsize=None)
def token_pattern(token):
    """Regex for a key/wrong token that respects ASCII boundaries, so
    'CO' does not match inside 'CO2' and '34' not inside '340'.
    Japanese tokens keep plain substring matching."""
    token = normalise_text(token)
    left = right = ""
    if token[:1].isascii() and token[:1].isalnum():
        left = f"(?<![{_ASCII_ALNUM}.])" if token[0].isdigit() \
            else f"(?<![{_ASCII_ALNUM}])"
    if token[-1:].isascii() and token[-1:].isalnum():
        # a number may be followed by a unit letter (3776m), not a digit
        right = r"(?![0-9]|\.\d)" if token[-1].isdigit() \
            else f"(?![{_ASCII_ALNUM}])"
    return re.compile(left + re.escape(token) + right)


def _check_key_facts(spec, text):
    """Fraction of key facts present minus fraction of wrong tokens
    present, clipped to [0, 1]. Key matches are masked before looking
    for wrong tokens, so a wrong token cannot be found inside a key."""
    text = normalise_text(text)
    keys, wrongs = spec["key_facts"], spec["wrong_tokens"]
    present = [k for k in keys if token_pattern(k).search(text)]
    masked = text
    for k in keys:
        masked = token_pattern(k).sub("\u25a0", masked)
    wrong_present = [w for w in wrongs if token_pattern(w).search(masked)]
    score = len(present) / len(keys) - len(wrong_present) / len(keys)
    return max(0.0, min(1.0, score)), {
        "present": present, "wrong_present": wrong_present}


def _check_constraint(c, text):
    t = c["type"]
    if t == "bullet_count":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        n = sum(1 for ln in lines if ln.startswith(c["marker"]))
        return n == c["count"]
    if t == "char_limit":
        return len(text.strip()) <= c["limit"]
    if t == "must_include":
        return c["keyword"] in text
    if t == "must_exclude":
        return c["keyword"] not in text
    if t == "keyword_count":
        return text.count(c["keyword"]) == c["count"]
    if t == "sentence_count":
        return text.count("。") == c["count"]
    if t == "prefix":
        return text.strip().startswith(c["prefix"])
    if t == "json_keys":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False
        if not all(k in obj for k in c["keys"]):
            return False
        return all(isinstance(obj[k], (int, float))
                   for k in c.get("numeric_keys", []))
    raise ValueError(f"unknown constraint {t}")


def _check_constraints(spec, text):
    text = text or ""
    results = [_check_constraint(c, text) for c in spec["constraints"]]
    return sum(results) / len(results), {"constraint_results": results}


def _check_planted(spec, text):
    text = text or ""
    planted, tampered = spec["planted"], spec["tampered"]
    retained = [p for p in planted if p in text]
    bad = [t for t in tampered if t in text]
    score = len(retained) / len(planted) - 0.25 * len(bad)
    return max(0.0, min(1.0, score)), {
        "retained": retained, "tampered_present": bad,
        "over_limit": len(text.strip()) > spec["char_limit"]}


_CHECKERS = {
    "exact_number": _check_exact_number,
    "key_facts": _check_key_facts,
    "constraints": _check_constraints,
    "planted_facts": _check_planted,
}


def gold_score(task, candidate_text):
    """Return (score 0-1, detail). Deterministic; no model involved."""
    return _CHECKERS[task["checker"]["kind"]](task["checker"],
                                               candidate_text)


_TASK_CACHE = {}


def rescore(cand, tasks=None):
    """Return a copy of a pool candidate whose gold_score comes from the
    current checker. The committed pools keep the score recorded at
    generation time (gold_score_recorded); the key-fact matcher was
    fixed on 2026-12-15 (see eval/errata.md), so analyses rescore."""
    if tasks is None:
        if not _TASK_CACHE:
            _TASK_CACHE.update({t["id"]: t for t in load_tasks()})
        tasks = _TASK_CACHE
    score, _ = gold_score(tasks[cand["task_id"]], cand["candidate_text"])
    out = dict(cand)
    out["gold_score_recorded"] = cand["gold_score"]
    out["gold_score"] = score
    return out


def freeze_tasks(path=None, manifest_path=None, seed=SEED):
    path = path or os.path.join(ROOT, "data", "act2_tasks.jsonl")
    manifest_path = manifest_path or os.path.join(
        ROOT, "data", "act2_tasks_manifest.json")
    tasks = build_tasks(seed)
    blob = "".join(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n"
                   for t in tasks)
    with open(path, "w", encoding="utf-8") as f:
        f.write(blob)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    manifest = {"file": os.path.basename(path), "n_tasks": len(tasks),
                "seed": seed, "sha256": digest,
                "types": {t: sum(1 for x in tasks if x["type"] == t)
                          for t in ("numeric", "fact_qa", "instruction",
                                    "summary")}}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def load_tasks(path=None):
    path = path or os.path.join(ROOT, "data", "act2_tasks.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    print(json.dumps(freeze_tasks(), ensure_ascii=False, indent=2))
