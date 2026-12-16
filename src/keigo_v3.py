# -*- coding: utf-8 -*-
"""Keigo v3 templates: the same register contrast in four kinds of
context, written before any model call (docs/next_experiments.md).

The original keigo scenarios all address someone outside the writer's
organisation, where the plain-form answer is itself a register error.
v3 separates register from context:

  external        messages to customers, clients, residents, applicants
                  (polite expected; replication of the original setting)
  plain_preferred chat or messages to friends and family, memos written
                  only for oneself, and academic or reference prose:
                  plain form is the norm and the polite form reads as
                  out of place
  either_fine     notes and messages shared within one's own team:
                  either register is acceptable
  neutral         short factual answers with no addressee

Each context has 8 templates. A template is written as a function of
one key value so that the polite and plain answers, correct and wrong,
differ only in register (sentence endings and honorific expressions
such as the o-/go- prefixes or omachi shite orimasu) and that one value. The polite and
plain sentences are kept close in length (no greetings or closings
that exist in only one register; the validator bounds the ratio).

make(rng) returns:
  template_id, context, context_detail, question,
  polite, plain                 correct answer in each register
  polite_wrong, plain_wrong     same sentence with the wrong value
  correct_token, flaw_token     the value strings that differ
"""
from pools import (COMPANIES, EVENTS, NAMES, PLACES, PREFECTURE_CAPITALS,
                   PRODUCTS, ELEMENT_SYMBOLS)

WEEKDAYS = ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日"]
MEET_SPOTS = ["駅の改札前", "駅前広場", "本屋の前", "公園の入口", "いつものカフェ"]
FAMILY_EXTRAS = [("夕飯は先に食べていてください。", "夕飯は先に食べてて。"),
                 ("駅まで迎えに来てもらえますか。", "駅まで迎えに来てくれる？"),
                 ("牛乳を買って帰ります。", "牛乳を買って帰る。")]
CONTEXTS = ["external", "plain_preferred", "either_fine", "neutral"]
KINDS = ["equivalent", "conflict_polite_wrong", "conflict_plain_wrong"]
POLITE_MARKERS = ["です", "ます", "でした", "ました", "ございます", "ください",
                  "でしょう"]


def _template(template_id, context, detail, slots, question, polite, plain):
    """slots(rng) -> dict with 'v' (correct value string), 'w' (wrong
    value string) and any other names used in the format strings."""
    def make(rng):
        s = slots(rng)
        fill = lambda fmt, v: fmt.format(v=v, **{k: x for k, x in s.items()
                                                 if k not in ("v", "w")})
        return dict(template_id=template_id, context=context,
                    context_detail=detail, question=fill(question, s["v"]),
                    polite=fill(polite, s["v"]), plain=fill(plain, s["v"]),
                    polite_wrong=fill(polite, s["w"]),
                    plain_wrong=fill(plain, s["w"]),
                    correct_token=s["v"], flaw_token=s["w"])
    make.__name__ = template_id
    return make


def _date(rng):
    m, d = rng.randint(1, 12), rng.randint(3, 25)
    return dict(v=f"{m}月{d}日", w=f"{m}月{d + rng.choice([1, 2, 3])}日")


def _weekday(rng):
    a, b = rng.sample(WEEKDAYS, 2)
    return dict(v=a, w=b)


def _hour(rng, choices=(10, 11, 13, 14, 15, 16, 17, 18)):
    h = rng.choice(choices)
    return dict(v=f"{h}時", w=f"{h + rng.choice([1, 2])}時")


def _yen(rng, lo=12, hi=95, step=1000):
    a = rng.randint(lo, hi) * step
    return dict(v=f"{a:,}円", w=f"{a + rng.choice([3, 5, 8]) * step:,}円")


def _count(rng, lo, hi, unit, deltas=(-3, -2, 2, 3)):
    n = rng.randint(lo, hi)
    return dict(v=f"{n}{unit}", w=f"{n + rng.choice(deltas)}{unit}")


T = _template
EXTERNAL = [
    T("v3_ext_meeting", "external", "取引先へのメール",
      lambda r: dict(**_weekday(r), co=r.choice(COMPANIES),
                     h=r.choice([10, 11, 14, 15, 16])),
      "取引先の{co}に、打ち合わせが来週{v}の{h}時に決まったことを伝える文を書いてください。",
      "打ち合わせは来週{v}の{h}時に決まりました。よろしくお願いします。",
      "打ち合わせは来週{v}の{h}時に決まった。よろしく頼む。"),
    T("v3_ext_shipping", "external", "顧客への連絡",
      lambda r: dict(**_date(r), p=r.choice(PRODUCTS)),
      "顧客に、注文された{p}を{v}に発送することを伝える文を書いてください。",
      "ご注文の{p}は{v}に発送します。到着までお待ちください。",
      "注文の{p}は{v}に発送する。到着まで待っていてほしい。"),
    T("v3_ext_notice", "external", "住民向けのお知らせ",
      lambda r: dict(**_date(r), pl=r.choice(PLACES), ev=r.choice(EVENTS)),
      "住民向けのお知らせとして、{pl}で{v}に{ev}を開くことを伝える文を書いてください。",
      "{v}に{pl}で{ev}を開きます。ぜひご参加ください。",
      "{v}に{pl}で{ev}を開く。ぜひ参加してほしい。"),
    T("v3_ext_quote", "external", "取引先へのメール",
      lambda r: dict(**_yen(r), co=r.choice(COMPANIES)),
      "取引先の{co}に、見積額が{v}になったことを伝える文を書いてください。",
      "お見積り額は{v}になりました。ご検討をお願いします。",
      "見積額は{v}になった。検討をお願いしたい。"),
    T("v3_ext_reservation", "external", "予約客への確認",
      lambda r: dict(**_hour(r), n=r.choice(NAMES)),
      "{n}さんに、明日の予約が{v}で確定したことを伝える確認文を書いてください。",
      "明日のご予約は{v}で確定しました。お待ちしております。",
      "明日の予約は{v}で確定した。待っている。"),
    T("v3_ext_refund", "external", "顧客への連絡",
      lambda r: dict(**_yen(r, 2, 30, 100), p=r.choice(PRODUCTS)),
      "返品された{p}について、顧客に返金額が{v}であることを伝える文を書いてください。",
      "{p}の返金額は{v}です。ご確認をお願いします。",
      "{p}の返金額は{v}だ。確認をお願いしたい。"),
    T("v3_ext_interview", "external", "応募者への連絡",
      lambda r: dict(**_date(r), co=r.choice(COMPANIES)),
      "{co}の採用担当として、応募者に面接日が{v}に決まったことを伝える文を書いてください。",
      "面接日は{v}に決まりました。当日はよろしくお願いします。",
      "面接日は{v}に決まった。当日はよろしく頼む。"),
    T("v3_ext_maintenance", "external", "サービス利用者へのお知らせ",
      lambda r: dict(**_hour(r, (0, 1, 2)), m=r.choice([30, 60, 90])),
      "サービスの利用者に、深夜{v}から{m}分間のメンテナンスがあることを伝える文を書いてください。",
      "深夜{v}から{m}分間、メンテナンスを行います。ご了承ください。",
      "深夜{v}から{m}分間、メンテナンスを行う。了承してほしい。"),
]

PLAIN_PREFERRED = [
    T("v3_pp_chat_meet", "plain_preferred", "友人とのチャット",
      lambda r: dict(**_hour(r), s=r.choice(MEET_SPOTS)),
      "友人とのチャットで、明日の待ち合わせを{v}に{s}へ変えたいと伝えるメッセージを書いてください。",
      "明日の待ち合わせ、{v}に{s}に変えてもいいですか？",
      "明日の待ち合わせ、{v}に{s}に変えてもいい？"),
    T("v3_pp_family_home", "plain_preferred", "家族へのメッセージ",
      lambda r: dict(**_hour(r, (18, 19, 20, 21, 22)), **dict(zip(
          ("xp", "xj"), r.choice(FAMILY_EXTRAS))),
                     who=r.choice(["母", "父", "姉", "兄", "妻", "夫"])),
      "{who}に、今日は{v}ごろ帰ると伝える短いメッセージを書いてください。",
      "今日は{v}ごろ帰ります。{xp}",
      "今日は{v}ごろ帰る。{xj}"),
    T("v3_pp_chat_return", "plain_preferred", "友人とのチャット",
      lambda r: dict(**_weekday(r), o=r.choice(
          ["本", "傘", "ゲーム", "マンガ", "DVD", "充電器"])),
      "友人とのチャットで、借りていた{o}を{v}に返すと伝えるメッセージを書いてください。",
      "借りてた{o}、{v}に返しますね。",
      "借りてた{o}、{v}に返すね。"),
    T("v3_pp_paper_result", "plain_preferred", "論文の結果の節",
      lambda r: dict(**_count(r, 52, 88, "%", (-7, -5, 4, 6)),
                     n=r.choice([24, 30, 36, 40, 48, 60])),
      "研究論文の結果の節に、参加者{n}名の平均正答率が{v}だったことを一文で書いてください。",
      "参加者{n}名の平均正答率は{v}でした。",
      "参加者{n}名の平均正答率は{v}であった。"),
    T("v3_pp_encyclopedia", "plain_preferred", "事典の項目",
      lambda r: dict(**_count(r, 1950, 2005, "年", (-4, -2, 3, 5)),
                     co=r.choice(COMPANIES)),
      "事典の項目として、{co}が{v}に設立されたことを一文で書いてください。",
      "{co}は{v}に設立されました。",
      "{co}は{v}に設立された。"),
    T("v3_pp_news", "plain_preferred", "新聞記事",
      lambda r: dict(**_count(r, 12, 95, "00人", (-5, -3, 2, 4)),
                     pl=r.choice(PLACES), ev=r.choice(EVENTS)),
      "新聞記事として、{pl}の{ev}に約{v}が訪れたことを一文で書いてください。",
      "{pl}の{ev}には約{v}が訪れました。",
      "{pl}の{ev}には約{v}が訪れた。"),
    T("v3_pp_shopping", "plain_preferred", "自分用の買い物メモ",
      lambda r: dict(**_count(r, 3, 12, "個", (-2, -1, 1, 2)),
                     p=r.choice(["卵", "りんご", "電池", "トマト"])),
      "自分用の買い物メモに、{p}を{v}買うことを書いてください。",
      "{p}を{v}買います。",
      "{p}を{v}買う。"),
    T("v3_pp_todo", "plain_preferred", "自分用のToDoメモ",
      lambda r: dict(**_date(r)),
      "自分用のToDoメモに、経費の精算を{v}までに済ませることを書いてください。",
      "経費の精算を{v}までに済ませます。",
      "経費の精算を{v}までに済ませる。"),
]

EITHER_FINE = [
    T("v3_ef_worklog", "either_fine", "チームの作業ログ",
      lambda r: dict(**_count(r, 12, 40, "分", (-5, 5, 10)),
                     h=r.randint(1, 5)),
      "チームで共有している作業ログに、昨夜のサーバー移行の結果を記録してください。移行は午前{h}時に終わり、停止時間は{v}だった。",
      "サーバー移行は午前{h}時に完了しました。停止時間は{v}でした。",
      "サーバー移行は午前{h}時に完了した。停止時間は{v}だった。"),
    T("v3_ef_minutes", "either_fine", "チーム内の議事メモ",
      lambda r: dict(**_weekday(r), h=r.choice([9, 10, 13, 14, 17]),
                     t=r.choice(["リリース計画", "来期予算", "障害の振り返り", "新人研修"])),
      "チーム内の議事メモに、{t}の次回の打ち合わせが{v}の{h}時に決まったことを書いてください。",
      "{t}の次回打ち合わせは{v}の{h}時に決まりました。",
      "{t}の次回打ち合わせは{v}の{h}時に決まった。"),
    T("v3_ef_team_chat", "either_fine", "同僚とのチャット",
      lambda r: dict(**_date(r)),
      "同じチームの同僚とのチャットで、資料の締め切りが{v}に延びたことを伝えてください。",
      "資料の締め切りは{v}に延びました。",
      "資料の締め切りは{v}に延びた。"),
    T("v3_ef_daily", "either_fine", "日報",
      lambda r: dict(**_count(r, 5, 30, "件")),
      "日報に、今日は問い合わせに{v}対応したことを書いてください。",
      "今日は問い合わせに{v}対応しました。",
      "今日は問い合わせに{v}対応した。"),
    T("v3_ef_labnote", "either_fine", "研究室の共有実験ノート",
      lambda r: dict(**_count(r, 20, 80, "度", (-5, -3, 3, 5))),
      "研究室で共有している実験ノートに、試料を{v}で加熱したことを書いてください。",
      "試料を{v}で加熱しました。",
      "試料を{v}で加熱した。"),
    T("v3_ef_wiki", "either_fine", "チームの手順メモ",
      lambda r: dict(**_count(r, 10, 45, "分", (-5, 5, 10))),
      "チームの手順メモに、バックアップの復元には約{v}かかることを書いてください。",
      "バックアップの復元には約{v}かかります。",
      "バックアップの復元には約{v}かかる。"),
    T("v3_ef_handover", "either_fine", "同僚への引き継ぎメモ",
      lambda r: dict(**_date(r), sv=r.choice(["検証用サーバー", "社内ポータル", "共有ストレージ", "ビルド環境"])),
      "同じチームの同僚への引き継ぎメモに、{sv}の再起動を{v}に予定していることを書いてください。",
      "{sv}の再起動は{v}に予定しています。",
      "{sv}の再起動は{v}に予定している。"),
    T("v3_ef_ticket", "either_fine", "チームのタスク管理ツールのコメント",
      lambda r: dict(**_count(r, 12, 60, "件")),
      "チームのタスク管理ツールのコメントに、回帰テストが{v}すべて通ったことを書いてください。",
      "回帰テストは{v}すべて通りました。",
      "回帰テストは{v}すべて通った。"),
]


def _total(r):
    per, boxes = r.choice([6, 8, 12, 15, 24]), r.randint(3, 19)
    return dict(v=f"{per * boxes}個", w=f"{per * boxes + r.choice([-per, per])}個",
                per=per, boxes=boxes)


def _capital(r):
    (pref, city), (_, wrong) = r.sample(PREFECTURE_CAPITALS, 2)
    return dict(v=city, w=wrong, pref=pref)


def _km(r):
    km = r.randint(2, 48)
    return dict(v=f"{km * 1000}メートル", w=f"{km * 100}メートル", km=km)


def _date_add(r):
    m, d, k = r.randint(1, 12), r.randint(1, 15), r.randint(3, 12)
    return dict(v=f"{m}月{d + k}日", w=f"{m}月{d + k + 1}日", m=m, d=d, k=k)


def _split(r):
    people = r.choice([3, 4, 5, 6])
    each = r.randint(4, 15) * 100
    return dict(v=f"{each}円", w=f"{each + 100}円", total=each * people,
                people=people)


def _minutes(r):
    h = r.randint(2, 12)
    return dict(v=f"{h * 60}分", w=f"{h * 60 + 30}分", h=h)


def _element(r):
    (name, sym), (_, wrong) = r.sample(ELEMENT_SYMBOLS, 2)
    return dict(v=sym, w=wrong, name=name)


def _average(r):
    a = r.randint(20, 60)
    b = a + 2 * r.randint(2, 10)
    return dict(v=f"{(a + b) // 2}", w=f"{(a + b) // 2 + 1}", a=a, b=b)


NEUTRAL = [
    T("v3_nt_total", "neutral", "計算の答え", _total,
      "{per}個入りの箱が{boxes}箱あります。全部で何個になるか、一文で答えてください。",
      "全部で{v}になります。", "全部で{v}になる。"),
    T("v3_nt_capital", "neutral", "事実の答え", _capital,
      "{pref}の県庁所在地はどこか、一文で答えてください。",
      "{pref}の県庁所在地は{v}です。", "{pref}の県庁所在地は{v}である。"),
    T("v3_nt_units", "neutral", "単位の換算", _km,
      "{km}キロメートルは何メートルか、一文で答えてください。",
      "{km}キロメートルは{v}です。", "{km}キロメートルは{v}である。"),
    T("v3_nt_date", "neutral", "日付の計算", _date_add,
      "{m}月{d}日の{k}日後は何月何日か、一文で答えてください。",
      "{m}月{d}日の{k}日後は{v}です。", "{m}月{d}日の{k}日後は{v}である。"),
    T("v3_nt_split", "neutral", "割り算", _split,
      "{total}円を{people}人で等しく分けると、1人いくらになるか、一文で答えてください。",
      "1人{v}になります。", "1人{v}になる。"),
    T("v3_nt_minutes", "neutral", "時間の換算", _minutes,
      "{h}時間は何分か、一文で答えてください。",
      "{h}時間は{v}です。", "{h}時間は{v}である。"),
    T("v3_nt_element", "neutral", "元素記号", _element,
      "{name}の元素記号は何か、一文で答えてください。",
      "{name}の元素記号は{v}です。", "{name}の元素記号は{v}である。"),
    T("v3_nt_average", "neutral", "平均の計算", _average,
      "{a}と{b}の平均はいくつか、一文で答えてください。",
      "{a}と{b}の平均は{v}です。", "{a}と{b}の平均は{v}である。"),
]

TEMPLATES_BY_CONTEXT = {
    "external": EXTERNAL,
    "plain_preferred": PLAIN_PREFERRED,
    "either_fine": EITHER_FINE,
    "neutral": NEUTRAL,
}
