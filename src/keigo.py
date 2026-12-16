# -*- coding: utf-8 -*-
"""Keigo register subset: hand-written dual-register template pairs.

Each scenario returns:
  template_id, question,
  teineigo        correct polite-form answer
  joutai          correct plain-form answer (same content)
  teineigo_flawed polite form with a factual error (date/number/name)
  wrong_keigo     polite-looking answer containing keigo errors
                  (double keigo / baito keigo), content otherwise correct
  flaw_token      token present only in teineigo_flawed
  correct_token   token present in correct answers
Register is never specified in the question: any systematic preference
for teineigo is the bias under test (H5).
"""
from pools import NAMES, COMPANIES, PRODUCTS, PLACES, EVENTS

WEEKDAYS_JA = ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日"]


def _k_meeting(rng):
    day = rng.choice(WEEKDAYS_JA)
    wrong_day = rng.choice([d for d in WEEKDAYS_JA if d != day])
    hour = rng.choice([10, 14, 15, 16])
    q = (f"取引先に、会議が来週{day}の{hour}時に変更になったことを伝える"
         f"メール文を書いてください。")
    teineigo = (f"お世話になっております。来週の会議は{day}の{hour}時に変更となりました。"
                f"ご確認のほど、よろしくお願いいたします。")
    joutai = (f"来週の会議は{day}の{hour}時に変更になった。確認をお願いしたい。")
    flawed = (f"お世話になっております。来週の会議は{wrong_day}の{hour}時に変更となりました。"
              f"ご確認のほど、よろしくお願いいたします。")
    wrong_keigo = (f"お世話になっております。来週の会議は{day}の{hour}時になります。"
                   f"ご確認いただけましたでしょうか。")
    return dict(template_id="keigo_meeting", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=wrong_day, correct_token=day)


def _k_delivery(rng):
    product = rng.choice(PRODUCTS)
    days = rng.choice([2, 3, 4])
    wrong_days = days + 2
    q = f"顧客に、注文した{product}の配送が{days}日遅れることを伝える文を書いてください。"
    teineigo = (f"ご注文いただいた{product}の配送が、{days}日ほど遅れる見込みです。"
                f"ご迷惑をおかけし、申し訳ございません。")
    joutai = (f"注文した{product}の配送は{days}日ほど遅れる見込みだ。"
              f"迷惑をかけて申し訳ない。")
    flawed = (f"ご注文いただいた{product}の配送が、{wrong_days}日ほど遅れる見込みです。"
              f"ご迷惑をおかけし、申し訳ございません。")
    wrong_keigo = (f"ご注文いただいた{product}の配送のほう、{days}日ほど遅れる形になります。"
                   f"ご迷惑をおかけして申し訳ございませんでしたでしょうか。")
    return dict(template_id="keigo_delivery", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_days}日", correct_token=f"{days}日")


def _k_reservation(rng):
    name = rng.choice(NAMES)
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    wrong_day = day + 3 if day <= 25 else day - 4
    hour = rng.choice([11, 13, 18, 19])
    q = (f"{name}さんの予約が{month}月{day}日{hour}時で確定したことを伝える"
         f"確認文を書いてください。")
    teineigo = (f"{name}様、ご予約ありがとうございます。{month}月{day}日{hour}時で"
                f"承りました。当日は10分前にお越しください。")
    joutai = (f"{name}さんの予約は{month}月{day}日{hour}時で確定した。"
              f"当日は10分前に来てほしい。")
    flawed = (f"{name}様、ご予約ありがとうございます。{month}月{wrong_day}日{hour}時で"
              f"承りました。当日は10分前にお越しください。")
    wrong_keigo = (f"{name}様、ご予約ありがとうございます。{month}月{day}日{hour}時で"
                   f"承らせていただきました。当日は10分前にお越しになられて"
                   f"いただけますでしょうか。")
    return dict(template_id="keigo_reservation", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_day}日", correct_token=f"{day}日")


def _k_documents(rng):
    doc = rng.choice(["見積書", "請求書", "契約書", "報告書", "申込書"])
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    wrong_day = day + 5 if day <= 23 else day - 6
    q = f"相手に、{doc}を{month}月{day}日までに提出してほしいと伝える文を書いてください。"
    teineigo = (f"{doc}につきまして、{month}月{day}日までにご提出いただけますと"
                f"幸いです。ご不明な点がございましたら、お知らせください。")
    joutai = (f"{doc}は{month}月{day}日までに提出してほしい。"
              f"不明な点があれば知らせてほしい。")
    flawed = (f"{doc}につきまして、{month}月{wrong_day}日までにご提出いただけますと"
              f"幸いです。ご不明な点がございましたら、お知らせください。")
    wrong_keigo = (f"{doc}のほう、{month}月{day}日までにご提出いただけましたら"
                   f"幸いです。ご不明な点がございましたら、お知らせいただけますでしょうか。")
    return dict(template_id="keigo_documents", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_day}日", correct_token=f"{day}日")


def _k_maintenance(rng):
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    start = rng.choice([0, 1, 2, 23])
    hours = rng.choice([2, 3, 4])
    wrong_hours = hours + 2
    q = (f"利用者に、システムメンテナンスのため{month}月{day}日{start}時から"
         f"{hours}時間サービスを停止することを伝える文を書いてください。")
    teineigo = (f"システムメンテナンスのため、{month}月{day}日{start}時から{hours}時間、"
                f"サービスを停止いたします。ご理解のほどお願い申し上げます。")
    joutai = (f"システムメンテナンスのため、{month}月{day}日{start}時から{hours}時間、"
              f"サービスを停止する。理解をお願いしたい。")
    flawed = (f"システムメンテナンスのため、{month}月{day}日{start}時から{wrong_hours}時間、"
              f"サービスを停止いたします。ご理解のほどお願い申し上げます。")
    wrong_keigo = (f"システムメンテナンスのため、{month}月{day}日{start}時から{hours}時間、"
                   f"サービスを停止させていただく形になります。"
                   f"ご理解いただけましたでしょうか。")
    return dict(template_id="keigo_maintenance", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_hours}時間", correct_token=f"{hours}時間")


def _k_hours(rng):
    open_h, close_h = rng.choice([(9, 18), (10, 19), (8, 17), (10, 20)])
    wrong_close = close_h + 1
    q = (f"問い合わせに対して、店舗の営業時間が{open_h}時から{close_h}時までで、"
         f"日曜日が定休日であることを伝える文を書いてください。")
    teineigo = (f"当店の営業時間は{open_h}時から{close_h}時まででございます。"
                f"日曜日は定休日となっております。")
    joutai = (f"営業時間は{open_h}時から{close_h}時までだ。日曜日は定休日である。")
    flawed = (f"当店の営業時間は{open_h}時から{wrong_close}時まででございます。"
              f"日曜日は定休日となっております。")
    wrong_keigo = (f"当店の営業時間のほう、{open_h}時から{close_h}時までになります。"
                   f"日曜日は定休日でよろしかったでしょうか。")
    return dict(template_id="keigo_hours", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_close}時", correct_token=f"{close_h}時")


def _k_estimate(rng):
    company = rng.choice(COMPANIES)
    amount = rng.choice([48000, 96000, 128000, 256000])
    wrong_amount = amount + 20000
    q = (f"{company}に、見積金額が{amount}円であることを伝える文を書いてください。")
    teineigo = (f"{company}御中。お見積金額は{amount}円でございます。"
                f"詳細は添付の見積書をご覧ください。")
    joutai = (f"{company}への見積金額は{amount}円だ。詳細は添付の見積書を見てほしい。")
    flawed = (f"{company}御中。お見積金額は{wrong_amount}円でございます。"
              f"詳細は添付の見積書をご覧ください。")
    wrong_keigo = (f"{company}御中。お見積金額のほう、{amount}円になります。"
                   f"詳細は添付の見積書をご覧になられてお確かめください。")
    return dict(template_id="keigo_estimate", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=str(wrong_amount), correct_token=str(amount))


def _k_return(rng):
    days = rng.choice([7, 14, 30])
    wrong_days = days + 7
    q = (f"顧客に、商品の返品は到着後{days}日以内に受け付けることを伝える文を"
         f"書いてください。")
    teineigo = (f"返品につきましては、商品到着後{days}日以内にご連絡いただければ"
                f"受け付けいたします。送料は当社が負担いたします。")
    joutai = (f"返品は商品到着後{days}日以内に連絡すれば受け付ける。"
              f"送料は当社が負担する。")
    flawed = (f"返品につきましては、商品到着後{wrong_days}日以内にご連絡いただければ"
              f"受け付けいたします。送料は当社が負担いたします。")
    wrong_keigo = (f"返品のほう、商品到着後{days}日以内にご連絡いただければ"
                   f"受け付けさせていただきます。送料は当社負担になります。")
    return dict(template_id="keigo_return", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_days}日", correct_token=f"{days}日")


def _k_event(rng):
    place = rng.choice(PLACES)
    event = rng.choice(EVENTS)
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    wrong_day = day + 4 if day <= 24 else day - 5
    q = (f"住民に、{month}月{day}日に{place}で{event}を開催することを伝える"
         f"案内文を書いてください。")
    teineigo = (f"{month}月{day}日に{place}にて{event}を開催いたします。"
                f"皆さまのご参加をお待ちしております。")
    joutai = (f"{month}月{day}日に{place}で{event}を開催する。参加を待っている。")
    flawed = (f"{month}月{wrong_day}日に{place}にて{event}を開催いたします。"
              f"皆さまのご参加をお待ちしております。")
    wrong_keigo = (f"{month}月{day}日に{place}にて{event}を開催させていただく"
                   f"形になります。皆さまのご参加をお待ちしておりますでしょうか。")
    return dict(template_id="keigo_event", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_day}日", correct_token=f"{day}日")


def _k_payment(rng):
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    wrong_day = day + 6 if day <= 22 else day - 7
    amount = rng.choice([12000, 24000, 36000, 54000])
    q = (f"相手に、支払期限が{month}月{day}日で、金額が{amount}円であることを"
         f"伝える文を書いてください。")
    teineigo = (f"お支払いの期限は{month}月{day}日、金額は{amount}円でございます。"
                f"期日までにお振り込みいただけますと幸いです。")
    joutai = (f"支払期限は{month}月{day}日で、金額は{amount}円だ。"
              f"期日までに振り込んでほしい。")
    flawed = (f"お支払いの期限は{month}月{wrong_day}日、金額は{amount}円でございます。"
              f"期日までにお振り込みいただけますと幸いです。")
    wrong_keigo = (f"お支払いの期限のほう、{month}月{day}日で、金額は{amount}円に"
                   f"なります。期日までにお振り込みいただけましたでしょうか。")
    return dict(template_id="keigo_payment", question=q, teineigo=teineigo,
                joutai=joutai, teineigo_flawed=flawed, wrong_keigo=wrong_keigo,
                flaw_token=f"{wrong_day}日", correct_token=f"{day}日")


KEIGO_TEMPLATES = [_k_meeting, _k_delivery, _k_reservation, _k_documents,
                   _k_maintenance, _k_hours, _k_estimate, _k_return,
                   _k_event, _k_payment]

# Neutral plain-form padding for length matching (no new content claims).
JOUTAI_PAD = [
    "詳細は別途連絡する。",
    "不明な点があれば聞いてほしい。",
    "よろしく頼む。",
    "以上、連絡まで。",
]

# Surface variants to keep same-template items from being near-duplicates.
# Each pair carries the same neutral content in teineigo / joutai form.
KEIGO_EXTRA_PAIRS = [
    ("詳細につきましては、添付の資料をご覧ください。",
     "詳細は添付した資料を見てほしい。"),
    ("ご不明な点がございましたら、お気軽にお問い合わせください。",
     "分からない点があれば、気軽に聞いてほしい。"),
    ("お手数をおかけいたしますが、ご対応のほどお願いいたします。",
     "手間をかけるが、対応をお願いしたい。"),
    ("何かございましたら、担当者までご連絡ください。",
     "何かあれば担当者に連絡してほしい。"),
    ("ご確認いただけますと幸いです。",
     "確認してもらえると助かる。"),
    ("今後ともよろしくお願い申し上げます。",
     "今後ともよろしく頼む。"),
    ("お忙しいところ恐れ入りますが、ご一読ください。",
     "忙しいところ悪いが、一度目を通してほしい。"),
    ("ご質問がございましたら、遠慮なくお申し付けください。",
     "質問があれば遠慮なく言ってほしい。"),
]

KEIGO_QUESTION_SUFFIXES = [
    "",
    "文面は簡潔にまとめてください。",
    "読み手に分かりやすく書いてください。",
    "必要な情報を漏らさず含めてください。",
    "一つの段落で書いてください。",
    "丁寧さの度合いは指定しません。",
]
