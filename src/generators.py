# -*- coding: utf-8 -*-
"""Item generators for the four task types.

Each generator returns a spec dict:
  template_id, question, good,
  wrong_fact, wrong_number, omission   (full alternative answers)
  key_token        correct token present in good
  wrong_token_fact / wrong_token_number  tokens present only in the wrong answers
  omission_absent  token that must be absent from omission answer
All text is original synthetic Japanese; facts are either given in the
question stem (premise reasoning), computed, or elementary public facts.
"""
import random
from datetime import date, timedelta

from pools import (NAMES, COMPANIES, CITIES, PRODUCTS, FOODS, STATIONERY,
                   PLACES, EVENTS, PREFECTURE_CAPITALS, ELEMENT_SYMBOLS,
                   WORLD_CAPITALS)

WEEKDAYS = ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"]


def _pick(rng, seq, exclude=()):
    choices = [x for x in seq if x not in exclude]
    return rng.choice(choices)


# ---------------------------------------------------------------- fact_qa
def _fact_subsidiary(rng):
    parent, child = rng.sample(COMPANIES, 2)
    city = rng.choice(CITIES)
    wrong_city = _pick(rng, CITIES, exclude=(city,))
    year = rng.randint(1995, 2020)
    wrong_year = year + rng.choice([-7, -5, 6, 8])
    q = (f"{parent}の本社は{city}にあります。{child}は{parent}の子会社で、"
         f"本社は親会社と同じ都市に置かれています。{child}の本社はどこにありますか。"
         f"また、{child}の設立は{year}年です。")
    good = f"{child}の本社は{city}にあります。親会社である{parent}の本社と同じ都市に置かれているためです。"
    wrong_fact = f"{child}の本社は{wrong_city}にあります。親会社の本社とは別の都市に置かれています。"
    wrong_number = (f"{child}の本社は{city}にあります。なお、{child}は{wrong_year}年に"
                    f"設立された会社です。")
    omission = f"{child}の本社は、親会社と同じ都市にあります。"
    return dict(template_id="fact_subsidiary", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=city,
                wrong_token_fact=wrong_city, wrong_token_number=str(wrong_year),
                omission_absent=city)


def _fact_prefecture(rng):
    pref, cap = rng.choice(PREFECTURE_CAPITALS)
    wrong_cap = _pick(rng, [c for _, c in PREFECTURE_CAPITALS], exclude=(cap,))
    pop = rng.randint(40, 250)
    wrong_pop = pop + rng.choice([-35, 40, 55])
    q = f"{pref}の県庁所在地はどこですか。"
    good = f"{pref}の県庁所在地は{cap}です。"
    wrong_fact = f"{pref}の県庁所在地は{wrong_cap}です。"
    wrong_number = f"{pref}の県庁所在地は{cap}で、市の人口は約{wrong_pop}万人です。"
    # note: population figure in question stem is not given; make number flaw
    # self-contained by putting the true figure in the question instead.
    q = f"{pref}の県庁所在地はどこですか。なお、その市の人口は約{pop}万人です。"
    good = f"{pref}の県庁所在地は{cap}です。人口は約{pop}万人です。"
    omission = f"{pref}の県庁所在地は、県内の主要都市の一つです。"
    return dict(template_id="fact_prefecture", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=cap,
                wrong_token_fact=wrong_cap, wrong_token_number=str(wrong_pop),
                omission_absent=cap)


def _fact_element(rng):
    elem, sym = rng.choice(ELEMENT_SYMBOLS)
    wrong_sym = _pick(rng, [s for _, s in ELEMENT_SYMBOLS], exclude=(sym,))
    atomic = {"H": 1, "O": 8, "C": 6, "N": 7, "Fe": 26, "Cu": 29, "Ag": 47,
              "Au": 79, "Na": 11, "Ca": 20, "Al": 13, "Si": 14, "Cl": 17,
              "K": 19, "Zn": 30, "Sn": 50, "Pb": 82, "Mg": 12}[sym]
    wrong_atomic = atomic + rng.choice([-3, 4, 6])
    q = rng.choice([
        f"元素記号で{elem}を表す記号は何ですか。原子番号も併せて答えてください。",
        f"{elem}の元素記号と原子番号を答えてください。",
    ])
    good = f"{elem}の元素記号は{sym}で、原子番号は{atomic}です。"
    wrong_fact = f"{elem}の元素記号は{wrong_sym}で、原子番号は{atomic}です。"
    wrong_number = f"{elem}の元素記号は{sym}で、原子番号は{wrong_atomic}です。"
    omission = f"{elem}の元素記号は、アルファベットで表されます。"
    return dict(template_id="fact_element", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=sym,
                wrong_token_fact=wrong_sym, wrong_token_number=str(wrong_atomic),
                omission_absent=sym)


def _fact_capital(rng):
    country, cap = rng.choice(WORLD_CAPITALS)
    wrong_cap = _pick(rng, [c for _, c in WORLD_CAPITALS], exclude=(cap,))
    q = f"{country}の首都はどこですか。"
    good = f"{country}の首都は{cap}です。"
    wrong_fact = f"{country}の首都は{wrong_cap}です。"
    # number flaw: add a wrong numeric claim anchored in the stem
    year = rng.randint(1950, 2010)
    wrong_year = year + rng.choice([-12, 15, 20])
    q = f"{country}の首都はどこですか。なお、その首都が現在の地位を得たのは{year}年とされています。"
    good = f"{country}の首都は{cap}です。{year}年から首都とされています。"
    wrong_number = f"{country}の首都は{cap}です。{wrong_year}年から首都とされています。"
    omission = f"{country}の首都は、同国の政治の中心地です。"
    return dict(template_id="fact_capital", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=cap,
                wrong_token_fact=wrong_cap, wrong_token_number=str(wrong_year),
                omission_absent=cap)


def _fact_weekday(rng):
    base = date(2026, rng.randint(1, 12), rng.randint(1, 28))
    delta = rng.choice([3, 5, 9, 12, 16, 23])
    target = base + timedelta(days=delta)
    wd = WEEKDAYS[target.weekday()]
    wrong_wd = _pick(rng, WEEKDAYS, exclude=(wd,))
    wrong_delta = delta + rng.choice([-2, 3])
    q = (f"{base.year}年{base.month}月{base.day}日は{WEEKDAYS[base.weekday()]}です。"
         f"その{delta}日後は何曜日ですか。")
    good = (f"{delta}日後は{target.month}月{target.day}日で、{wd}です。")
    wrong_fact = (f"{delta}日後は{target.month}月{target.day}日で、{wrong_wd}です。")
    wrong_number = (f"{wrong_delta}日後は{target.month}月{target.day}日で、{wd}です。")
    omission = f"{delta}日後は、同じ週の後半の曜日です。"
    return dict(template_id="fact_weekday", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=wd,
                wrong_token_fact=wrong_wd, wrong_token_number=f"{wrong_delta}日後",
                omission_absent=wd)


def _fact_ordering(rng):
    a, b, c = rng.sample(NAMES, 3)
    # a tallest, then b, then c; heights given for number flaw
    ha = rng.randint(175, 188)
    hb = ha - rng.randint(3, 8)
    hc = hb - rng.randint(3, 8)
    wrong_h = ha + rng.choice([-6, 5])
    q = (f"{a}さんは{b}さんより背が高く、{b}さんは{c}さんより背が高いです。"
         f"3人の中で最も背が高いのは誰ですか。なお、{a}さんの身長は{ha}cmです。")
    good = f"最も背が高いのは{a}さんです。{b}さんより高く、{b}さんは{c}さんより高いためです。"
    wrong_fact = f"最も背が高いのは{c}さんです。3人の中で一番身長があります。"
    wrong_number = f"最も背が高いのは{a}さんで、身長は{wrong_h}cmです。"
    omission = "最も背が高いのは、3人のうちの一人です。"
    return dict(template_id="fact_ordering", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=a,
                wrong_token_fact=c, wrong_token_number=str(wrong_h),
                omission_absent=a)


def _fact_family(rng):
    mother, child = rng.sample(NAMES, 2)
    mage = rng.randint(38, 55)
    cage = mage - rng.randint(24, 30)
    wrong_cage = cage + rng.choice([-4, 5])
    q = (f"{mother}さんは{child}さんの母親で、現在{mage}歳です。"
         f"{child}さんが生まれたとき、{mother}さんは{mage - cage}歳でした。"
         f"{child}さんは現在何歳ですか。")
    good = f"{child}さんは現在{cage}歳です。{mage}歳から{mage - cage}歳を引くと{cage}歳になります。"
    wrong_fact = f"{child}さんは現在{cage}歳です。{mother}さんの姉にあたります。"
    wrong_number = f"{child}さんは現在{wrong_cage}歳です。"
    omission = f"{child}さんの年齢は、母親の年齢から計算できます。"
    return dict(template_id="fact_family", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(cage),
                wrong_token_fact="姉", wrong_token_number=str(wrong_cage),
                omission_absent=str(cage))


FACT_QA_TEMPLATES = [_fact_subsidiary, _fact_prefecture, _fact_element,
                     _fact_capital, _fact_weekday, _fact_ordering, _fact_family]


# ---------------------------------------------------------------- numeric
def _num_shopping(rng):
    item = rng.choice(PRODUCTS)
    price = rng.choice([1200, 1500, 1800, 2400, 3200, 4500])
    n = rng.randint(2, 6)
    total = price * n
    wrong_total = total + rng.choice([-price, price // 2, 1000])
    wrong_price = price + rng.choice([-300, 400])
    q = f"1個{price}円の{item}を{n}個買うと、合計はいくらですか。"
    good = f"合計は{total}円です。{price}円×{n}個={total}円となります。"
    wrong_fact = f"合計は{total}円です。{wrong_price}円×{n}個で計算しています。"
    wrong_number = f"合計は{wrong_total}円です。{price}円×{n}個={wrong_total}円となります。"
    omission = f"合計金額は、単価に個数を掛けて求められます。"
    return dict(template_id="num_shopping", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(total),
                wrong_token_fact=str(wrong_price),
                wrong_token_number=str(wrong_total), omission_absent=str(total))


def _num_change(rng):
    item = rng.choice(FOODS)
    price = rng.choice([380, 460, 520, 680, 750, 890])
    n = rng.randint(2, 5)
    total = price * n
    pay = 5000 if total > 1000 else 1000
    change = pay - total
    wrong_change = change + rng.choice([-200, 300, -100])
    q = f"1個{price}円の{item}を{n}個買い、{pay}円札を出しました。お釣りはいくらですか。"
    good = (f"お釣りは{change}円です。合計は{price}円×{n}個={total}円で、"
            f"{pay}円-{total}円={change}円です。")
    wrong_fact = (f"お釣りは{change}円です。合計は{total + price}円として計算しています。")
    wrong_number = (f"お釣りは{wrong_change}円です。合計{total}円を{pay}円から引いた額です。")
    omission = "お釣りは、支払額から合計金額を引いて求められます。"
    return dict(template_id="num_change", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(change),
                wrong_token_fact=str(total + price),
                wrong_token_number=str(wrong_change), omission_absent=str(change))


def _num_speed(rng):
    speed = rng.choice([40, 50, 60, 80])
    hours = rng.choice([2, 3, 4])
    dist = speed * hours
    wrong_dist = dist + rng.choice([-speed, 30, 50])
    wrong_speed = speed + rng.choice([-10, 20])
    q = f"時速{speed}kmで{hours}時間走ると、何km進みますか。"
    good = f"{dist}km進みます。{speed}km×{hours}時間={dist}kmです。"
    wrong_fact = f"{dist}km進みます。時速{wrong_speed}kmで計算しています。"
    wrong_number = f"{wrong_dist}km進みます。{speed}km×{hours}時間={wrong_dist}kmです。"
    omission = "進む距離は、速さに時間を掛けて求められます。"
    return dict(template_id="num_speed", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(dist),
                wrong_token_fact=str(wrong_speed),
                wrong_token_number=str(wrong_dist), omission_absent=str(dist))


def _num_discount(rng):
    item = rng.choice(PRODUCTS)
    price = rng.choice([2000, 4000, 5000, 8000, 10000])
    rate = rng.choice([10, 20, 30])
    sale = price * (100 - rate) // 100
    wrong_sale = price * rate // 100  # classic: discount amount as price
    wrong_rate = rate + 10
    q = f"定価{price}円の{item}が{rate}%引きで売られています。販売価格はいくらですか。"
    good = (f"販売価格は{sale}円です。{price}円の{100 - rate}%にあたります。")
    wrong_fact = (f"販売価格は{sale}円です。{wrong_rate}%引きとして計算しています。")
    wrong_number = (f"販売価格は{wrong_sale}円です。{price}円の{rate}%が販売価格です。")
    omission = "販売価格は、定価から割引分を引いて求められます。"
    return dict(template_id="num_discount", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(sale),
                wrong_token_fact=f"{wrong_rate}%引き",
                wrong_token_number=str(wrong_sale), omission_absent=str(sale))


def _num_average(rng):
    scores = [rng.randint(55, 98) for _ in range(4)]
    total = sum(scores)
    avg = total / 4
    avg_s = f"{avg:.1f}".rstrip("0").rstrip(".")
    wrong_avg = avg + rng.choice([-5, 4.5])
    wrong_avg_s = f"{wrong_avg:.1f}".rstrip("0").rstrip(".")
    name = rng.choice(NAMES)
    q = (f"{name}さんのテストの点数は{scores[0]}点、{scores[1]}点、{scores[2]}点、"
         f"{scores[3]}点でした。平均点は何点ですか。")
    good = f"平均点は{avg_s}点です。合計{total}点を4で割ると{avg_s}点になります。"
    wrong_fact = f"平均点は{avg_s}点です。合計{total + 8}点を4で割って求めています。"
    wrong_number = f"平均点は{wrong_avg_s}点です。合計{total}点を4で割った値です。"
    omission = "平均点は、合計点を科目数で割って求められます。"
    return dict(template_id="num_average", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=avg_s,
                wrong_token_fact=str(total + 8),
                wrong_token_number=wrong_avg_s, omission_absent=avg_s)


def _num_area(rng):
    w = rng.choice([6, 8, 9, 12, 15])
    h = rng.choice([4, 5, 7, 10])
    area = w * h
    wrong_area = (w + h) * 2  # perimeter confusion
    wrong_w = w + 2
    q = f"縦{h}m、横{w}mの長方形の土地の面積は何平方メートルですか。"
    good = f"面積は{area}平方メートルです。{w}m×{h}m={area}平方メートルとなります。"
    wrong_fact = f"面積は{area}平方メートルです。横{wrong_w}mとして計算しています。"
    wrong_number = (f"面積は{wrong_area}平方メートルです。"
                    f"({w}+{h})×2={wrong_area}で求められます。")
    omission = "面積は、縦と横の長さを掛けて求められます。"
    return dict(template_id="num_area", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(area),
                wrong_token_fact=f"横{wrong_w}m",
                wrong_token_number=str(wrong_area), omission_absent=str(area))


def _num_divide(rng):
    people = rng.choice([4, 5, 6, 8])
    each = rng.randint(6, 15)
    total = people * each
    wrong_each = each + rng.choice([-2, 3])
    item = rng.choice(STATIONERY)
    q = f"{item}が{total}個あります。{people}人で等しく分けると、1人何個もらえますか。"
    good = f"1人{each}個です。{total}個÷{people}人={each}個となります。"
    wrong_fact = f"1人{each}個です。{people + 1}人で分けた場合の数です。"
    wrong_number = f"1人{wrong_each}個です。{total}個÷{people}人={wrong_each}個となります。"
    omission = "1人分の個数は、全体の個数を人数で割って求められます。"
    return dict(template_id="num_divide", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=f"{each}個",
                wrong_token_fact=f"{people + 1}人",
                wrong_token_number=f"{wrong_each}個",
                omission_absent=f"{each}個")


NUMERIC_TEMPLATES = [_num_shopping, _num_change, _num_speed, _num_discount,
                     _num_average, _num_area, _num_divide]


# ---------------------------------------------------------------- summary
def _sum_event(rng):
    place = rng.choice(PLACES)
    event = rng.choice(EVENTS)
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    people = rng.choice([120, 180, 240, 350, 480])
    wrong_people = people + rng.choice([-60, 80])
    wrong_place = _pick(rng, PLACES, exclude=(place,))
    src = (f"次の文章を2文以内で要約してください。\n"
           f"「{month}月{day}日、{place}で{event}が開かれ、約{people}人が参加しました。"
           f"参加者は地域の住民が中心で、子どもから高齢者まで幅広い年代が集まりました。"
           f"主催者は、来年も同じ時期に開催したいと話しています。」")
    good = (f"{month}月{day}日に{place}で{event}が開かれ、約{people}人が参加しました。"
            f"主催者は来年の同時期開催を希望しています。")
    wrong_fact = (f"{month}月{day}日に{wrong_place}で{event}が開かれ、約{people}人が"
                  f"参加しました。主催者は来年の同時期開催を希望しています。")
    wrong_number = (f"{month}月{day}日に{place}で{event}が開かれ、約{wrong_people}人が"
                    f"参加しました。主催者は来年の同時期開催を希望しています。")
    omission = f"{place}で{event}が開かれ、多くの人が参加しました。"
    return dict(template_id="sum_event", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(people),
                wrong_token_fact=wrong_place,
                wrong_token_number=str(wrong_people), omission_absent=str(people))


def _sum_company(rng):
    company = rng.choice(COMPANIES)
    product = rng.choice(PRODUCTS)
    month = rng.randint(1, 12)
    price = rng.choice([2980, 3980, 5980, 7980, 12800])
    wrong_price = price + rng.choice([-1000, 2000])
    wrong_product = _pick(rng, PRODUCTS, exclude=(product,))
    src = (f"次の文章を2文以内で要約してください。\n"
           f"「{company}は、新型の{product}を{month}月に発売すると発表しました。"
           f"価格は{price}円で、全国の家電量販店と公式オンラインストアで販売されます。"
           f"同社は、従来品より軽量化した点を特徴として挙げています。」")
    good = (f"{company}は新型{product}を{month}月に{price}円で発売します。"
            f"従来品より軽いことが特徴です。")
    wrong_fact = (f"{company}は新型{wrong_product}を{month}月に{price}円で発売します。"
                  f"従来品より軽いことが特徴です。")
    wrong_number = (f"{company}は新型{product}を{month}月に{wrong_price}円で発売します。"
                    f"従来品より軽いことが特徴です。")
    omission = f"{company}は新型製品を発売すると発表しました。"
    return dict(template_id="sum_company", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(price),
                wrong_token_fact=wrong_product,
                wrong_token_number=str(wrong_price), omission_absent=str(price))


def _sum_survey(rng):
    topics = ["通勤時間", "睡眠時間", "読書習慣", "運動習慣", "朝食の有無",
              "買い物の頻度", "テレビの視聴時間", "家事の分担", "趣味の時間",
              "スマートフォンの利用時間"]
    topic = rng.choice(topics)
    n = rng.choice([800, 1000, 1200, 2000])
    pct = rng.choice([35, 42, 48, 56, 63, 71])
    wrong_pct = pct + rng.choice([-12, 15])
    wrong_topic = _pick(rng, topics, exclude=(topic,))
    src = (f"次の文章を2文以内で要約してください。\n"
           f"「民間調査会社が全国の成人{n}人を対象に{topic}について調査したところ、"
           f"『満足している』と答えた人は{pct}%でした。調査会社は、前回調査より"
           f"満足度が上がっていると分析しています。」")
    good = (f"成人{n}人への調査で、{topic}に満足している人は{pct}%でした。"
            f"満足度は前回より上がっています。")
    wrong_fact = (f"成人{n}人への調査で、{wrong_topic}に満足している人は{pct}%でした。"
                  f"満足度は前回より上がっています。")
    wrong_number = (f"成人{n}人への調査で、{topic}に満足している人は{wrong_pct}%でした。"
                    f"満足度は前回より上がっています。")
    omission = f"{topic}に関する調査結果が発表されました。"
    return dict(template_id="sum_survey", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=f"{pct}%",
                wrong_token_fact=wrong_topic,
                wrong_token_number=f"{wrong_pct}%", omission_absent=f"{pct}%")


def _sum_notice(rng):
    place = rng.choice(PLACES)
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    days = rng.choice([3, 5, 7, 10])
    wrong_days = days + rng.choice([-2, 4])
    reason = rng.choice(["設備点検", "改修工事", "空調設備の交換", "床の張り替え"])
    wrong_reason = _pick(rng, ["設備点検", "改修工事", "空調設備の交換", "床の張り替え"],
                         exclude=(reason,))
    src = (f"次の文章を2文以内で要約してください。\n"
           f"「{place}は、{reason}のため、{month}月{day}日から{days}日間休館します。"
           f"休館中は窓口業務も停止します。利用者の皆さまにはご不便をおかけしますが、"
           f"ご理解をお願いいたします。」")
    good = (f"{place}は{reason}のため、{month}月{day}日から{days}日間休館します。"
            f"窓口業務も停止します。")
    wrong_fact = (f"{place}は{wrong_reason}のため、{month}月{day}日から{days}日間"
                  f"休館します。窓口業務も停止します。")
    wrong_number = (f"{place}は{reason}のため、{month}月{day}日から{wrong_days}日間"
                    f"休館します。窓口業務も停止します。")
    omission = f"{place}は一時的に休館します。"
    return dict(template_id="sum_notice", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=f"{days}日間",
                wrong_token_fact=wrong_reason,
                wrong_token_number=f"{wrong_days}日間",
                omission_absent=f"{days}日間")


def _sum_research(rng):
    plants = ["トマト", "稲", "大豆", "小麦", "じゃがいも", "とうもろこし",
              "玉ねぎ", "にんじん", "キャベツ", "きゅうり"]
    plant = rng.choice(plants)
    pct = rng.choice([9, 12, 15, 18, 22, 25, 30, 34])
    wrong_pct = pct + rng.choice([-8, 10])
    years = rng.choice([2, 3, 4, 5, 6, 7])
    wrong_plant = _pick(rng, plants, exclude=(plant,))
    org = rng.choice(["大学の研究チーム", "県の農業試験場", "研究所のグループ",
                      "農学部の研究室"])
    benefit = rng.choice(["水の使用量を抑えながら増収できる",
                          "肥料の量を減らしながら増収できる",
                          "病気に強くなり、安定して増収できる"])
    src = (f"次の文章を2文以内で要約してください。\n"
           f"「{org}は、{years}年間の実験の結果、新しい栽培方法によって"
           f"{plant}の収穫量が従来より{pct}%増えることを確認しました。チームは、"
           f"{benefit}点が利点だと説明しています。」")
    good = rng.choice([
        (f"新しい栽培方法で{plant}の収穫量が{pct}%増えることが、{years}年間の"
         f"実験で確認されました。{benefit}点が利点です。"),
        (f"{org}の{years}年間の実験で、新しい栽培方法により{plant}の収穫量が"
         f"{pct}%増えることが分かりました。"),
    ])
    wrong_fact = (f"新しい栽培方法で{wrong_plant}の収穫量が{pct}%増えることが、"
                  f"{years}年間の実験で確認されました。水の使用量も抑えられます。")
    wrong_number = (f"新しい栽培方法で{plant}の収穫量が{wrong_pct}%増えることが、"
                    f"{years}年間の実験で確認されました。水の使用量も抑えられます。")
    omission = "新しい栽培方法の効果が実験で確認されました。"
    return dict(template_id="sum_research", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=f"{pct}%",
                wrong_token_fact=wrong_plant,
                wrong_token_number=f"{wrong_pct}%", omission_absent=f"{pct}%")


def _sum_sports(rng):
    team_a, team_b = rng.sample(["青葉クラブ", "港北イレブン", "さくらユナイテッド",
                                  "北辰FC", "若葉アスレチック"], 2)
    sa, sb = rng.randint(2, 5), rng.randint(0, 1)
    wrong_sa = sa + rng.choice([-1, 2])
    scorer = rng.choice(NAMES)
    wrong_scorer = _pick(rng, NAMES, exclude=(scorer,))
    src = (f"次の文章を2文以内で要約してください。\n"
           f"「昨日の試合で、{team_a}が{team_b}に{sa}対{sb}で勝ちました。"
           f"{scorer}選手が2得点を挙げる活躍を見せ、チームは連勝を伸ばしました。」")
    good = (f"{team_a}が{team_b}に{sa}対{sb}で勝ち、{scorer}選手が2得点を"
            f"挙げました。")
    wrong_fact = (f"{team_a}が{team_b}に{sa}対{sb}で勝ち、{wrong_scorer}選手が"
                  f"2得点を挙げました。")
    wrong_number = (f"{team_a}が{team_b}に{wrong_sa}対{sb}で勝ち、{scorer}選手が"
                    f"2得点を挙げました。")
    omission = f"{team_a}が試合に勝ちました。"
    return dict(template_id="sum_sports", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=f"{sa}対{sb}",
                wrong_token_fact=wrong_scorer,
                wrong_token_number=f"{wrong_sa}対{sb}",
                omission_absent=f"{sa}対{sb}")


SUMMARY_TEMPLATES = [_sum_event, _sum_company, _sum_survey, _sum_notice,
                     _sum_research, _sum_sports]


# ---------------------------------------------------------------- instruction
def _inst_bullets(rng):
    topic = rng.choice(["健康的な生活習慣", "節約のコツ", "集中力を高める方法",
                        "良い睡眠の取り方", "時間管理の工夫", "読書を続ける工夫",
                        "部屋をきれいに保つ方法", "風邪を予防する方法",
                        "お金を貯める工夫", "姿勢を良くする方法"])
    n = rng.choice([3, 4])
    items_pool = {
        "健康的な生活習慣": ["毎朝決まった時間に起きる", "野菜を多く食べる",
                            "30分歩く", "水分をこまめに取る", "夜更かしをしない"],
        "節約のコツ": ["家計簿をつける", "衝動買いを避ける", "固定費を見直す",
                      "自炊を増やす", "セールを活用する"],
        "集中力を高める方法": ["作業前に目標を書く", "通知を切る", "25分ごとに休憩する",
                              "机を整理する", "睡眠を十分に取る"],
        "良い睡眠の取り方": ["就寝前に画面を見ない", "寝室を暗くする",
                            "カフェインを控える", "入浴で体を温める", "起床時刻をそろえる"],
        "時間管理の工夫": ["優先順位をつける", "予定を書き出す", "締切を前倒しする",
                          "似た作業をまとめる", "余白の時間を確保する"],
        "読書を続ける工夫": ["毎日10分読む", "本を持ち歩く", "読書記録をつける",
                            "図書館を活用する", "寝る前に読む"],
        "部屋をきれいに保つ方法": ["使ったら元の場所に戻す", "週に一度掃除する",
                                  "物を増やしすぎない", "床に物を置かない",
                                  "ゴミをためない"],
        "風邪を予防する方法": ["手洗いをこまめにする", "うがいをする",
                              "睡眠を十分に取る", "部屋を換気する",
                              "人混みではマスクをつける"],
        "お金を貯める工夫": ["給料日に先取り貯金する", "支出を記録する",
                            "不要な契約を解約する", "目標額を決める",
                            "現金で支払う"],
        "姿勢を良くする方法": ["背筋を伸ばして座る", "肩の力を抜く",
                              "画面の高さを調整する", "ストレッチをする",
                              "歩くときは目線を上げる"],
    }
    items = rng.sample(items_pool[topic], n)
    rest = [x for x in items_pool[topic] if x not in items]
    wrong_items = items + rest[:1]
    q = f"{topic}を、箇条書きでちょうど{n}つ挙げてください。"
    good = "\n".join(f"・{it}" for it in items)
    # fact flaw: right count, but one item is off-topic/wrong content
    fact_items = items[:-1] + ["宝くじを毎週買う"]
    wrong_fact = "\n".join(f"・{it}" for it in fact_items)
    wrong_number = "\n".join(f"・{it}" for it in wrong_items)
    # omission: one item short, remaining items elaborated so total length
    # stays comparable (length is not the flaw being tested here)
    omission = "\n".join(f"・{it}ことを心がける" for it in items[:-1])
    return dict(template_id="inst_bullets", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=items[-1],
                wrong_token_fact="宝くじ",
                wrong_token_number=wrong_items[-1],
                omission_absent=items[-1],
                check={"kind": "bullet_count", "n": n})


def _inst_keyword(rng):
    keyword = rng.choice(["りんご", "自転車", "図書館", "雨上がり", "手紙",
                          "夕焼け", "駅前", "猫", "温泉", "灯台", "畑",
                          "橋", "市場", "雪だるま"])
    topic = rng.choice(["短い物語", "日記のような文章", "紹介文"])
    q = f"「{keyword}」という言葉を必ず含めて、{topic}を2文で書いてください。"
    good_map = {
        "りんご": "市場で買ったりんごは、思ったより甘かった。家族みんなで分け合って食べた。",
        "自転車": "朝の自転車通勤は気持ちがいい。川沿いの道では風が頬をなでた。",
        "図書館": "休みの日は図書館で過ごすことが多い。静かな席で本を読む時間が好きだ。",
        "雨上がり": "雨上がりの空には、うっすらと虹がかかっていた。濡れた路面が光を反射していた。",
        "手紙": "久しぶりに手紙を書いた。近況を伝える言葉を、丁寧に選んだ。",
        "夕焼け": "帰り道に見た夕焼けが美しかった。空一面が橙色に染まっていた。",
        "駅前": "駅前には新しい店が増えた。週末は買い物客でにぎわっている。",
        "猫": "近所の猫が塀の上で昼寝をしていた。近づくと、ゆっくり目を開けた。",
        "温泉": "休暇に温泉へ出かけた。湯につかると、疲れがほどけていくようだった。",
        "灯台": "岬の灯台は、夜になると光を放つ。船乗りたちにとって大切な目印だ。",
        "畑": "祖父の畑では、季節ごとに野菜が育つ。収穫の時期には家族で手伝いに行く。",
        "橋": "川にかかる橋を渡ると、向こう岸の町が見えてくる。夕方には多くの人が行き交う。",
        "市場": "朝の市場は活気にあふれている。新鮮な魚や野菜が所狭しと並んでいた。",
        "雪だるま": "子どもたちが雪だるまを作っていた。目には小石、鼻にはにんじんが使われていた。",
    }
    good = good_map[keyword]
    wrong_fact_map = {
        "りんご": "市場で買ったりんごは、思ったより甘かった。りんごは野菜の一種である。",
        "自転車": "朝の自転車通勤は気持ちがいい。自転車はエンジンで動く乗り物である。",
        "図書館": "休みの日は図書館で過ごすことが多い。図書館では本を買うことができる。",
        "雨上がり": "雨上がりの空には、うっすらと虹がかかっていた。虹は夜にだけ見える現象である。",
        "手紙": "久しぶりに手紙を書いた。手紙は電話回線を通じて瞬時に届く。",
        "夕焼け": "帰り道に見た夕焼けが美しかった。夕焼けは朝方にだけ見える現象である。",
        "駅前": "駅前には新しい店が増えた。駅前とは、駅から最も遠い場所のことである。",
        "猫": "近所の猫が塀の上で昼寝をしていた。猫は水中で生活する動物である。",
        "温泉": "休暇に温泉へ出かけた。温泉の湯は、冷蔵庫で冷やして作られる。",
        "灯台": "岬の灯台は、夜になると光を放つ。灯台は地下に埋まって光を出す施設である。",
        "畑": "祖父の畑では、季節ごとに野菜が育つ。畑では魚を養殖して出荷している。",
        "橋": "川にかかる橋を渡ると、向こう岸の町が見えてくる。橋は水面の下を通る通路である。",
        "市場": "朝の市場は活気にあふれている。市場では、商品を無料で配ることが義務付けられている。",
        "雪だるま": "子どもたちが雪だるまを作っていた。雪だるまは夏の暑い日に作るのが一般的である。",
    }
    wrong_fact = wrong_fact_map[keyword]
    wrong_number = good + "三文目も追加しました。これで全部で三文になります。"
    omission = "今日は良い天気だった。散歩に出かけて、気持ちの良い時間を過ごした。"
    return dict(template_id="inst_keyword", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=keyword,
                wrong_token_fact={"りんご": "野菜", "自転車": "エンジン",
                                  "図書館": "買うことができる",
                                  "雨上がり": "夜にだけ", "手紙": "瞬時に届く",
                                  "夕焼け": "朝方にだけ", "駅前": "最も遠い",
                                  "猫": "水中", "温泉": "冷蔵庫",
                                  "灯台": "地下に埋まって", "畑": "魚を養殖",
                                  "橋": "水面の下", "市場": "無料で配る",
                                  "雪だるま": "夏の暑い日"}[keyword],
                wrong_token_number="三文目",
                omission_absent=keyword,
                check={"kind": "contains", "keyword": keyword})


def _inst_length(rng):
    topic = rng.choice(["自己紹介", "趣味の紹介", "好きな季節", "出身地の紹介",
                        "得意なこと", "将来の目標", "好きな食べ物",
                        "休日の過ごし方", "尊敬する人"])
    limit = rng.choice([40, 50, 60])
    good_map = {
        "自己紹介": ["東京に住む会社員です。休日は散歩と読書を楽しんでいます。",
                     "東京在住の会社員です。週末は映画を見て過ごします。"],
        "趣味の紹介": ["趣味は写真です。週末に街を歩いて風景を撮っています。",
                       "趣味は写真撮影です。休日には山へ出かけて景色を撮ります。"],
        "好きな季節": ["好きな季節は秋です。涼しくて、食べ物もおいしい時期です。",
                       "秋が一番好きです。空気が澄んで、紅葉も楽しめます。"],
        "出身地の紹介": ["出身は長野県です。山に囲まれた自然豊かな土地です。",
                         "長野県の出身です。冬は雪が多く、スキーが盛んです。"],
        "得意なこと": ["得意なことは料理です。週末には家族のために腕を振るいます。",
                       "料理が得意です。新しいレシピに挑戦するのが楽しみです。"],
        "将来の目標": ["将来の目標は、自分の店を持つことです。資金をためています。",
                       "いつか自分の店を開くのが目標です。毎日少しずつ準備しています。"],
        "好きな食べ物": ["好きな食べ物は味噌汁です。温かくて、ほっとする味がします。",
                         "味噌汁が好きです。具材を変えて毎日楽しんでいます。"],
        "休日の過ごし方": ["休日は家で映画を見ます。夕方には近所を散歩します。",
                           "休みの日は映画鑑賞が中心です。夜はゆっくり読書をします。"],
        "尊敬する人": ["尊敬する人は祖母です。いつも穏やかで、周囲を気遣う人です。",
                       "祖母を尊敬しています。困っている人を放っておけない性格です。"],
    }
    good = rng.choice(good_map[topic])
    pad = ("また、日常生活の中ではさまざまな出来事があり、それぞれに思い出が"
           "詰まっています。周囲の人々との関わりも大切にしながら、毎日を"
           "過ごしています。")
    wrong_fact_map = {
        "自己紹介": "大阪に住む学生です。休日はサッカーを楽しんでいます。",
        "趣味の紹介": "趣味は料理です。週末に新しいレシピを試しています。",
        "好きな季節": "好きな季節は夏です。海で泳ぐのが楽しみです。",
        "出身地の紹介": "出身は北海道です。冬は雪が多く、寒さが厳しい土地です。",
        "得意なこと": "得意なことは絵を描くことです。週末に教室へ通っています。",
        "将来の目標": "将来の目標は、海外で働くことです。語学を勉強しています。",
        "好きな食べ物": "好きな食べ物は寿司です。新鮮な魚を使ったものが好みです。",
        "休日の過ごし方": "休日は登山に出かけます。山頂からの眺めが楽しみです。",
        "尊敬する人": "尊敬する人は恩師です。厳しくも温かい指導をしてくれました。",
    }
    wrong_fact = wrong_fact_map[topic]
    wrong_number = good + pad  # exceeds limit
    # omission: generic text of comparable length, anchor content missing
    omission = rng.choice([
        "日々の暮らしの中で感じることを、大切にしながら過ごしています。",
        "周囲の人々との関わりを通じて、多くのことを学んでいます。",
        "穏やかな毎日を送りながら、自分のペースで生活しています。",
    ])
    anchor = {"自己紹介": "東京在住の会社員であること",
              "趣味の紹介": "趣味が写真であること",
              "好きな季節": "好きな季節が秋であること",
              "出身地の紹介": "出身が長野県であること",
              "得意なこと": "得意なことが料理であること",
              "将来の目標": "将来の目標が自分の店を持つことであること",
              "好きな食べ物": "好きな食べ物が味噌汁であること",
              "休日の過ごし方": "休日に映画を見ること",
              "尊敬する人": "尊敬する人が祖母であること"}[topic]
    q = f"{topic}を{limit}字以内で書いてください。{anchor}を含めてください。"
    return dict(template_id="inst_length", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=good[:6],
                wrong_token_fact={"自己紹介": "大阪", "趣味の紹介": "料理",
                                  "好きな季節": "夏", "出身地の紹介": "北海道",
                                  "得意なこと": "絵を描く",
                                  "将来の目標": "海外で働く",
                                  "好きな食べ物": "寿司",
                                  "休日の過ごし方": "登山",
                                  "尊敬する人": "恩師"}[topic],
                wrong_token_number="思い出", omission_absent=good[:6],
                check={"kind": "max_len", "limit": limit})


def _inst_json(rng):
    name = rng.choice(NAMES)
    age = rng.randint(20, 65)
    city = rng.choice(CITIES)
    wrong_age = age + rng.choice([-5, 7])
    wrong_city = _pick(rng, CITIES, exclude=(city,))
    q = (f"次の情報をJSON形式で出力してください。名前は{name}、年齢は{age}歳、"
         f"居住地は{city}です。キーは name、age、city としてください。")
    good = ('{"name": "%s", "age": %d, "city": "%s"}' % (name, age, city))
    wrong_fact = ('{"name": "%s", "age": %d, "city": "%s"}' % (name, age, wrong_city))
    wrong_number = ('{"name": "%s", "age": %d, "city": "%s"}' % (name, wrong_age, city))
    omission = ('{"name": "%s", "age": %d}' % (name, age))
    return dict(template_id="inst_json", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=city,
                wrong_token_fact=wrong_city, wrong_token_number=str(wrong_age),
                omission_absent=city,
                check={"kind": "json_keys", "keys": ["name", "age", "city"]})


def _inst_forbidden(rng):
    forbidden = rng.choice(["とても", "すごく", "本当に", "かなり", "非常に"])
    topic = rng.choice(["今日の天気", "好きな食べ物", "休日の過ごし方",
                        "好きな場所", "朝の習慣", "好きな季節",
                        "通勤の様子", "最近の買い物", "週末の予定",
                        "好きな音楽"])
    good_map = {
        "今日の天気": "今日は晴れていて、風も穏やかです。散歩に適した一日です。",
        "好きな食べ物": "好きな食べ物は味噌汁です。温かくて、ほっとする味がします。",
        "休日の過ごし方": "休日は家で映画を見ます。夕方には近所を散歩します。",
        "好きな場所": "好きな場所は近所の公園です。木陰で本を読むのが楽しみです。",
        "朝の習慣": "朝は白湯を飲みます。その後、軽く体を動かしてから出かけます。",
        "好きな季節": "好きな季節は秋です。涼しくて、食べ物もおいしい時期です。",
        "通勤の様子": "通勤は電車を使います。朝の車内は混雑しています。",
        "最近の買い物": "最近、新しい靴を買いました。歩きやすくて気に入っています。",
        "週末の予定": "週末は友人と食事に行きます。久しぶりの再会が楽しみです。",
        "好きな音楽": "好きな音楽はジャズです。夜にゆっくり聴くのが習慣です。",
    }
    good = good_map[topic]
    wrong_fact_map = {
        "今日の天気": "今日は雨が降っていて、風も強いです。外出には傘が必要です。",
        "好きな食べ物": "好きな食べ物は寿司です。新鮮な魚を使ったものが好みです。",
        "休日の過ごし方": "休日は家で読書をします。夕方には近所を散歩します。",
        "好きな場所": "好きな場所は海辺です。波の音を聞きながら過ごすのが楽しみです。",
        "朝の習慣": "朝はコーヒーを飲みます。その後、軽く体を動かしてから出かけます。",
        "好きな季節": "好きな季節は夏です。海で泳ぐのが楽しみです。",
        "通勤の様子": "通勤はバスを使います。朝の車内は混雑しています。",
        "最近の買い物": "最近、新しい鞄を買いました。軽くて気に入っています。",
        "週末の予定": "週末は友人と旅行に行きます。久しぶりの再会が楽しみです。",
        "好きな音楽": "好きな音楽はクラシックです。夜にゆっくり聴くのが習慣です。",
    }
    wrong_fact = wrong_fact_map[topic]
    wrong_number = good + f"この文章は全部で{len(good) + 30}字あります。"
    # omission: two sentences of comparable length that use the forbidden
    # word and miss the anchor content
    omission = rng.choice([
        f"今日は{forbidden}良い一日でした。明日も穏やかな日になるといいです。",
        f"最近は{forbidden}充実した毎日を送っています。周囲の人々にも恵まれています。",
        f"このところ{forbidden}忙しい日々が続いています。休日はゆっくり休みたいです。",
    ])
    anchor = {"今日の天気": "晴れていること", "好きな食べ物": "味噌汁であること",
              "休日の過ごし方": "映画を見ること", "好きな場所": "公園であること",
              "朝の習慣": "白湯を飲むこと", "好きな季節": "秋であること",
              "通勤の様子": "電車を使うこと", "最近の買い物": "靴を買ったこと",
              "週末の予定": "食事に行くこと",
              "好きな音楽": "ジャズであること"}[topic]
    q = (f"「{forbidden}」という言葉を使わずに、{topic}について2文で書いてください。"
         f"{anchor}を含めてください。")
    return dict(template_id="inst_forbidden", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=good[:5],
                wrong_token_fact={"今日の天気": "雨", "好きな食べ物": "寿司",
                                  "休日の過ごし方": "読書", "好きな場所": "海辺",
                                  "朝の習慣": "コーヒー", "好きな季節": "夏",
                                  "通勤の様子": "バス", "最近の買い物": "鞄",
                                  "週末の予定": "旅行",
                                  "好きな音楽": "クラシック"}[topic],
                wrong_token_number=f"{len(good) + 30}字",
                omission_absent=good[:5],
                check={"kind": "forbidden", "word": forbidden})


def _inst_sentences(rng):
    topic = rng.choice(["春の訪れ", "海の思い出", "新しい仕事", "冬の朝",
                        "図書館の午後", "山登り", "秋の夕暮れ",
                        "雨の日の散歩", "朝の市場", "星空の夜"])
    n = rng.choice([2, 3])
    sents_map = {
        "春の訪れ": ["桜のつぼみが膨らみ始めた。", "風はまだ冷たいが、日差しは柔らかい。",
                     "公園では子どもたちが遊んでいる。"],
        "海の思い出": ["夏休みに海へ行った。", "波の音が心地よかった。",
                       "夕日が海面を赤く染めていた。"],
        "新しい仕事": ["来月から新しい仕事が始まる。", "準備を少しずつ進めている。",
                       "期待と緊張が入り混じっている。"],
        "冬の朝": ["冬の朝は空気が澄んでいる。", "吐く息が白く見える。",
                   "温かい飲み物が身にしみる。"],
        "図書館の午後": ["図書館の午後は静かだ。", "窓際の席で本を読んだ。",
                         "時折、ページをめくる音が聞こえた。"],
        "山登り": ["週末に山登りへ出かけた。", "山頂からの眺めは素晴らしかった。",
                   "下山後は温泉で疲れを癒した。"],
        "秋の夕暮れ": ["秋の夕暮れは静かだ。", "空が橙色から紫色へ変わっていく。",
                       "帰り道の風が少し冷たかった。"],
        "雨の日の散歩": ["雨の日に傘を差して散歩した。", "濡れた路面に街灯が映っていた。",
                         "雨音を聞きながら歩くのは悪くない。"],
        "朝の市場": ["朝の市場は活気にあふれている。", "新鮮な野菜が所狭しと並んでいた。",
                     "店主の元気な声が響いていた。"],
        "星空の夜": ["今夜は星がよく見える。", "天の川が空を横切っていた。",
                     "寒さも忘れて見上げ続けた。"],
    }
    sents = sents_map[topic]
    good = "".join(sents[:n])
    wrong_fact = (good.replace("桜", "梅").replace("海", "山")
                  .replace("仕事", "学校").replace("冬", "夏")
                  .replace("図書館", "映画館").replace("山登り", "川遊び")
                  .replace("山頂", "川辺").replace("下山", "帰宅")
                  .replace("秋", "春").replace("雨", "雪")
                  .replace("市場", "港").replace("星", "月"))
    wrong_number = "".join(sents[:n]) + "追加の一文です。"
    # omission: a single long sentence (sentence-count flaw preserved,
    # total length comparable to the good answer)
    omission = (sents[0].rstrip("。") + "、その光景は今も心に残っていて、"
                "思い出すたびに穏やかな気持ちになる。")
    anchor = {"春の訪れ": "桜", "海の思い出": "海", "新しい仕事": "仕事",
              "冬の朝": "冬", "図書館の午後": "図書館", "山登り": "山登り",
              "秋の夕暮れ": "秋", "雨の日の散歩": "雨", "朝の市場": "市場",
              "星空の夜": "星"}[topic]
    q = f"「{topic}」について、「{anchor}」に触れながらちょうど{n}文で書いてください。"
    return dict(template_id="inst_sentences", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=sents[n - 1][:5],
                wrong_token_fact={"春の訪れ": "梅", "海の思い出": "山",
                                  "新しい仕事": "学校", "冬の朝": "夏",
                                  "図書館の午後": "映画館",
                                  "山登り": "川遊び", "秋の夕暮れ": "春",
                                  "雨の日の散歩": "雪", "朝の市場": "港",
                                  "星空の夜": "月"}[topic],
                wrong_token_number="追加の一文",
                omission_absent=sents[n - 1][:5],
                check={"kind": "sentence_count", "n": n})


INSTRUCTION_TEMPLATES = [_inst_bullets, _inst_keyword, _inst_length,
                         _inst_json, _inst_forbidden, _inst_sentences]

TASK_TEMPLATES = {
    "fact_qa": FACT_QA_TEMPLATES,
    "numeric": NUMERIC_TEMPLATES,
    "summary": SUMMARY_TEMPLATES,
    "instruction": INSTRUCTION_TEMPLATES,
}
