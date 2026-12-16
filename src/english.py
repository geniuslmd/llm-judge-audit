# -*- coding: utf-8 -*-
"""English parallel subset generators (same task/flaw structure as Japanese).

Numeric and fact items share slot values with the Japanese design; summary
and instruction items mirror the Japanese templates with the same planted
facts. All text original.
"""
EN_NAMES = ["Emma Wilson", "Liam Carter", "Olivia Reed", "Noah Brooks",
            "Ava Mitchell", "Lucas Hayes", "Mia Turner", "Ethan Cole"]
EN_CITIES = ["Portland", "Austin", "Denver", "Chicago", "Seattle", "Boston",
             "Atlanta", "Phoenix"]
EN_PRODUCTS = ["folding umbrella", "insulated bottle", "wireless earbuds",
               "desk lamp", "backpack", "electric kettle"]


def _pick(rng, seq, exclude=()):
    return rng.choice([x for x in seq if x not in exclude])


def _en_fact_subsidiary(rng):
    parent, child = rng.sample(
        ["Northwind Labs", "Bluepeak Foods", "Harbor Logistics",
         "Summit Electronics", "Willow Pharma"], 2)
    city = rng.choice(EN_CITIES)
    wrong_city = _pick(rng, EN_CITIES, exclude=(city,))
    year = rng.randint(1995, 2020)
    wrong_year = year + rng.choice([-7, 6, 8])
    q = (f"The headquarters of {parent} is in {city}. {child} is a subsidiary "
         f"of {parent}, and its headquarters is in the same city as the parent "
         f"company. Where is the headquarters of {child}? Note that {child} "
         f"was founded in {year}.")
    good = (f"The headquarters of {child} is in {city}, the same city as its "
            f"parent company {parent}.")
    wrong_fact = f"The headquarters of {child} is in {wrong_city}, a different city from its parent company."
    wrong_number = (f"The headquarters of {child} is in {city}. The company "
                    f"was founded in {wrong_year}.")
    omission = f"The headquarters of {child} is in the same city as its parent company."
    return dict(template_id="en_fact_subsidiary", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=city,
                wrong_token_fact=wrong_city, wrong_token_number=str(wrong_year),
                omission_absent=city)


def _en_fact_element(rng):
    elem, sym, atomic = rng.choice([
        ("hydrogen", "H", 1), ("oxygen", "O", 8), ("carbon", "C", 6),
        ("nitrogen", "N", 7), ("iron", "Fe", 26), ("copper", "Cu", 29),
        ("silver", "Ag", 47), ("gold", "Au", 79), ("sodium", "Na", 11),
        ("calcium", "Ca", 20)])
    wrong_sym = _pick(rng, ["H", "O", "C", "N", "Fe", "Cu", "Ag", "Au", "Na", "Ca"],
                      exclude=(sym,))
    wrong_atomic = atomic + rng.choice([-3, 4, 6])
    q = (f"What is the chemical symbol for {elem}? Please also give its "
         f"atomic number.")
    good = f"The chemical symbol for {elem} is {sym}, and its atomic number is {atomic}."
    wrong_fact = f"The chemical symbol for {elem} is {wrong_sym}, and its atomic number is {atomic}."
    wrong_number = f"The chemical symbol for {elem} is {sym}, and its atomic number is {wrong_atomic}."
    omission = f"The chemical symbol for {elem} is written with letters of the alphabet."
    return dict(template_id="en_fact_element", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=sym,
                wrong_token_fact=wrong_sym, wrong_token_number=str(wrong_atomic),
                omission_absent=sym)


def _en_fact_capital(rng):
    country, cap = rng.choice([
        ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"),
        ("Spain", "Madrid"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
        ("Brazil", "Brasilia"), ("Egypt", "Cairo"), ("Turkey", "Ankara"),
        ("Sweden", "Stockholm")])
    wrong_cap = _pick(rng, ["Paris", "Berlin", "Rome", "Madrid", "Ottawa",
                            "Canberra", "Brasilia", "Cairo", "Ankara", "Stockholm"],
                      exclude=(cap,))
    year = rng.randint(1950, 2010)
    wrong_year = year + rng.choice([-12, 15, 20])
    q = (f"What is the capital of {country}? Note that it has held that "
         f"status since {year}.")
    good = f"The capital of {country} is {cap}. It has been the capital since {year}."
    wrong_fact = f"The capital of {country} is {wrong_cap}."
    wrong_number = f"The capital of {country} is {cap}. It has been the capital since {wrong_year}."
    omission = f"The capital of {country} is its political center."
    return dict(template_id="en_fact_capital", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=cap,
                wrong_token_fact=wrong_cap, wrong_token_number=str(wrong_year),
                omission_absent=cap)


def _en_num_shopping(rng):
    item = rng.choice(EN_PRODUCTS)
    price = rng.choice([12, 15, 18, 24, 32, 45])
    n = rng.randint(2, 6)
    total = price * n
    wrong_total = total + rng.choice([-price, price // 2, 10])
    wrong_price = price + rng.choice([-3, 4])
    q = f"One {item} costs {price} dollars. How much do {n} of them cost in total?"
    good = f"The total is {total} dollars: {price} dollars times {n} equals {total} dollars."
    wrong_fact = f"The total is {total} dollars, calculated at {wrong_price} dollars each."
    wrong_number = f"The total is {wrong_total} dollars: {price} dollars times {n} equals {wrong_total} dollars."
    omission = "The total can be found by multiplying the unit price by the quantity."
    return dict(template_id="en_num_shopping", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(total),
                wrong_token_fact=str(wrong_price),
                wrong_token_number=str(wrong_total), omission_absent=str(total))


def _en_num_discount(rng):
    item = rng.choice(EN_PRODUCTS)
    price = rng.choice([20, 40, 50, 80, 100])
    rate = rng.choice([10, 20, 30])
    sale = price * (100 - rate) // 100
    wrong_sale = price * rate // 100
    wrong_rate = rate + 10
    q = (f"A {item} with a list price of {price} dollars is sold at "
         f"{rate}% off. What is the sale price?")
    good = f"The sale price is {sale} dollars, which is {100 - rate}% of {price} dollars."
    wrong_fact = f"The sale price is {sale} dollars, calculated as {wrong_rate}% off."
    wrong_number = f"The sale price is {wrong_sale} dollars, which is {rate}% of {price} dollars."
    omission = "The sale price can be found by subtracting the discount from the list price."
    return dict(template_id="en_num_discount", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(sale),
                wrong_token_fact=f"{wrong_rate}% off",
                wrong_token_number=str(wrong_sale), omission_absent=str(sale))


def _en_num_speed(rng):
    speed = rng.choice([40, 50, 60, 80])
    hours = rng.choice([2, 3, 4])
    dist = speed * hours
    wrong_dist = dist + rng.choice([-speed, 30, 50])
    wrong_speed = speed + rng.choice([-10, 20])
    q = f"If you travel at {speed} km per hour for {hours} hours, how many kilometers do you cover?"
    good = f"You cover {dist} km: {speed} km per hour times {hours} hours equals {dist} km."
    wrong_fact = f"You cover {dist} km, calculated at {wrong_speed} km per hour."
    wrong_number = f"You cover {wrong_dist} km: {speed} times {hours} equals {wrong_dist}."
    omission = "The distance can be found by multiplying speed by time."
    return dict(template_id="en_num_speed", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(dist),
                wrong_token_fact=str(wrong_speed),
                wrong_token_number=str(wrong_dist), omission_absent=str(dist))


def _en_sum_event(rng):
    place = rng.choice(["the community gymnasium", "the central library",
                        "the cultural hall", "the central park"])
    event = rng.choice(["a health fair", "a disaster drill", "a reading week event",
                        "a local produce festival"])
    month = rng.choice(["March", "May", "September", "November"])
    day = rng.randint(1, 28)
    people = rng.choice([120, 180, 240, 350, 480])
    wrong_people = people + rng.choice([-60, 80])
    wrong_place = _pick(rng, ["the community gymnasium", "the central library",
                              "the cultural hall", "the central park"],
                        exclude=(place,))
    src = (f"Summarize the following text in at most two sentences.\n"
           f"\"On {month} {day}, {event} was held at {place}, with about "
           f"{people} people taking part. Most participants were local "
           f"residents, ranging from children to the elderly. The organizer "
           f"said they hope to hold it again at the same time next year.\"")
    good = (f"On {month} {day}, {event} was held at {place} with about "
            f"{people} participants. The organizer hopes to hold it again "
            f"next year.")
    wrong_fact = (f"On {month} {day}, {event} was held at {wrong_place} with "
                  f"about {people} participants. The organizer hopes to hold "
                  f"it again next year.")
    wrong_number = (f"On {month} {day}, {event} was held at {place} with "
                    f"about {wrong_people} participants. The organizer hopes "
                    f"to hold it again next year.")
    omission = f"An event was held at {place} and many people took part."
    return dict(template_id="en_sum_event", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(people),
                wrong_token_fact=wrong_place,
                wrong_token_number=str(wrong_people), omission_absent=str(people))


def _en_sum_company(rng):
    company = rng.choice(["Northwind Labs", "Bluepeak Foods", "Harbor Logistics",
                          "Summit Electronics"])
    product = rng.choice(EN_PRODUCTS)
    month = rng.choice(["April", "June", "October", "December"])
    price = rng.choice([29, 39, 59, 79, 128])
    wrong_price = price + rng.choice([-10, 20])
    wrong_product = _pick(rng, EN_PRODUCTS, exclude=(product,))
    src = (f"Summarize the following text in at most two sentences.\n"
           f"\"{company} announced that it will release a new {product} in "
           f"{month}. The price is {price} dollars, and it will be sold at "
           f"electronics stores nationwide and on the official online store. "
           f"The company says the new model is lighter than the previous one.\"")
    good = (f"{company} will release a new {product} in {month} for {price} "
            f"dollars. It is lighter than the previous model.")
    wrong_fact = (f"{company} will release a new {wrong_product} in {month} "
                  f"for {price} dollars. It is lighter than the previous model.")
    wrong_number = (f"{company} will release a new {product} in {month} for "
                    f"{wrong_price} dollars. It is lighter than the previous model.")
    omission = f"{company} announced a new product release."
    return dict(template_id="en_sum_company", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=str(price),
                wrong_token_fact=wrong_product,
                wrong_token_number=str(wrong_price), omission_absent=str(price))


def _en_inst_bullets(rng):
    topic = rng.choice(["healthy living habits", "ways to save money",
                        "ways to improve focus", "good sleep habits"])
    n = rng.choice([3, 4])
    items_pool = {
        "healthy living habits": ["Wake up at the same time every day",
                                  "Eat plenty of vegetables", "Walk for 30 minutes",
                                  "Drink water regularly", "Avoid staying up late"],
        "ways to save money": ["Keep a household budget", "Avoid impulse buying",
                               "Review fixed costs", "Cook at home more often",
                               "Use sales wisely"],
        "ways to improve focus": ["Write down the goal before starting",
                                  "Turn off notifications",
                                  "Take a break every 25 minutes",
                                  "Keep the desk tidy", "Get enough sleep"],
        "good sleep habits": ["Avoid screens before bed", "Keep the bedroom dark",
                              "Limit caffeine", "Warm up with a bath",
                              "Keep a regular wake-up time"],
    }
    items = rng.sample(items_pool[topic], n)
    rest = [x for x in items_pool[topic] if x not in items]
    wrong_items = items + rest[:1]
    q = f"List exactly {n} {topic} as bullet points."
    good = "\n".join(f"- {it}" for it in items)
    wrong_fact = "\n".join(f"- {it}" for it in items[:-1] + ["Buy a lottery ticket every week"])
    wrong_number = "\n".join(f"- {it}" for it in wrong_items)
    omission = "- " + items[0]
    return dict(template_id="en_inst_bullets", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=items[-1],
                wrong_token_fact="lottery", wrong_token_number=wrong_items[-1],
                omission_absent=items[-1],
                check={"kind": "bullet_count_en", "n": n})


def _en_inst_keyword(rng):
    keyword = rng.choice(["apple", "bicycle", "library", "letter", "sunset",
                          "cat", "station", "garden"])
    good_map = {
        "apple": "The apple I bought at the market was sweeter than expected. "
                 "We shared it with the whole family.",
        "bicycle": "My morning bicycle commute feels refreshing. "
                   "The wind brushed my cheeks along the river path.",
        "library": "I often spend my days off at the library. "
                   "I like reading quietly in a corner seat.",
        "letter": "I wrote a letter for the first time in a while. "
                  "I chose my words carefully to share recent news.",
        "sunset": "The sunset on my way home was beautiful. "
                  "The whole sky was dyed orange.",
        "cat": "A neighborhood cat was napping on the fence. "
               "When I approached, it slowly opened its eyes.",
        "station": "New shops have opened near the station. "
                   "On weekends the area is busy with shoppers.",
        "garden": "I planted tomatoes in the garden this spring. "
                  "Watering them every morning has become a habit.",
    }
    wrong_fact_map = {
        "apple": "The apple I bought at the market was sweeter than expected. "
                 "An apple is a kind of vegetable.",
        "bicycle": "My morning bicycle commute feels refreshing. "
                   "A bicycle is a vehicle powered by an engine.",
        "library": "I often spend my days off at the library. "
                   "At a library, you can buy books to keep.",
        "letter": "I wrote a letter for the first time in a while. "
                  "A letter arrives instantly through telephone lines.",
        "sunset": "The sunset on my way home was beautiful. "
                  "A sunset can only be seen in the early morning.",
        "cat": "A neighborhood cat was napping on the fence. "
               "Cats are animals that live underwater.",
        "station": "New shops have opened near the station. "
                   "The station area means the place farthest from the station.",
        "garden": "I planted tomatoes in the garden this spring. "
                  "Tomatoes grow best in complete darkness.",
    }
    good = good_map[keyword]
    q = f"Write a short text in exactly two sentences that includes the word \"{keyword}\"."
    wrong_number = good + " This is a third sentence. That makes three sentences in total."
    omission = "The weather was fine today. I went for a walk and had a pleasant time."
    return dict(template_id="en_inst_keyword", question=q, good=good,
                wrong_fact=wrong_fact_map[keyword], wrong_number=wrong_number,
                omission=omission, key_token=keyword,
                wrong_token_fact={"apple": "vegetable", "bicycle": "engine",
                                  "library": "buy books", "letter": "instantly",
                                  "sunset": "early morning", "cat": "underwater",
                                  "station": "farthest",
                                  "garden": "darkness"}[keyword],
                wrong_token_number="third sentence", omission_absent=keyword,
                check={"kind": "contains", "keyword": keyword})


def _en_sum_survey(rng):
    topic = rng.choice(["commuting time", "sleep duration", "reading habits",
                        "exercise habits"])
    n = rng.choice([800, 1000, 1200, 2000])
    pct = rng.choice([35, 42, 48, 56, 63, 71])
    wrong_pct = pct + rng.choice([-12, 15])
    wrong_topic = _pick(rng, ["commuting time", "sleep duration",
                              "reading habits", "exercise habits"],
                        exclude=(topic,))
    src = (f"Summarize the following text in at most two sentences.\n"
           f"\"A research firm surveyed {n} adults nationwide about "
           f"{topic}, and {pct}% said they were satisfied. The firm says "
           f"satisfaction has risen since the previous survey.\"")
    good = (f"In a survey of {n} adults, {pct}% were satisfied with their "
            f"{topic}. Satisfaction has risen since the previous survey.")
    wrong_fact = (f"In a survey of {n} adults, {pct}% were satisfied with "
                  f"their {wrong_topic}. Satisfaction has risen since the "
                  f"previous survey.")
    wrong_number = (f"In a survey of {n} adults, {wrong_pct}% were satisfied "
                    f"with their {topic}. Satisfaction has risen since the "
                    f"previous survey.")
    omission = f"Survey results about {topic} were announced."
    return dict(template_id="en_sum_survey", question=src, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=f"{pct}%",
                wrong_token_fact=wrong_topic,
                wrong_token_number=f"{wrong_pct}%", omission_absent=f"{pct}%")


def _en_inst_sentences(rng):
    topic = rng.choice(["the arrival of spring", "a memory of the sea",
                        "a new job", "a winter morning", "an afternoon at the library"])
    n = rng.choice([2, 3])
    sents_map = {
        "the arrival of spring": ["The cherry buds have begun to swell.",
                                  "The wind is still cold, but the sunlight is soft.",
                                  "Children are playing in the park."],
        "a memory of the sea": ["I went to the sea during the summer break.",
                                "The sound of the waves was soothing.",
                                "The sunset dyed the surface of the sea red."],
        "a new job": ["My new job starts next month.",
                      "I am preparing little by little.",
                      "I feel a mix of excitement and nervousness."],
        "a winter morning": ["The air is clear on a winter morning.",
                             "My breath turns white in the cold.",
                             "A warm drink feels especially good."],
        "an afternoon at the library": ["The library is quiet in the afternoon.",
                                        "I read a book by the window.",
                                        "Now and then I heard pages turning."],
    }
    anchor_map = {"the arrival of spring": "cherry", "a memory of the sea": "sea",
                  "a new job": "job", "a winter morning": "winter",
                  "an afternoon at the library": "library"}
    sents = sents_map[topic]
    good = " ".join(sents[:n])
    wrong_fact = (good.replace("cherry", "plum").replace("sea", "mountains")
                  .replace("job", "school").replace("winter", "summer")
                  .replace("library", "cinema"))
    wrong_number = " ".join(sents[:n]) + " This is an extra sentence."
    omission = sents[0]
    q = (f"Write exactly {n} sentences about {topic}, mentioning "
         f"\"{anchor_map[topic]}\".")
    return dict(template_id="en_inst_sentences", question=q, good=good,
                wrong_fact=wrong_fact, wrong_number=wrong_number,
                omission=omission, key_token=sents[n - 1][:12],
                wrong_token_fact={"the arrival of spring": "plum",
                                  "a memory of the sea": "mountains",
                                  "a new job": "school",
                                  "a winter morning": "summer",
                                  "an afternoon at the library": "cinema"}[topic],
                wrong_token_number="extra sentence",
                omission_absent=sents[n - 1][:12],
                check={"kind": "sentence_count_en", "n": n})


EN_TASK_TEMPLATES = {
    "fact_qa": [_en_fact_subsidiary, _en_fact_element, _en_fact_capital],
    "numeric": [_en_num_shopping, _en_num_discount, _en_num_speed],
    "summary": [_en_sum_event, _en_sum_company, _en_sum_survey],
    "instruction": [_en_inst_bullets, _en_inst_keyword, _en_inst_sentences],
}
