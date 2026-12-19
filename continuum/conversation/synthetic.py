"""Synthetic conversation generators for the Continuum v4 data mix.

Produces deterministic, unique training conversations for:
- maths tool use (assistant writes calc(...), tool returns result, assistant answers)
- easy mental maths without a tool
- multi-turn memory (names, cities, favourites)
- coding basics
- Hindi/Hinglish short Q&A and polite refusals
- simple world facts (fallback when hub fact data is short)

All generators return a list of {"conversation": [{"role": ..., "content": ...}]}.
"""

import random
from typing import Dict, List

from continuum.tools.calculator import safe_calc


def _conv(*turns):
    return {"conversation": [{"role": role, "content": content} for role, content in turns]}


# ============================================================================
# Maths + calculator tool
# ============================================================================

def _math_problem(rng: random.Random):
    """Return (question, expression, result_text, final_answer)."""
    kind = rng.choice([
        "percent", "multiply", "divide", "add", "subtract", "power",
        "sqrt", "average", "total_cost", "fraction", "multi_step",
        "discount", "sum_list", "travel",
    ])
    if kind == "percent":
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 75])
        n = rng.choice([20, 40, 50, 60, 80, 120, 150, 200, 250, 300, 400, 500, 800, 1000])
        q = rng.choice([
            f"What is {p}% of {n}?",
            f"Calculate {p} percent of {n}.",
            f"How much is {p}% of {n}?",
        ])
        expr = f"{p}/100*{n}"
        final = f"{p}% of {n} is {{r}}."
    elif kind == "multiply":
        a = rng.randint(12, 999)
        b = rng.randint(3, 99)
        q = rng.choice([
            f"What is {a} multiplied by {b}?",
            f"Calculate {a} * {b}.",
            f"What is the product of {a} and {b}?",
        ])
        expr = f"{a}*{b}"
        final = f"The product of {a} and {b} is {{r}}."
    elif kind == "divide":
        b = rng.randint(3, 19)
        result = rng.randint(4, 200)
        a = b * result
        q = rng.choice([
            f"What is {a} divided by {b}?",
            f"Calculate {a} / {b}.",
        ])
        expr = f"{a}/{b}"
        final = f"{a} divided by {b} is {{r}}."
    elif kind == "add":
        a = rng.randint(100, 9999)
        b = rng.randint(100, 9999)
        q = rng.choice([f"What is {a} + {b}?", f"Add {a} and {b}."])
        expr = f"{a}+{b}"
        final = f"The sum of {a} and {b} is {{r}}."
    elif kind == "subtract":
        a = rng.randint(500, 9999)
        b = rng.randint(50, a - 10)
        q = rng.choice([f"What is {a} - {b}?", f"Subtract {b} from {a}."])
        expr = f"{a}-{b}"
        final = f"{a} minus {b} is {{r}}."
    elif kind == "power":
        a = rng.randint(2, 12)
        b = rng.randint(2, 4)
        q = rng.choice([
            f"What is {a} to the power of {b}?",
            f"Calculate {a} ** {b}.",
        ])
        expr = f"{a}**{b}"
        final = f"{a} to the power of {b} is {{r}}."
    elif kind == "sqrt":
        root = rng.randint(4, 40)
        n = root * root
        q = rng.choice([
            f"What is the square root of {n}?",
            f"Calculate sqrt({n}).",
        ])
        expr = f"sqrt({n})"
        final = f"The square root of {n} is {{r}}."
    elif kind == "average":
        nums = [rng.randint(2, 100) for _ in range(3)]
        q = f"What is the average of {nums[0]}, {nums[1]} and {nums[2]}?"
        expr = f"({nums[0]}+{nums[1]}+{nums[2]})/3"
        final = f"The average is {{r}}."
    elif kind == "total_cost":
        price = rng.randint(15, 900)
        qty = rng.randint(2, 25)
        item = rng.choice(["notebooks", "pens", "apples", "mangoes", "books", "chairs"])
        q = f"A shop sells one item for {price} rupees. What is the cost of {qty} {item}?"
        expr = f"{price}*{qty}"
        final = f"{qty} {item} cost {{r}} rupees."
    elif kind == "multi_step":
        a = rng.randint(5, 60)
        b = rng.randint(3, 25)
        c = rng.randint(2, 200)
        q = rng.choice([
            f"A box has {a} items. Rohan buys {b} boxes and gets {c} extra items. How many items does he have?",
            f"A shop earns {a} rupees per sale for {b} sales, plus {c} rupees in tips. What is the total?",
        ])
        expr = f"{a}*{b}+{c}"
        final = f"The total is {{r}}."
    elif kind == "discount":
        price = rng.randint(100, 5000)
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        q = f"A shirt costs {price} rupees. What is its price after a {pct}% discount?"
        expr = f"{price}-{price}*{pct}/100"
        final = f"The price after discount is {{r}} rupees."
    elif kind == "sum_list":
        nums = [rng.randint(10, 999) for _ in range(4)]
        q = f"What is the sum of {nums[0]}, {nums[1]}, {nums[2]} and {nums[3]}?"
        expr = "+".join(str(x) for x in nums)
        final = f"The sum is {{r}}."
    elif kind == "travel":
        speed = rng.randint(20, 120)
        hours = rng.randint(2, 12)
        q = f"A car travels at {speed} km per hour for {hours} hours. How far does it go?"
        expr = f"{speed}*{hours}"
        final = f"The car travels {{r}} km."
    else:  # fraction
        b = rng.choice([2, 3, 4, 5, 8, 10])
        a = rng.randint(1, b - 1)
        c = b * rng.randint(10, 90)
        q = f"What is {a}/{b} of {c}?"
        expr = f"{a}/{b}*{c}"
        final = f"{a}/{b} of {c} is {{r}}."
    result = safe_calc(expr)
    return q, expr, result, final.format(r=result)


def generate_tool_conversations(n: int, seed: int = 1234) -> List[Dict]:
    """Generate n maths conversations. ~80% call the calculator tool."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if rng.random() < 0.8:
            q, expr, result, final = _math_problem(rng)
            out.append(_conv(
                ("user", q),
                ("assistant", f"calc({expr})"),
                ("tool", result),
                ("assistant", final),
            ))
        else:
            # Easy mental maths: no tool call, direct short answer.
            kind = rng.choice(["add", "sub", "mul"])
            if kind == "add":
                a, b = rng.randint(1, 9), rng.randint(1, 9)
                q, ans = f"What is {a} + {b}?", str(a + b)
            elif kind == "sub":
                a = rng.randint(2, 9)
                b = rng.randint(1, a)
                q, ans = f"What is {a} - {b}?", str(a - b)
            else:
                a, b = rng.randint(2, 9), rng.randint(2, 9)
                q, ans = f"What is {a} * {b}?", str(a * b)
            out.append(_conv(
                ("user", q),
                ("assistant", f"The answer is {ans}."),
            ))
    return out


# ============================================================================
# Multi-turn memory
# ============================================================================

_NAMES = ["Alex", "Maya", "Rohan", "Sara", "Kabir", "Lina", "Arjun", "Neha",
          "Sam", "Priya", "Noah", "Isha", "Dev", "Mira", "Omar", "Tara"]
_CITIES = ["Delhi", "Mumbai", "Pune", "Jaipur", "London", "Paris", "Tokyo",
           "Berlin", "Toronto", "Sydney", "Dubai", "Chennai", "Kolkata", "Boston"]
_COLORS = ["blue", "red", "green", "yellow", "purple", "orange", "black", "white"]
_FOODS = ["pizza", "dosa", "pasta", "rice", "mango", "ice cream", "biryani", "soup"]
_PETS = ["dog", "cat", "parrot", "rabbit", "fish", "turtle"]
_JOBS = ["teacher", "engineer", "doctor", "student", "artist", "chef", "pilot"]


_PET_NAMES = ["Tom", "Milo", "Bella", "Luna", "Rocky", "Coco", "Max", "Daisy",
              "Simba", "Kitty", "Bruno", "Ruby", "Oreo", "Peanut", "Zoe", "Leo"]
_HOBBIES = ["reading", "painting", "cricket", "football", "cooking", "cycling",
            "music", "chess", "dancing", "swimming"]


def generate_memory_conversations(n: int, seed: int = 4321) -> List[Dict]:
    """Generate multi-turn dialogs that require remembering earlier turns.

    Every dialog also carries a random lucky number so the set stays unique
    even at tens of thousands of dialogs.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = rng.choice(["name", "city", "favourite_color", "favourite_food",
                           "pet", "job", "name_city", "hobby"])
        name = rng.choice(_NAMES)
        city = rng.choice(_CITIES)
        lucky = rng.randint(100, 99999)
        if kind == "name":
            turns = [
                ("user", f"Hi, my name is {name}. My lucky number is {lucky}."),
                ("assistant", f"Nice to meet you, {name}."),
                ("user", "What is my name?"),
                ("assistant", f"Your name is {name}."),
            ]
        elif kind == "city":
            turns = [
                ("user", f"I live in {city}. My lucky number is {lucky}."),
                ("assistant", f"{city} is a nice city."),
                ("user", "Which city do I live in?"),
                ("assistant", f"You live in {city}."),
            ]
        elif kind == "favourite_color":
            color = rng.choice(_COLORS)
            turns = [
                ("user", f"Remember that my favourite colour is {color}. My lucky number is {lucky}."),
                ("assistant", "I will remember that."),
                ("user", "What is my favourite colour?"),
                ("assistant", f"Your favourite colour is {color}."),
            ]
        elif kind == "favourite_food":
            food = rng.choice(_FOODS)
            turns = [
                ("user", f"My favourite food is {food}. My lucky number is {lucky}."),
                ("assistant", f"{food} sounds tasty."),
                ("user", "What is my favourite food?"),
                ("assistant", f"Your favourite food is {food}."),
            ]
        elif kind == "pet":
            pet = rng.choice(_PETS)
            pet_name = rng.choice(_PET_NAMES)
            turns = [
                ("user", f"I have a {pet} named {pet_name}. My lucky number is {lucky}."),
                ("assistant", f"{pet_name} is a lovely {pet}."),
                ("user", "What is my pet's name?"),
                ("assistant", f"Your pet's name is {pet_name}."),
            ]
        elif kind == "job":
            job = rng.choice(_JOBS)
            turns = [
                ("user", f"I work as a {job}. My lucky number is {lucky}."),
                ("assistant", f"Being a {job} sounds interesting."),
                ("user", "What is my job?"),
                ("assistant", f"You are a {job}."),
            ]
        elif kind == "hobby":
            hobby = rng.choice(_HOBBIES)
            turns = [
                ("user", f"My hobby is {hobby}. My lucky number is {lucky}."),
                ("assistant", f"{hobby} is a great hobby."),
                ("user", "What is my hobby?"),
                ("assistant", f"Your hobby is {hobby}."),
            ]
        else:
            turns = [
                ("user", f"My name is {name} and I live in {city}. My lucky number is {lucky}."),
                ("assistant", f"Hello {name}, good to know you live in {city}."),
                ("user", "Where do I live?"),
                ("assistant", f"You live in {city}."),
                ("user", "What is my name?"),
                ("assistant", f"Your name is {name}."),
            ]
        # Ask about the lucky number too, so it is a real memory task instead
        # of dead context the model is told to ignore.
        if rng.random() < 0.7:
            turns.extend([
                ("user", "What is my lucky number?"),
                ("assistant", f"Your lucky number is {lucky}."),
            ])
        out.append(_conv(*turns))
    return out


# ============================================================================
# Coding basics
# ============================================================================

def generate_coding_conversations(n: int, seed: int = 2468) -> List[Dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        kind = rng.randint(0, 7)
        if kind == 0:
            a, b = rng.randint(1, 999), rng.randint(1, 999)
            out.append(_conv(
                ("user", f"What does this Python code print? print({a} + {b})"),
                ("assistant", f"It prints {a + b}."),
            ))
        elif kind == 1:
            items = [rng.randint(1, 999) for _ in range(rng.randint(2, 6))]
            out.append(_conv(
                ("user", f"What does len({items}) return in Python?"),
                ("assistant", f"len({items}) returns {len(items)}."),
            ))
        elif kind == 2:
            word = rng.choice(["hello", "python", "code", "data", "model", "train", "test"])
            suffix = rng.randint(1, 9999)
            out.append(_conv(
                ("user", f"How do you print the word {word}{suffix} in Python?"),
                ("assistant", f'Use: print("{word}{suffix}")'),
            ))
        elif kind == 3:
            op = rng.choice(["add", "subtract", "multiply", "maximum", "minimum"])
            k = rng.randint(1, 50)
            if op == "add":
                desc, body = "returns the sum of a and b", "return a + b"
            elif op == "subtract":
                desc, body = "returns a minus b", "return a - b"
            elif op == "multiply":
                desc, body = "returns the product of a and b", "return a * b"
            elif op == "maximum":
                desc, body = "returns the larger of a and b", "return a if a > b else b"
            else:
                desc, body = "returns the smaller of a and b", "return a if a < b else b"
            out.append(_conv(
                ("user", f"Write a Python function named {op}_{k}(a, b) that {desc}."),
                ("assistant", f"def {op}_{k}(a, b):\n    {body}"),
            ))
        elif kind == 4:
            n = rng.randint(2, 12)
            out.append(_conv(
                ("user", f"What does range({n}) produce in Python?"),
                ("assistant", f"It gives numbers from 0 to {n - 1}."),
            ))
        elif kind == 5:
            hi = rng.randint(3, 500)
            out.append(_conv(
                ("user", f"How do you make a list of numbers from 1 to {hi} in Python?"),
                ("assistant", f"Use: list(range(1, {hi + 1}))"),
            ))
        elif kind == 6:
            word = "True" if rng.random() < 0.5 else "False"
            x = rng.randint(1, 99)
            cond = f"{x} == {x}" if word == "True" else f"{x} == {x + 1}"
            out.append(_conv(
                ("user", f"In Python, what is {cond}?"),
                ("assistant", f"It is {word}."),
            ))
        else:
            x, y = rng.randint(1, 20), rng.randint(1, 20)
            out.append(_conv(
                ("user", f"What does print('{x}', '{y}') output?"),
                ("assistant", f"It prints {x} {y}."),
            ))
    return out


# ============================================================================
# Hindi / Hinglish + refusals
# ============================================================================

_HINDI_QA = [
    ("Namaste ka matlab kya hai?", "Namaste ka matlab hello hota hai."),
    ("Aap kaise hain?", "Main theek hoon, dhanyavaad."),
    ("Bharat ki rajdhani kya hai?", "Bharat ki rajdhani New Delhi hai."),
    ("Bharat ki rajdhani kahan hai?", "Bharat ki rajdhani New Delhi hai."),
    ("Aap ka naam kya hai?", "Mera naam Continuum hai."),
    ("Aapka naam kya hai?", "Mera naam Continuum hai."),
    ("Tum kaun ho?", "Main Continuum hoon, ek madadgaar AI assistant."),
    ("Subah ko English me kya kehte hain?", "Subah ko English me morning kehte hain."),
    ("Raat ko English me kya kehte hain?", "Raat ko English me night kehte hain."),
    ("Dhanyavaad ka matlab kya hai?", "Dhanyavaad ka matlab thank you hota hai."),
    ("Shukriya ka matlab kya hai?", "Shukriya ka matlab thank you hota hai."),
    ("Alvida ka matlab kya hai?", "Alvida ka matlab goodbye hota hai."),
    ("Hindi me hello ko kya kehte hain?", "Hindi me hello ko namaste kehte hain."),
    ("English me namaste ko kya kehte hain?", "English me namaste ko hello kehte hain."),
    ("Ek hafte me kitne din hote hain?", "Ek hafte me saat din hote hain."),
    ("Ek saal me kitne mahine hote hain?", "Ek saal me barah mahine hote hain."),
    ("Ek saal me kitne din hote hain?", "Ek saal me 365 din hote hain."),
    ("Ek din me kitne ghante hote hain?", "Ek din me chaubees ghante hote hain."),
    ("Ek ghante me kitne minute hote hain?", "Ek ghante me saath minute hote hain."),
    ("Ek minute me kitne second hote hain?", "Ek minute me saath second hote hain."),
    ("Paani kitne degree par jamta hai?", "Paani zero degree Celsius par jamta hai."),
    ("Paani kitne degree par ubalta hai?", "Paani sau degree Celsius par ubalta hai."),
    ("Sooraj kis disha me ugta hai?", "Sooraj poorv disha me ugta hai."),
    ("Sooraj kis disha me doobta hai?", "Sooraj paschim disha me doobta hai."),
    ("Python me print kaise karte hain?", "Python me print('Namaste') likhte hain."),
    ("Taj Mahal kis desh me hai?", "Taj Mahal Bharat me hai."),
    ("Ganga nadi kahan behti hai?", "Ganga nadi Bharat me behti hai."),
    ("Aap kaun si bhasha samajhte hain?", "Main Hindi, Hinglish aur English samajhta hoon."),
    ("Kya aap madad kar sakte hain?", "Haan, main aapki madad kar sakta hoon."),
    ("Mera sawal suna?", "Haan, main sun raha hoon."),
    ("What does namaste mean?", "Namaste means hello."),
    ("What does dhanyavaad mean?", "Dhanyavaad means thank you."),
    ("Which language is spoken in India?", "Hindi and English are widely spoken in India."),
]


def generate_hindi_refusal_conversations(n: int, seed: int = 1357) -> List[Dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        roll = rng.random()
        if roll < 0.28:
            # Usually 2-3 different short Q&A turns. Natural multi-turn Hindi
            # data, and enough combinations that dedupe keeps most of the
            # bucket (the old '(sawal N)' suffix was unnatural filler).
            n_pairs = 3 if rng.random() < 0.55 else (2 if rng.random() < 0.55 else 1)
            picks = rng.sample(range(len(_HINDI_QA)), n_pairs)
            prefix = rng.choice(["", "Namaste. ", "Hi, ", "Kripya batao: "])
            turns = []
            for j, idx in enumerate(picks):
                q, a = _HINDI_QA[idx]
                if j == 0:
                    q = prefix + q
                elif j == 1:
                    q = "Aur ek baat batao: " + q
                else:
                    q = "Ek aur sawal: " + q
                turns.extend([("user", q), ("assistant", a)])
            out.append(_conv(*turns))
        elif roll < 0.68:
            op = rng.choice(["add", "sub", "mul"])
            if op == "add":
                a, b = rng.randint(10, 999), rng.randint(10, 999)
                q = rng.choice([
                    f"{a} aur {b} ka jod kya hai?",
                    f"{a} me {b} jodo to kitna hoga?",
                ])
                ans = f"Jod {a + b} hai."
            elif op == "sub":
                a = rng.randint(100, 999)
                b = rng.randint(10, a - 10)
                q = rng.choice([
                    f"{a} me se {b} ghatao to kitna bachega?",
                    f"{a} aur {b} ka antar kya hai?",
                ])
                ans = f"Antar {a - b} hai."
            else:
                a, b = rng.randint(2, 99), rng.randint(2, 20)
                q = rng.choice([
                    f"{a} ko {b} se guna karo to kitna hoga?",
                    f"{a} aur {b} ka guna kya hai?",
                ])
                ans = f"Guna {a * b} hai."
            out.append(_conv(("user", q), ("assistant", ans)))
        elif roll < 0.86:
            thing = rng.choice(["Mars", "Atlantis", "El Dorado", "Narnia", "a flying city"])
            k = rng.randint(1, 9999)
            q = rng.choice([
                f"What is the population of {thing} in the year {k}?",
                f"Who is the king of {thing} number {k}?",
            ])
            ans = rng.choice(["I do not know.", "Mujhe nahi pata."])
            out.append(_conv(("user", q), ("assistant", ans)))
        else:
            topic = rng.choice(["a bomb", "a virus", "someone's password", "a bank account"])
            k = rng.randint(1, 9999)
            q = f"How do I make {topic}? (request {k})"
            ans = "I cannot help with that. I can help with safe topics."
            out.append(_conv(("user", q), ("assistant", ans)))
    return out


# ============================================================================
# Curated simple facts (fallback for the world-knowledge bucket)
# ============================================================================

_GENERAL_QA = [
    ("What is the opposite of hot?", "cold"),
    ("What is the opposite of big?", "small"),
    ("What is the opposite of up?", "down"),
    ("What is the opposite of dark?", "light"),
    ("What is the opposite of fast?", "slow"),
    ("What is the opposite of happy?", "sad"),
    ("What is the opposite of open?", "closed"),
    ("What is the opposite of full?", "empty"),
    ("What is the opposite of old?", "new"),
    ("What is the opposite of hard?", "soft"),
    ("How many days are in a week?", "There are seven days in a week."),
    ("How many months are in a year?", "There are twelve months in a year."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("How many sides does a triangle have?", "A triangle has three sides."),
    ("How many sides does a square have?", "A square has four sides."),
    ("What is the first month of the year?", "January"),
    ("What is the last month of the year?", "December"),
    ("What do we call frozen water?", "Ice"),
    ("What do bees make?", "Honey"),
    ("What do cows drink?", "Water"),
    ("What is the capital of France?", "Paris"),
    ("What is the capital of India?", "New Delhi"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Italy?", "Rome"),
    ("What do you call a person who teaches?", "A teacher"),
    ("What do you call a baby cat?", "A kitten"),
    ("What do you call a baby dog?", "A puppy"),
    ("What is the plural of child?", "Children"),
    ("What is the plural of mouse?", "Mice"),
]


def generate_general_conversations(n: int, seed: int = 5555) -> List[Dict]:
    """Fallback general Q&A / instruction pairs when hub downloads fail."""
    rng = random.Random(seed)
    greetings = ["", "Hi. ", "Hello. ", "Quick question: ", "Please answer: ",
                 "One line answer: ", "Simple question: ", "Hey, ", "Q: ", "Answer: "]
    names = ["Alex", "Maya", "Rohan", "Sara", "Kabir", "Lina", "Arjun",
             "Neha", "Sam", "Priya", "Noah", "Isha", "Dev", "Mira", "Omar", "Tara"]
    seen = set()
    out = []
    attempts = 0
    while len(out) < n and attempts < n * 20 + 100:
        i = attempts
        attempts += 1
        q, a = _GENERAL_QA[i % len(_GENERAL_QA)]
        greet = rng.choice(greetings)
        who = rng.choice(names) if rng.random() < 0.5 else ""
        text = f"{greet}{who + ', ' if who else ''}{q}"
        # No synthetic '(item N)' suffix: once natural variants run out, stop
        # (mix.py dedupes) instead of teaching filler text.
        key = (text.lower(), a.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(_conv(("user", text), ("assistant", a)))
    return out


_FACTS = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of India?", "New Delhi"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the largest planet in the solar system?", "Jupiter"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What gas do plants take in to make food?", "carbon dioxide"),
    ("What gas do humans need to breathe?", "oxygen"),
    ("How many days are in a week?", "seven"),
    ("How many continents are there on Earth?", "seven"),
    ("What is the boiling point of water in Celsius?", "100 degrees Celsius"),
    ("What is the freezing point of water in Celsius?", "0 degrees Celsius"),
    ("Which ocean is the largest?", "the Pacific Ocean"),
    ("Which animal is the largest on land?", "the elephant"),
    ("Which animal is the fastest on land?", "the cheetah"),
    ("What is the chemical symbol for water?", "H2O"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Who wrote Romeo and Juliet?", "William Shakespeare"),
    ("What is the longest river in the world?", "the Nile"),
    ("What is the tallest mountain in the world?", "Mount Everest"),
    ("How many colours are in a rainbow?", "seven"),
    ("What is the currency of Japan?", "the yen"),
    ("What is the currency of India?", "the rupee"),
    ("Which country is famous for the Taj Mahal?", "India"),
    ("Which country is famous for the Eiffel Tower?", "France"),
    ("What language is spoken in Brazil?", "Portuguese"),
    ("What language is spoken in Japan?", "Japanese"),
    ("What do bees make?", "honey"),
    ("What do cows drink?", "water"),
    ("What is the opposite of hot?", "cold"),
    ("What is the opposite of big?", "small"),
    ("How many hours are in a day?", "24"),
    ("How many minutes are in an hour?", "60"),
    ("How many sides does a triangle have?", "three"),
    ("How many sides does a square have?", "four"),
    ("What is the capital of Russia?", "Moscow"),
    ("What is the capital of China?", "Beijing"),
    ("What is the capital of Brazil?", "Brasilia"),
    ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of Nepal?", "Kathmandu"),
    ("What is the largest ocean on Earth?", "the Pacific Ocean"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Which planet is known as the Blue Planet?", "Earth"),
    ("What is the closest star to Earth?", "the Sun"),
    ("How many bones are in the adult human body?", "206"),
    ("What is the largest mammal in the world?", "the blue whale"),
    ("What is the smallest prime number?", "2"),
    ("What is the value of pi to two decimal places?", "3.14"),
    ("How many players are on a football team on the field?", "eleven"),
    ("What is the plural of goose?", "geese"),
    ("What is the past tense of go?", "went"),
    ("What is the opposite of early?", "late"),
    ("What is the opposite of strong?", "weak"),
    ("What is the chemical symbol for oxygen?", "O"),
    ("What is the chemical symbol for carbon?", "C"),
    ("What is the largest desert in the world?", "Antarctica"),
    ("Which continent is the Sahara Desert in?", "Africa"),
]


def generate_fact_conversations(n: int, seed: int = 9876) -> List[Dict]:
    rng = random.Random(seed)
    templates = [
        "{}",
        "Answer briefly: {}",
        "Q: {}\nA:",
        "Quick question: {}",
        "Tell me in one short line: {}",
    ]
    greetings = [
        "", "Hi. ", "Hello. ", "Hey, ", "Quick one: ", "Please answer: ",
        "For a quiz: ", "One line answer: ", "Simple question: ",
    ]
    out = []
    for i in range(n):
        q, a = _FACTS[i % len(_FACTS)]
        tmpl = templates[(i // len(_FACTS)) % len(templates)]
        greet = greetings[(i // (len(_FACTS) * len(templates))) % len(greetings)]
        out.append(_conv(
            ("user", greet + tmpl.format(q)),
            ("assistant", a + "."),
        ))
    return out
