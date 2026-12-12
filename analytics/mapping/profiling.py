"""Step 2 of the mapper: describe each column so it can be matched (MAPPING.md §4, step 2).

A profile is plain JSON. It is saved on the source_mappings row, shown on the confirm
screen and sent to Gemini. It only describes values; the normalisers change them later.
"""
import re
from collections import Counter

from analytics.mapping.normalisers import (CURRENCY, ISO_DATE, MONTH_NAME_DATE, MONTHS, NUMBER, NUMERIC_DATE,
                                           STATUS_BY_SPELLING, WHOLE_NUMBER, real_date, status_spelling)

# Enough rows to see every format, few enough to stay small in memory.
PROFILE_ROWS = 20_000
# A kind is only guessed when nearly every value fits it.
MOSTLY = 0.95

FLAG_WORDS = {"yes", "no", "y", "n", "true", "false", "0", "1"}
# A text column with more distinct values than this is free text, not a category.
MAX_CATEGORIES = 50


def profile_table(table):
    """Profile every column of a DataFrame of text (the first PROFILE_ROWS rows of the file)."""
    return {column: profile_column(table[column]) for column in table.columns}


def profile_column(values):
    stripped = values.str.strip()
    filled = stripped[stripped != ""].tolist()
    profile = {
        "blank_share": share(len(values) - len(filled), len(values)),
        "unique_share": share(len(set(filled)), len(values)),
        "samples": list(dict.fromkeys(filled))[:5],
        "kind": None,
    }
    if not filled:
        return profile

    dates = describe_dates(filled)
    numbers = describe_numbers(filled)
    flag_fit = share(sum(value.lower() in FLAG_WORDS for value in filled), len(filled))
    profile["fits"] = {"date": dates["fit"], "number": numbers["fit"], "integer": numbers["integer_fit"],
                       "flag": flag_fit}

    if dates["fit"] >= MOSTLY:
        profile["kind"] = "date"
        profile["dates"] = {"formats": dates["formats"], "day_first": dates["day_first"]}
    # Only words make a flag: a column of 0s is more likely no discount than "no".
    elif flag_fit == 1.0 and numbers["fit"] < MOSTLY:
        profile["kind"] = "flag"
    elif numbers["fit"] >= MOSTLY:
        profile["kind"] = number_kind(numbers)
        profile["numbers"] = {key: numbers[key] for key in
                              ("currency_share", "percent_sign_share", "thousands_comma_share",
                               "negative_share", "zero_share", "fraction_share")}
    else:
        profile["kind"] = text_kind(filled)
        # code_clean upper-cases a code column only when most of it is upper-case already.
        with_letters = [value for value in filled if any(character.isalpha() for character in value)]
        profile["upper_share"] = share(sum(value == value.upper() for value in with_letters), len(with_letters))
    return profile


def describe_dates(values):
    """How many values are dates, in which formats, and whether 05/06/2026 means the 5th of June."""
    shapes = [date_shape(value) for value in values]
    found = [shape for shape in shapes if shape]
    # Numeric dates show their order only when a number above 12 gives it away.
    pairs = [pair for _, pair in found if pair]
    day_shown_first = any(first > 12 for first, _ in pairs)
    day_shown_second = any(second > 12 for _, second in pairs)
    day_first = day_shown_first if day_shown_first != day_shown_second else None

    def named(shape):
        name, _ = shape
        if not name.startswith("nn"):
            return name
        separator = name[2]
        order = {True: "dd{0}mm", False: "mm{0}dd", None: "nn{0}nn"}[day_first].format(separator)
        return f"{order}{separator}yyyy"

    formats = Counter(named(shape) for shape in found)
    return {
        "fit": share(len(found), len(values)),
        "formats": {name: share(count, len(found)) for name, count in formats.most_common()},
        "day_first": day_first,
    }


def date_shape(value):
    """(format name, the first two numbers of a numeric date) or None if value isn't a date."""
    if match := ISO_DATE.fullmatch(value):
        year, month, day = map(int, match.group(1, 2, 3))
        return ("yyyy-mm-dd", None) if real_date(year, month, day) else None
    if match := MONTH_NAME_DATE.fullmatch(value):
        day, month_name, year = match.groups()
        month = MONTHS.get(month_name[:3].lower())
        return ("dd-Mon-yyyy", None) if month and real_date(int(year), month, int(day)) else None
    if match := NUMERIC_DATE.fullmatch(value):
        first, separator, second, year = match.groups()
        first, second, year = int(first), int(second), int(year)
        if real_date(year, second, first) or real_date(year, first, second):
            return f"nn{separator}nn{separator}yyyy", (first, second)
    return None


def describe_numbers(values):
    """How many values are numbers, and how they are written: ₹ signs, % signs, commas, minus signs."""
    bodies = [CURRENCY.sub("", value).removesuffix("%").strip() for value in values]
    numbers = [float(body.replace(",", "")) for body in bodies if NUMBER.fullmatch(body)]
    whole = sum(bool(WHOLE_NUMBER.fullmatch(value)) for value in values)
    return {
        "fit": share(len(numbers), len(values)),
        "integer_fit": share(whole, len(values)),
        "currency_share": share(sum(bool(CURRENCY.match(value)) for value in values), len(values)),
        "percent_sign_share": share(sum(value.endswith("%") for value in values), len(values)),
        "thousands_comma_share": share(sum("," in body for body in bodies), len(values)),
        "negative_share": share(sum(number < 0 for number in numbers), len(values)),
        "zero_share": share(sum(number == 0 for number in numbers), len(values)),
        # Any fraction means a plain 5 in this column is not 5% (MAPPING §5, percent_auto).
        "fraction_share": share(sum(0 < abs(number) < 1 for number in numbers), len(values)),
        "in_percent_range": all(0 <= number <= 100 for number in numbers),
    }


def number_kind(numbers):
    # Without a % or ₹ sign a column of numbers could be anything; the header decides later.
    if numbers["percent_sign_share"] > 0 and numbers["in_percent_range"]:
        return "percent"
    if numbers["currency_share"] > 0:
        return "money"
    if numbers["integer_fit"] >= MOSTLY:
        return "integer"
    return "decimal"


def text_kind(values):
    distinct = {status_spelling(value) for value in values}
    if len(distinct & STATUS_BY_SPELLING.keys()) * 2 >= len(distinct):
        return "status"
    # Codes like ORD-A123456 or SKU-00042: digits in nearly every value, written to one pattern.
    shapes = Counter(re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", value)) for value in values)
    with_digits = sum(any(character.isdigit() for character in value) for value in values)
    if with_digits >= MOSTLY * len(values) and shapes.most_common(1)[0][1] >= 0.9 * len(values):
        return "id"
    return "category" if len(distinct) <= MAX_CATEGORIES else "text"


def share(part, whole):
    return round(part / whole, 3) if whole else 0.0
