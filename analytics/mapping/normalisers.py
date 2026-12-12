"""The fixed list of normalisers a mapping spec can name (MAPPING.md §5).

Each one turns a single text cell into a clean value. A blank cell becomes None. A value
that can't be read raises Unreadable, so the row rules can drop the row and count why.
Options such as day_first are decided once per column, from the profile and the owner's
answers, and saved in the spec.
"""
import calendar
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

CURRENCY = re.compile(r"^(₹|rs\.?|inr|\$)\s*", re.IGNORECASE)
# Western 1,299,999 and Indian 1,29,999 grouping. Both end in a group of three, so a
# European 12,34 (meaning 12.34) is not a number here rather than 100 times too big.
GROUPED = r"(\d{1,3}(,\d{3})+|\d{1,2}(,\d{2})+,\d{3}|\d+)"
NUMBER = re.compile(rf"[-+]?{GROUPED}(\.\d+)?|[-+]?\.\d+")
WHOLE_NUMBER = re.compile(rf"[-+]?{GROUPED}")

ISO_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})([ T].*)?")
MONTH_NAME_DATE = re.compile(r"(\d{1,2})[- ]([A-Za-z]{3,9})[- ,]+(\d{4})")
NUMERIC_DATE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})")
MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_abbr) if name}

# shortcut: every store so far is Indian; give tenants a time zone when a store elsewhere signs up.
STORE_TIME = timezone(timedelta(hours=5, minutes=30))
# Excel counts days from 30 Dec 1899 (it wrongly treats 1900 as a leap year, which this absorbs).
EXCEL_DAY_ZERO = date(1899, 12, 30)
CENTS = Decimal("0.01")
RATE = Decimal("0.0001")
GRAMS = Decimal("0.001")
WEIGHT = re.compile(r"(\d+(?:\.\d+)?|\.\d+)\s*(kg|kgs|g|gm|gms|gram|grams)?", re.IGNORECASE)

STATUSES = {
    "processing": ("processing", "confirmed", "pending", "placed", "packed", "accepted"),
    "in_transit": ("in transit", "shipped", "out for delivery", "dispatched", "fulfilled", "picked up"),
    "delivered": ("delivered", "completed", "complete"),
    "returned": ("returned", "refunded", "return completed"),
    "cancelled": ("cancelled", "canceled"),
    "rto": ("rto", "returned to origin", "return to origin", "rto delivered"),
}
STATUS_BY_SPELLING = {spelling: status for status, spellings in STATUSES.items() for spelling in spellings}
TRUE_WORDS = {"yes", "y", "true", "t", "1"}
FALSE_WORDS = {"no", "n", "false", "f", "0"}


class Unreadable(ValueError):
    """A value that doesn't fit its column's kind, like 'tomorrow' in a date column."""


def normalise(name, value, **options):
    value = value.strip()
    if not value:
        return None
    return NORMALISERS[name](value, **options)


def date_multi(value, day_first=None, excel_serial=False):
    """Any of the date formats the profile knows. day_first is the owner's answer for 01/04/2025."""
    if excel_serial and value.isdigit():
        day = EXCEL_DAY_ZERO + timedelta(days=int(value))
        if not real_date(day.year, day.month, day.day):
            raise Unreadable(value)
        return day
    if match := ISO_DATE.fullmatch(value):
        year, month, day = map(int, match.group(1, 2, 3))
        if stamp := zoned_timestamp(value):
            # Amazon writes UTC; the sale happened on the store's own calendar day.
            return stamp.astimezone(STORE_TIME).date()
    elif match := MONTH_NAME_DATE.fullmatch(value):
        day, month, year = int(match[1]), MONTHS.get(match[2][:3].lower(), 0), int(match[3])
    elif match := NUMERIC_DATE.fullmatch(value):
        first, second, year = int(match[1]), int(match[3]), int(match[4])
        if day_first is None:
            # Without the owner's answer only a number above 12 shows which is the day.
            if first <= 12 and second <= 12:
                raise Unreadable(value)
            day_first = first > 12
        day, month = (first, second) if day_first else (second, first)
    else:
        raise Unreadable(value)
    if not real_date(year, month, day):
        raise Unreadable(value)
    return date(year, month, day)


def real_date(year, month, day):
    if not 1990 <= year <= 2100:
        return False
    try:
        date(year, month, day)
        return True
    except ValueError:
        return False


def zoned_timestamp(value):
    """The datetime in '2025-04-01T20:30:00+00:00' when it names a time zone, else None."""
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp if stamp.tzinfo else None


def number(value):
    """The Decimal in text like '1,29,999.50'. Decimal, not float, so money adds up exactly."""
    if not NUMBER.fullmatch(value):
        raise Unreadable(value)
    return Decimal(value.replace(",", ""))


def money_inr(value):
    return number(CURRENCY.sub("", value).removesuffix("/-").strip()).quantize(CENTS)


def percent_auto(value, plain_numbers_are_fractions):
    """A rate between 0 and 1. '20%' is always 0.20; a plain '20' only when the column has no fractions."""
    has_sign = value.endswith("%")
    amount = number(value.removesuffix("%").strip())
    rate = amount / 100 if has_sign or not plain_numbers_are_fractions else amount
    if not 0 <= rate <= 1:
        raise Unreadable(value)
    return rate.quantize(RATE)


def status_map(value):
    """One of the statuses the database allows. A spelling we've never seen is 'unknown', not an error."""
    return STATUS_BY_SPELLING.get(status_spelling(value), "unknown")


def status_spelling(value):
    """'Out_for-Delivery ' and 'out for delivery' are one spelling."""
    return re.sub(r"[\s_-]+", " ", value.strip().lower())


def code_clean(value, upper=False):
    return value.upper() if upper else value


def weight_kg(value):
    match = WEIGHT.fullmatch(value)
    if not match:
        raise Unreadable(value)
    amount, unit = Decimal(match[1]), (match[2] or "kg").lower()
    return (amount if unit.startswith("k") else amount * GRAMS).quantize(GRAMS)


def integer(value):
    amount = number(value)
    if amount != amount.to_integral_value():
        raise Unreadable(value)
    return int(amount)


def flag(value):
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise Unreadable(value)


NORMALISERS = {
    "date_multi": date_multi, "money_inr": money_inr, "percent_auto": percent_auto, "status_map": status_map,
    "code_clean": code_clean, "weight_kg": weight_kg, "integer": integer, "flag": flag,
}
