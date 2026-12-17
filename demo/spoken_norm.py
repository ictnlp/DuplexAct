#!/usr/bin/env python3
"""Deterministic Spoken Normalization for DuplexAct's streaming speech synthesis.

Converts written-style formats returned by backend tools—currencies, decimals,
years, and alphanumeric identifiers—into speakable English before injection into
the full-duplex frontend's live KV cache.
"""

from __future__ import annotations

import re

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_CURRENCY_MAP = {
    "USD": "US dollars",
    "EUR": "euros",
    "GBP": "British pounds",
    "CAD": "Canadian dollars",
    "AUD": "Australian dollars",
    "JPY": "Japanese yen",
    "CHF": "Swiss francs",
    "CNY": "Chinese yuan",
}

_DIGIT_WORDS = {str(i): _ONES[i] for i in range(10)}

_KEEP_UPPER = {
    "US", "UK", "EU", "UN", "TV", "ID", "OK", "AM", "PM", "AI", "HR", "IT", "PC",
    "VIP", "FAQ", "ETA", "PIN", "ATM", "GPS", "PDF", "URL", "API", "SMS",
    "USD", "EUR", "GBP", "CAD", "AUD", "JPY", "CHF", "CNY",
    "I", "A",
}


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {int_to_words(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{int_to_words(th)} thousand" if r == 0 else f"{int_to_words(th)} thousand {int_to_words(r)}"
    return " ".join(_DIGIT_WORDS[c] for c in str(n))


def spell_code(code: str) -> str:
    """Convert alphanumeric IDs (e.g., FL123, E772211, D-ELIV) into clear spoken tokens."""
    parts = []
    for ch in code:
        if ch in "-_":
            continue
        if ch.isdigit():
            parts.append(_DIGIT_WORDS[ch])
        elif ch.isalpha():
            parts.append(ch.upper())
    return " ".join(parts)


def _replace_currency(m: re.Match) -> str:
    raw = m.group(1).replace(",", "")
    if "." in raw:
        whole_s, frac_s = raw.split(".", 1)
        whole = int(whole_s) if whole_s else 0
        cents = int(frac_s[:2].ljust(2, "0"))
        w_unit = "dollar" if whole == 1 else "dollars"
        if cents == 0:
            return f"{int_to_words(whole)} {w_unit}"
        c_unit = "cent" if cents == 1 else "cents"
        if whole == 0:
            return f"{int_to_words(cents)} {c_unit}"
        return f"{int_to_words(whole)} {w_unit} and {int_to_words(cents)} {c_unit}"
    whole = int(raw)
    unit = "dollar" if whole == 1 else "dollars"
    return f"{int_to_words(whole)} {unit}"


def _replace_decimal(m: re.Match) -> str:
    whole_s = m.group(1).replace(",", "")
    frac_s = m.group(2)
    whole = int(whole_s)
    if int(frac_s) == 0:
        return int_to_words(whole)
    frac_words = " ".join(_DIGIT_WORDS[c] for c in frac_s.rstrip("0"))
    return f"{int_to_words(whole)} point {frac_words}"


def _replace_alnum_code(m: re.Match) -> str:
    tok = m.group(0)
    if re.fullmatch(r"\d+(?:st|nd|rd|th)", tok, re.IGNORECASE):
        return tok
    if re.fullmatch(r"\d+-[a-z]+", tok):
        num, word = tok.split("-", 1)
        return f"{int_to_words(int(num))} {word}"
    if re.search(r"[A-Z]", tok) and re.search(r"\d", tok):
        return spell_code(tok)
    if "-" in tok and re.fullmatch(r"[A-Z0-9-]+", tok) and len(tok.replace("-", "")) >= 2:
        return spell_code(tok)
    return tok


def _replace_integer(m: re.Match) -> str:
    raw = m.group(0).replace(",", "")
    n = int(raw)
    if 2000 <= n <= 2099 and "," not in m.group(0):
        hi, lo = divmod(n, 100)
        if lo == 0:
            return f"{int_to_words(hi)} hundred"
        if lo < 10:
            return f"{int_to_words(hi)} oh {int_to_words(lo)}"
        return f"{int_to_words(hi)} {int_to_words(lo)}"
    return int_to_words(n)


def normalize_spoken_text(text: str) -> str:
    """Normalize backend summary text into natural speakable English for streaming TTS."""
    if not text:
        return text
    s = text

    # 1. Currency amounts ($1,900, $99.99, $450.00)
    s = re.sub(r"\$([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)", _replace_currency, s)

    # 2. Compound hyphenated count-nouns (3-bedroom, 2-day)
    s = re.sub(r"\b(\d+)-([a-z]{2,})\b", lambda m: f"{int_to_words(int(m.group(1)))} {m.group(2)}", s)

    # 3. Alphanumeric & hyphenated all-caps identifiers (FL123, E772211, DL-5555, D-ELIV, APT1)
    s = re.sub(
        r"\b(?:[A-Z]{1,6}-?[0-9][A-Z0-9-]*|[0-9]+[A-Z][A-Z0-9-]*|[A-Z]{1,3}-[A-Z]{2,6})\b",
        _replace_alnum_code,
        s,
    )

    # 4. Standalone all-caps IDs preceded by an ID noun (e.g., "order DELIV")
    s = re.sub(
        r"\b(order|reference|ref|code|id|number|flight|visa|passport|license)\s+([A-Z]{4,8})\b",
        lambda m: f"{m.group(1)} {spell_code(m.group(2))}" if m.group(2) not in _KEEP_UPPER else m.group(0),
        s,
        flags=re.IGNORECASE,
    )

    # 5. Decimal numbers (0.9, 1.1, 45.0)
    s = re.sub(r"\b([0-9]+(?:,[0-9]{3})*)\.([0-9]+)\b", _replace_decimal, s)

    # 6. Currency codes
    s = re.sub(r"\bper\s+USD\b", "per US dollar", s)
    s = re.sub(r"\bper\s+EUR\b", "per euro", s)
    s = re.sub(r"\bper\s+GBP\b", "per British pound", s)
    s = re.sub(r"\bper\s+CAD\b", "per Canadian dollar", s)
    for code, spoken in _CURRENCY_MAP.items():
        s = re.sub(rf"\b{code}\b", spoken, s)

    # 7. Remaining standalone integers (preserving ordinals like 1st/2nd/20th)
    s = re.sub(r"\b[0-9]+(?:,[0-9]{3})*(?!(?:st|nd|rd|th|[a-zA-Z]))\b", _replace_integer, s)

    return re.sub(r"\s+", " ", s).strip()


if __name__ == "__main__":
    samples = [
        "500 USD converts to 450 EUR at 0.9 EUR per USD.",
        "I booked flight FL123 on August 20th, 2026 for $450.00.",
        "Order ABC123 is out for delivery, and your cart total is $99.99.",
    ]
    for sample in samples:
        print("IN :", sample)
        print("OUT:", normalize_spoken_text(sample))
        print()
