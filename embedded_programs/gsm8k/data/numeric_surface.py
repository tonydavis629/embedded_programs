"""Shared numeric-surface renderers and ``(mantissa, exponent)`` conversion for arithmetic data."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from embedded_programs.compilers.arithmetic import MAX_EXPONENT_DIGITS, MAX_MANTISSA_DIGITS


NumericSurfaceForm = Literal[
    "digits",
    "comma_digits",
    "compact_sci",
    "compact_sci_no_decimal",
    "sci_upper_e",
    "small_words",
    "large_words",
    "mixed",
]

SURFACE_FORMS: tuple[NumericSurfaceForm, ...] = (
    "digits",
    "comma_digits",
    "compact_sci",
    "compact_sci_no_decimal",
    "sci_upper_e",
    "small_words",
    "large_words",
    "mixed",
)

_WORDS_LT_20 = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
}
_TENS = {
    20: "twenty",
    30: "thirty",
    40: "forty",
    50: "fifty",
    60: "sixty",
    70: "seventy",
    80: "eighty",
    90: "ninety",
}
_MIXED_SURFACES: tuple[NumericSurfaceForm, ...] = (
    "digits",
    "compact_sci",
    "large_words",
    "comma_digits",
    "compact_sci_no_decimal",
    "sci_upper_e",
)


def integer_to_words(n: int) -> str:
    """Render a non-negative integer below one million as English words."""
    if n < 0 or n >= 1_000_000:
        raise ValueError(f"integer_to_words supports 0..999999, got {n}")
    if n < 20:
        return _WORDS_LT_20[n]
    if n < 100:
        tens = (n // 10) * 10
        ones = n % 10
        return _TENS[tens] if ones == 0 else f"{_TENS[tens]} {_WORDS_LT_20[ones]}"
    if n < 1000:
        hundreds = n // 100
        rem = n % 100
        head = f"{_WORDS_LT_20[hundreds]} hundred"
        return head if rem == 0 else f"{head} {integer_to_words(rem)}"
    thousands = n // 1000
    rem = n % 1000
    head = f"{integer_to_words(thousands)} thousand"
    return head if rem == 0 else f"{head} {integer_to_words(rem)}"


def canonical_int_sci(value: int) -> tuple[int, int]:
    """Return the canonical integer mantissa/exponent pair."""
    if value == 0:
        return 0, 0
    sign = -1 if value < 0 else 1
    mantissa = abs(int(value))
    exponent = 0
    while mantissa and mantissa % 10 == 0:
        mantissa //= 10
        exponent += 1
    return sign * mantissa, exponent


def value_to_sci_components(value: Any) -> tuple[int, int] | None:
    """Convert a scalar to signed integer mantissa + exponent.

    Mantissa sign is carried out-of-band via a dedicated output slot
    (`SCI_MANTISSA_NEG_SYMBOL`), so both signs support the full 9-digit range.
    """
    try:
        dec = Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, AttributeError):
        return None
    if not dec.is_finite():
        return None
    if dec == 0:
        return 0, 0

    normalized = dec.normalize()
    sign, digits, exponent = normalized.as_tuple()

    digits_str = "".join(str(d) for d in digits).lstrip("0") or "0"
    mantissa_abs = int(digits_str)

    # Keep mantissa compact so it fits the fixed-width sci slots.
    while mantissa_abs != 0 and mantissa_abs % 10 == 0:
        mantissa_abs //= 10
        exponent += 1

    if mantissa_abs >= 10 ** MAX_MANTISSA_DIGITS:
        return None
    if abs(exponent) >= 10 ** MAX_EXPONENT_DIGITS:
        return None
    return (-mantissa_abs if sign else mantissa_abs), exponent


def _sci_surface(
    value: int,
    *,
    drop_decimal: bool = False,
    upper_e: bool = False,
) -> str:
    mantissa, exponent = canonical_int_sci(value)   # value == mantissa * 10**exponent
    sign = "-" if mantissa < 0 else ""
    digits = str(abs(mantissa))
    # Placing the decimal after the leading digit ("4.318") divides the digit string by
    # 10**(len-1), so the printed exponent must absorb that shift to keep the value exact.
    if drop_decimal or len(digits) == 1:
        mantissa_body = digits if drop_decimal else f"{digits}.0"
        display_exp = exponent
    else:
        mantissa_body = f"{digits[0]}.{digits[1:]}"
        display_exp = exponent + (len(digits) - 1)
    e_char = "E" if upper_e else "e"
    exp_sign = "-" if display_exp < 0 else ""
    return f"{sign}{mantissa_body}{e_char}{exp_sign}{abs(display_exp)}"


def render_number_surface(
    value: int,
    surface: NumericSurfaceForm,
    *,
    ordinal: int = 0,
) -> str:
    """Render ``value`` into one of the natural-form surface buckets."""
    integer_value = int(value)
    if surface == "digits":
        return str(integer_value)
    if surface == "comma_digits":
        return f"{integer_value:,}"
    if surface == "compact_sci":
        return _sci_surface(integer_value)
    if surface == "compact_sci_no_decimal":
        return _sci_surface(integer_value, drop_decimal=True)
    if surface == "sci_upper_e":
        return _sci_surface(integer_value, drop_decimal=True, upper_e=True)
    if surface == "small_words":
        if 0 <= integer_value <= 20:
            return integer_to_words(integer_value)
        return str(integer_value)
    if surface == "large_words":
        if 0 <= integer_value < 1_000_000:
            return integer_to_words(integer_value)
        return str(integer_value)
    if surface == "mixed":
        return render_number_surface(
            integer_value,
            _MIXED_SURFACES[ordinal % len(_MIXED_SURFACES)],
            ordinal=ordinal,
        )
    raise ValueError(f"Unknown surface form: {surface!r}")
