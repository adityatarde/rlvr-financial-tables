"""Turn a model's text into a number, and decide whether that number is right.

This module is the single definition of "correct" for the whole project. The
evaluation harness and the GRPO reward function both import it, so a model is
never rewarded during training for something evaluation would mark wrong, or
the reverse.

Three steps:

1. extract_answer(text): find the final "Answer: <number>" line and parse it.
   The format rules are strict on purpose, because RL will exploit any slack:
   - no Answer line with a number           -> format failure
   - two Answer lines with different values -> format failure (no hedging)
   - more than one number on the Answer line ("15.7 or 15.8") -> format failure
   Repeating the same answer twice is allowed, since it gains nothing. An
   "Answer:" line with nothing after it (a "**Final Answer:**" heading) takes
   its number from the next non-empty line.

2. relaxed_match / strict_match: compare the number with the gold answer.
   Both require the right value AT THE PRECISION THE QUESTION ASKED FOR: the
   prediction, rounded half-up to the requested decimals, must equal the gold
   answer rounded the same way. They differ only in form.
   - relaxed (the GRPO reward) accepts any reasonable form of that value: extra
     decimals (15.71 for 15.7), and for percentage questions the fraction form
     (0.157 for 15.7%).
   - strict (reported, never trained on) demands the requested form: a percent
     written as a percent, with no more decimals than requested.
   An earlier version accepted anything within max(1% of the gold, half a unit).
   A review of the first baseline showed that band admitted real arithmetic
   slips and, on 7.7% of training items, answers built on a known wrong method
   (docs/design.md, change log). That band survives only as a reported
   sensitivity row (old_band_match), so results stay comparable with the
   discarded run. FinQA questions state no precision, so there decimals is None
   and the match is a 1% relative tolerance instead.

3. classify_failure: label a wrong answer. In order: truncated, format, sign
   (the right magnitude with the wrong sign), rounding (the completion shows an
   unrounded value that rounds to the gold, and the answer is that value
   truncated), one of the systematic wrong answers the generator computed in
   advance (wrong cell, wrong operation, scale), decimal_dropped (the gold's digits without the
   decimal point), near_miss (within the old 1% / half-unit band, so the
   method was probably right but the digits are not), and otherwise "other".
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, localcontext

OLD_REL_TOL = 0.01    # the discarded reward band, reported as a sensitivity row
FINQA_REL_TOL = 0.01  # FinQA states no precision, so a relative tolerance
MAX_ABS = 1e15        # larger answers are treated as unusable, never scored

# "Answer:" at the start of a line, allowing markdown decoration (**Answer:**),
# a bullet or list number ("- Answer:", "1. Answer:") and "Final Answer:".
_ANSWER_LINE = re.compile(
    r"^[\s*_`#>]*(?:[-\u2022]\s+|\d+[.)]\s+)?(?:final\s+)?answer\s*[*_]*\s*:[*_`\s]*(.*)$",
    re.IGNORECASE)
# A number as models write them: optional sign, thousands separators in groups
# of exactly three, decimals, parentheses for negatives. "15,7" is not a number
# here (it reads as two numbers, a format failure), so a European decimal comma
# can never be misread as 157. A sign is captured on either side of an opening
# parenthesis, so that "-(15.7)" is seen whole (and refused) instead of losing
# its minus. Currency signs, percent signs and LaTeX are removed by _clean first.
_NUMBER = re.compile(
    r"[-+]?\(?[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?|[-+]?\(?[-+]?\.\d+\)?")
# Every dash-like character a model might use as a minus sign.
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d"
                                 "\u02d7\u2796\u207b\u208b\u00ad"), "-")
# Words that state a direction. "15.7% decrease" written as a positive number
# could mean either sign, so a positive value next to one is refused.
_DOWN_WORDS = re.compile(r"\b(decrease[sd]?|declined?|drop(?:ped)?|fell|fall|reduction|"
                         r"negative|lower|loss)\b", re.IGNORECASE)
_UNIT_WORDS = re.compile(r"\b(million|billion|thousand|percent(?:age points?)?|pp|usd|"
                         r"dollars?|times|x)\b", re.IGNORECASE)
_LIST_MARKER = re.compile(r"^\s*(?:[-\u2022*]|\d+[.)])\s+")
_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


@dataclass(frozen=True)
class Parsed:
    value: float | None
    status: str  # ok | no_answer | multiple_answers | multiple_numbers | unparseable
    percent_sign: bool = False  # the answer carried "%": the fraction reading is ruled out


def parse_number(token: str) -> float | None:
    """'(1,234.5)' -> -1234.5, '$15.7' -> 15.7, '−3' -> -3.0. None if the sign is
    ambiguous: a sign next to parentheses ('(-15.7)', '-(15.7)'), or a
    parenthesis that is not closed ('(15.7 million)' reaches here as '(15.7').
    Each of these once parsed silently with the wrong sign."""
    s = token.strip().translate(_DASHES).replace("$", "").replace(" ", "")
    opened, closed = "(" in s, s.endswith(")")
    if opened != closed:
        return None
    negative = opened and closed
    if negative:
        if not s.startswith("("):
            return None  # a sign before the parenthesis
        s = s[1:-1]
        if s[:1] in "+-":
            return None  # a sign inside it
    s = s.replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if negative else v


def _clean(line: str) -> str:
    """Strip presentation so only numbers, signs and words remain."""
    line = line.translate(_DASHES)
    # LaTeX and markdown wrappers: \boxed{..}, \text{..}, \mathbf{..}, $..$,
    # \$, \( \), \[ \], **..**, and spacing commands (\, \! \; \: "\ " {,}).
    for _ in range(3):
        line = _BOXED.sub(r"\1", line)
        line = re.sub(r"\\(?:text|textbf|mathbf|mathrm|mbox)\{([^{}]*)\}", r"\1", line)
    line = re.sub(r"\\[(\[]\s*", "", line)          # \( \[ and the space after
    line = re.sub(r"\s*\\[)\]]", " ", line)          # \) \]
    line = line.replace("{,}", "").replace("\\,", "")
    line = re.sub(r"\\[!;: ]", "", line)
    line = re.sub(r"\\?\$\s*", "", line)            # $, \$ and the space after
    line = re.sub(r"\\?[%~]", "", line)
    line = line.replace("\u20ac", "").replace("\u00a3", "")
    line = re.sub(r"\b(?:USD|EUR|GBP|US)(?=[\s\d.(+-]|$)\s*", "", line)
    line = line.replace("*", "").replace("`", "").replace("\\left", "").replace("\\right", "")
    # Spaces inside accounting parentheses: "( 15.7 )" -> "(15.7)".
    line = re.sub(r"\(\s+", "(", line)
    line = re.sub(r"\s+\)", ")", line)
    return line.strip()


def _numbers_on_line(line: str) -> list[float | None]:
    """The numbers on a line, or [None] if the line is ambiguous about sign.

    Fail closed: any sign character left over that is not part of a number (and
    not a hyphen inside a word), a line that starts with a dash and a space
    ("— 15.7" is a separator or a list bullet, not clearly a minus), or a
    positive number next to a word saying it went down."""
    c = _clean(line)
    if re.match(r"-\s", c):
        return [None]
    matches = list(_NUMBER.finditer(c))
    leftover = _NUMBER.sub(" ", c)
    leftover = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", leftover)
    if re.search(r"[-+\u00b1]", leftover):
        return [None]
    values = [parse_number(m.group(0)) for m in matches]
    if _DOWN_WORDS.search(c) and any(v is not None and v > 0 for v in values):
        return [None]
    return values


def _heading_content(line: str) -> str | None:
    """The answer a heading's following line states, or None if that line is
    prose (it is then not read as an answer). '\\boxed{15.7}', a bare number, a
    bullet '- 57.9%' (the dash is a list marker) and a number with unit words
    all count."""
    boxed = _BOXED.search(line)
    if boxed:
        return boxed.group(1)
    bare = _LIST_MARKER.sub("", line, count=1)
    if re.search(r"[A-Za-z]", _UNIT_WORDS.sub("", _clean(bare))):
        return None
    return bare


def extract_answer(text: str) -> Parsed:
    lines = text.splitlines()
    matches = [_ANSWER_LINE.match(x) for x in lines]
    explicit = [bool(m and _clean(m.group(1))) for m in matches]
    has_digit = [bool(re.search(r"\d", x)) for x in lines]
    # Index of the next line with a digit and of the next explicit Answer line,
    # computed once (a scan per heading would be quadratic).
    nxt_digit, nxt_explicit = [None] * (len(lines) + 1), [None] * (len(lines) + 1)
    for i in range(len(lines) - 1, -1, -1):
        nxt_digit[i] = i if has_digit[i] else nxt_digit[i + 1]
        nxt_explicit[i] = i if explicit[i] else nxt_explicit[i + 1]
    contents = []
    for i, m in enumerate(matches):
        if not m:
            continue
        if explicit[i]:
            contents.append(m.group(1))
            continue
        # A heading such as "**Final Answer:**". The answer is the next line with
        # a digit, unless that is itself an explicit Answer line (then the
        # heading adds nothing). Separators and LaTeX delimiters ("---", "$$",
        # "\[") are stepped over. If the next digit line is prose, it is not an
        # answer: the heading is skipped when an explicit Answer line follows,
        # and otherwise the completion has no parseable answer.
        j = nxt_digit[i + 1]
        if j is None or explicit[j]:
            continue
        content = _heading_content(lines[j])
        if content is None:
            if nxt_explicit[j] is not None:
                continue
            content = ""
        contents.append(content)
    if not contents:
        return Parsed(None, "no_answer")
    values = []
    for content in contents:
        nums = _numbers_on_line(content)
        if len(nums) == 0 or any(v is None for v in nums):
            return Parsed(None, "unparseable")
        if len(nums) > 1:
            return Parsed(None, "multiple_numbers")
        values.append(nums[0])
    if len(set(values)) > 1:
        return Parsed(None, "multiple_answers")
    percent = any(re.search(r"%|\bpercent\b(?!age points?)", c, re.IGNORECASE) for c in contents)
    return Parsed(values[0], "ok", percent)


def _dec(x: float) -> Decimal:
    return Decimal(repr(x))


def _quantize(x: Decimal | float, decimals: int, rounding: str) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 400
        d = x if isinstance(x, Decimal) else _dec(x)
        return d.quantize(Decimal(1).scaleb(-decimals), rounding=rounding)


def round_half_up(x: float, decimals: int) -> float:
    """Round the way people do (2.675 -> 2.68; -2.675 -> -2.68, halves away from
    zero). Python's round() rounds half to even and works on the binary float,
    so round(2.675, 2) gives 2.67."""
    return float(_quantize(x, decimals, ROUND_HALF_UP))


def _usable(pred: float | None) -> bool:
    return pred is not None and math.isfinite(pred) and abs(pred) < MAX_ABS


def _same_at_precision(pred: Decimal, gold: float, decimals: int) -> bool:
    return (_quantize(pred, decimals, ROUND_HALF_UP)
            == _quantize(gold, decimals, ROUND_HALF_UP))


def _as_percent(pred: float) -> Decimal:
    """0.157 -> 15.7 exactly (binary 0.0515 * 100 is 5.1499999999999995)."""
    return _dec(pred).scaleb(2)


def _within(pred: float, gold: float, tol: float, unit: str) -> bool:
    if abs(pred - gold) <= tol * (1 + 1e-9):
        return True
    return unit == "percent" and abs(float(_as_percent(pred)) - gold) <= tol * (1 + 1e-9)


def relaxed_match(pred: float | None, gold: float, decimals: int | None, unit: str) -> bool:
    """The GRPO reward. Right value at the requested precision, in any form."""
    if not _usable(pred):
        return False
    if decimals is None:
        return _within(pred, gold, FINQA_REL_TOL * abs(gold), unit)
    if _same_at_precision(_dec(pred), gold, decimals):
        return True
    # A percentage written as a fraction: 0.157 for 15.7%.
    return unit == "percent" and _same_at_precision(_as_percent(pred), gold, decimals)


def strict_match(pred: float | None, gold_rounded: float, decimals: int) -> bool:
    """Right value in the requested form: no more decimals than asked for, and a
    percent as a percent."""
    if not _usable(pred):
        return False
    q = _quantize(pred, decimals, ROUND_HALF_UP)
    return q == _dec(pred) and q == _quantize(gold_rounded, decimals, ROUND_HALF_UP)


def old_band_match(pred: float | None, gold: float, decimals: int | None, unit: str) -> bool:
    """The discarded v1 reward, exactly: within max(1% of the gold, half a unit
    of the requested precision) of the exact gold, either form for percents.
    Reported only, so results can be compared with the discarded first run.
    Every correctly rounded answer passes it (it is within half a unit of the
    gold); an answer with extra decimals can pass relaxed and fail it."""
    if not _usable(pred):
        return False
    half_unit = 0.5 * 10.0 ** -decimals if decimals is not None else 0.0
    return _within(pred, gold, max(OLD_REL_TOL * abs(gold), half_unit), unit)


def _truncation_error(pred: float, gold: float, decimals: int, unit: str, text: str) -> bool:
    """True if the completion shows an intermediate value that rounds to the gold
    at the requested precision, and the answer is that value truncated. The
    fraction form (0.2954 for 29.54%) counts only on percentage questions."""
    target = _quantize(gold, decimals, ROUND_HALF_UP)
    p = _dec(pred)
    for m in _NUMBER.finditer(_clean(text)):
        v = parse_number(m.group(0))
        if v is None or not _usable(v):
            continue
        for x in (_dec(v), _as_percent(v)) if unit == "percent" else (_dec(v),):
            if (-x.as_tuple().exponent > decimals
                    and _quantize(x, decimals, ROUND_HALF_UP) == target
                    and _quantize(x, decimals, ROUND_DOWN) == p):
                return True
    return False


def _decimal_dropped(pred: float, gold: float, decimals: int | None) -> bool:
    """The gold's own digits written without the decimal point: 15.71 -> 1571
    (or 157 for one decimal). At least as many digits as were asked for, and no
    padding zeros the gold does not have (15000 for 1.5 is a scale error)."""
    if pred == 0 or pred != int(pred) or decimals == 0:
        return False
    low = 1 if decimals is None else decimals
    top = 4 if decimals is None else decimals + 2
    for j in range(low, top + 1):
        q = _quantize(gold, j, ROUND_HALF_UP)
        if j > low and q == _quantize(gold, j - 1, ROUND_HALF_UP):
            break  # the gold has no more digits
        if q.scaleb(j) == _dec(pred):
            return True
    return False


def classify_failure(parsed: Parsed, gold: float, distractors: dict[str, list[float]],
                     decimals: int | None, unit: str, truncated: bool = False,
                     text: str = "") -> str:
    """Category of a wrong answer. Call only when relaxed_match is False."""
    if parsed.status != "ok":
        return "truncated" if truncated else "format"
    pred = parsed.value
    if not _usable(pred):
        return "other"
    if pred != 0 and relaxed_match(-pred, gold, decimals, unit):
        return "sign"
    # Rounding needs evidence in the completion itself (an unrounded value that
    # rounds to the gold, written truncated), so it can go before the stored
    # wrong answers without swallowing them.
    if decimals is not None and _truncation_error(pred, gold, decimals, unit, text):
        return "rounding"
    hits = {
        category
        for category, values in distractors.items()
        for v in values
        if relaxed_match(pred, v, decimals, unit="value")
    }
    if len(hits) == 1:
        return hits.pop()
    if len(hits) > 1:
        return "ambiguous"
    if _decimal_dropped(pred, gold, decimals):
        return "decimal_dropped"
    # Close but wrong digits: inside the old 1% / half-unit band. On the base
    # model these are mostly imprecise long division (19,590 / 46,457 written
    # as 0.4214 instead of 0.4217).
    if old_band_match(pred, gold, decimals, unit):
        return "near_miss"
    return "other"


def score(text: str, gold: float, gold_rounded: float, decimals: int | None, unit: str,
          distractors: dict[str, list[float]] | None = None, truncated: bool = False) -> dict:
    """Everything evaluation records about one completion."""
    parsed = extract_answer(text)
    pred = parsed.value
    # "0.157%" says 0.157 percent: the fraction reading (15.7%) is ruled out.
    unit = "value" if parsed.percent_sign and unit == "percent" else unit
    relaxed = relaxed_match(pred, gold, decimals, unit)
    if decimals is None and not relaxed and _usable(pred):
        # FinQA: the benchmark's own published (rounded) answer is also right.
        relaxed = abs(pred - gold_rounded) <= 1e-9 * max(1.0, abs(gold_rounded))
    strict = strict_match(pred, gold_rounded, decimals) if decimals is not None else None
    failure = None if relaxed else classify_failure(parsed, gold, distractors or {}, decimals,
                                                    unit, truncated, text)
    return {
        "pred": pred if _usable(pred) else None,
        "parse_status": parsed.status,
        "relaxed": relaxed,
        "strict": strict,
        "old_band": old_band_match(pred, gold, decimals, unit),
        "failure": failure,
    }
