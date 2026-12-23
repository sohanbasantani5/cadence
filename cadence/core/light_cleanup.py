"""Instant deterministic Light cleanup (no LLM, < 5 ms).

The default cleanup path: conservative filler/backtrack removal, dictionary and
phonetic fixes, then mechanical punctuation and capitalization only. It never
paraphrases, reorders substantive words, or answers the transcript as if it were
an instruction.
"""

from __future__ import annotations

import re

# Strong triggers are unambiguous self-corrections. Weak ones are common in
# ordinary emphasis ("it's actually good"), so they need extra evidence.
_STRONG_TRIGGERS = ("no wait", "i mean", "scratch that", "correction", "let me rephrase")
_WEAK_TRIGGERS = ("actually", "sorry", "rather")
_TRIGGERS = tuple(sorted(_STRONG_TRIGGERS + _WEAK_TRIGGERS, key=lambda t: -len(t.split())))

_FILLERS = frozenset({"um", "uh", "er", "ah", "erm", "hmm", "mm"})
# Words safely collapsed when a stutter or a correction seam duplicates them.
_STUTTER_WORDS = frozenset(
    {"the", "a", "an", "i", "you", "we", "they", "he", "she", "it", "to", "of",
     "and", "is", "was", "in", "on", "at", "for", "that", "this", "my", "your"}
)
_REPLACEMENT_STARTERS = frozenset(
    {"to", "at", "on", "in", "for", "with", "from", "by", "about", "into", "over"}
)

_CLI_START = re.compile(
    r"^(npm|npx|pnpm|yarn|git|pip|python|pytest|node|cargo|docker|cd|ls|dir|mkdir|cat|"
    r"powershell|bash|curl|localhost|venv|sudo|ssh|brew|code)\b",
    re.IGNORECASE,
)


_NON_WORD = re.compile(r"[^\w']")


def _core(token: str) -> str:
    return _NON_WORD.sub("", token).lower()


def _match_trigger(words: list[str], index: int) -> tuple[str, int] | None:
    for trigger in _TRIGGERS:
        parts = trigger.split()
        if words[index:index + len(parts)] == parts:
            return trigger, len(parts)
    return None


# "I am sorry for being late", "I'm so sorry about that", "I am actually on my way": the weak trigger is
# ordinary speech here, never a self-correction, so nothing before it may be deleted.
_NOT_A_CORRECTION_BEFORE = frozenset({
    "am", "i'm", "im", "is", "are", "was", "were", "be", "been", "being", "feel", "felt", "so", "very",
    "really", "truly", "terribly", "extremely", "quite", "not", "it's", "that's", "we're", "you're", "they're",
})
_NOT_A_CORRECTION_AFTER = frozenset({"for", "about", "that", "if", "but"})


def _plausible_correction(tokens: list[str], index: int, trigger: str, length: int) -> bool:
    """Weak triggers need evidence that a replacement really follows."""
    if trigger not in _WEAK_TRIGGERS:
        return True
    before = _core(tokens[index - 1])
    after_raw = tokens[index + length]
    after = _core(after_raw)
    if not after:
        return False
    if before in _NOT_A_CORRECTION_BEFORE or after in _NOT_A_CORRECTION_AFTER:
        return False
    if before.isdigit() or after.isdigit():
        return True
    if after in _REPLACEMENT_STARTERS:
        return True
    if after_raw[:1].isupper() and tokens[index - 1][:1].isupper():
        return True
    return False


def _collapse_stutters(tokens: list[str], start: int = 0) -> None:
    i = max(0, start)
    while i < len(tokens) - 1:
        a, b = _core(tokens[i]), _core(tokens[i + 1])
        if a and a == b and a in _STUTTER_WORDS:
            del tokens[i + 1]
        else:
            i += 1


def _resolve_corrections(tokens: list[str]) -> list[str]:
    words = [_core(t) for t in tokens]
    i = 0
    while i < len(tokens):
        match = _match_trigger(words, i)
        if match is None:
            i += 1
            continue
        trigger, length = match
        # Need something to discard before it and a replacement after it.
        if i == 0 or i + length >= len(tokens) or not _plausible_correction(tokens, i, trigger, length):
            i += length
            continue
        # "4,00,000 sorry 4,50,000": both figures are the user's own words; keep both (user decision).
        figure_after = next((t for t in tokens[i + length:i + length + 8] if any(c.isdigit() for c in t)), "")
        if (trigger == "sorry" and any(c.isdigit() for c in tokens[i - 1])
                and figure_after and figure_after != tokens[i - 1]):
            i += length
            continue
        del tokens[i - 1:i + length]
        _collapse_stutters(tokens, i - 2)
        words = [_core(t) for t in tokens]
        i = max(0, i - 1)
    return tokens


def _collapse_phrases(tokens: list[str]) -> None:
    """Drop an immediately repeated 2-4 word phrase ("send it on send it on Thursday").

    This is what a spoken self-correction leaves behind once "Tuesday, no wait" is removed.
    Single-word repeats ("very very good") are left alone, and so is a repeat that follows a
    sentence end ("I think so. I think so."), which may be deliberate.
    """
    i = 0
    while i < len(tokens):
        for n in (4, 3, 2):
            if i + 2 * n > len(tokens) or tokens[i + n - 1][-1:] in ".!?":
                continue
            first = [_core(t) for t in tokens[i:i + n]]
            if all(first) and first == [_core(t) for t in tokens[i + n:i + 2 * n]]:
                del tokens[i + n:i + 2 * n]
                break
        else:
            i += 1


_RESTART_GLUE = frozenset({"sorry", "no", "wait", "mean", "i", "um", "uh", "oh", "okay", "ok"})
_RESTART_BLOCKERS = frozenset({"and", "but", "or", "then", "so", "because", "also", "while", "when"})


def _different_figures(tokens: list[str], i: int, j: int, n: int) -> bool:
    """True when the two tries end in different digit figures (e.g. 4,00,000 vs 4,50,000). The user
    wants both kept in that case, so the restart rule must not drop the first one."""
    first = [t for t in tokens[i:i + 2 * n] if any(c.isdigit() for c in t)]
    second = [t for t in tokens[j:j + 2 * n] if any(c.isdigit() for c in t)]
    return bool(first) and bool(second) and first[0] != second[0]


def _different_figures(tokens: list[str], i: int, j: int, n: int) -> bool:
    """True when the two tries end in different digit figures (e.g. 4,00,000 vs 4,50,000). The user
    wants both kept in that case, so the restart rule must not drop the first one."""
    first = [t for t in tokens[i:i + 2 * n] if any(c.isdigit() for c in t)]
    second = [t for t in tokens[j:j + 2 * n] if any(c.isdigit() for c in t)]
    return bool(first) and bool(second) and first[0] != second[0]


def _collapse_restarts(tokens: list[str]) -> None:
    """A restart keeps only its second try: "the budget is four lakh 20 sorry the budget is four lakh
    fifty thousand" -> "the budget is four lakh fifty thousand".

    Needs the same 3+ words to start over within one sentence, with at most 4 other words in the
    abandoned try plus optional glue ("sorry", "no", "I mean"). A conjunction in between ("I think it is
    good and I think it is fine") means two real clauses, never a restart.
    """
    words = [_core(t) for t in tokens]
    ends = [t[-1:] in ".!?" for t in tokens]  # does this token end a sentence?
    i = 0
    while i < len(tokens):
        restarted = False
        # Cheap exit: a restart needs the opening 3 words to come back within the next ~13 tokens.
        window = words[i + 3:i + 16]
        if len(window) >= 4 and words[i] and words[i] in window:
            for n in (5, 4, 3):
                head = words[i:i + n]
                if len(head) < n or not all(head) or any(ends[i:i + n - 1]):
                    continue
                for gap in range(1, 9):
                    j = i + n + gap
                    if j + n > len(tokens):
                        break
                    between = words[i + n:j]
                    if any(ends[i:j]) or any(w in _RESTART_BLOCKERS for w in between):
                        break
                    if sum(w not in _RESTART_GLUE for w in between) > 4:
                        break
                    if words[j:j + n] == head and not _different_figures(tokens, i, j, n):
                        del tokens[i:j]  # drop the abandoned try and the glue
                        del words[i:j]
                        del ends[i:j]
                        restarted = True
                        break
                if restarted:
                    break
        if not restarted:
            i += 1


def _remove_fillers(tokens: list[str]) -> list[str]:
    kept = [t for t in tokens if _core(t) not in _FILLERS or t[:1].isdigit()]
    _collapse_stutters(kept)
    _collapse_phrases(kept)
    _collapse_restarts(kept)
    return kept


# ---- spoken numbers -> digits (dates, lakh/crore amounts, percent) --------------------------
_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_ORD_ONES = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth".split())}
_ORD_TENS = {"twentieth": 20, "thirtieth": 30}
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_UNIT_WORDS = "one|two|three|four|five|six|seven|eight|nine"
_NUM = (
    rf"(?:(?:{'|'.join(_TENS)})(?:[ -](?:{_UNIT_WORDS}))?|{'|'.join(sorted(_ONES, key=len, reverse=True))}|\d{{1,3}})"
)
_ORD = (
    rf"(?:(?:twenty|thirty)[ -](?:{'|'.join(list(_ORD_ONES)[:9])})|{'|'.join(sorted(_ORD_ONES, key=len, reverse=True))}"
    rf"|twentieth|thirtieth)"
)
_DATE_WORDS = re.compile(rf"\b({_ORD})\s+of\s+({_MONTHS})\b", re.IGNORECASE)
_DATE_DIGITS = re.compile(rf"\b(\d{{1,2}}(?:st|nd|rd|th))\s+of\s+({_MONTHS})\b", re.IGNORECASE)
_AMOUNT = re.compile(
    rf"\b({_NUM})\s+(crore|lakh|thousand)\b(?:\s+({_NUM})\s+(lakh|thousand)\b)?(?:\s+(?:rupees?|rs\.?))?",
    re.IGNORECASE,
)
_PERCENT = re.compile(rf"\b({_NUM})\s+(?:percent|per cent)\b", re.IGNORECASE)
# "day one", "step three", "chapter twelve", "take two": a label + a number word is a number.
# "one of my friends" never matches because the anchor word has to come right before the number.
_LABEL_NUMBER = re.compile(
    rf"\b(day|days|step|chapter|part|episode|scene|take|version|level|week|round|phase|lesson|module|"
    rf"session|slide|page|track|shot|clip|reel|video|figure|table|option|sprint|season)\s+({_NUM})\b(?!\s*(?:of|thousand|lakh|crore|point|hundred)\b)",
    re.IGNORECASE,
)
_SCALE = {"crore": 10_000_000, "lakh": 100_000, "thousand": 1_000}


def _parse_num(text: str) -> int:
    parts = re.split(r"[ -]", text.lower().strip())
    if parts[0].isdigit():
        return int(parts[0])
    return sum(_TENS.get(p, _ONES.get(p, 0)) for p in parts)


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _indian_grouping(n: int) -> str:
    """450000 -> '4,50,000' (last three digits, then pairs)."""
    digits = str(n)
    if len(digits) <= 3:
        return digits
    head, tail, groups = digits[:-3], digits[-3:], []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + groups + [tail])


def _date_from_words(match: re.Match) -> str:
    parts = re.split(r"[ -]", match.group(1).lower())
    n = sum(_ORD_TENS.get(p) or _ORD_ONES.get(p) or _TENS.get(p, 0) for p in parts)
    return f"{_ordinal(n)} of {match.group(2).capitalize()}" if 1 <= n <= 31 else match.group(0)


def _amount(match: re.Match) -> str:
    text = match.group(0)
    rupees = bool(re.search(r"\b(?:rupees?|rs)\b", text, re.IGNORECASE))
    unit, unit2 = match.group(2).lower(), (match.group(4) or "").lower()
    if unit == "thousand" and not rupees:
        return text  # "fifty thousand people" stays words; only money gets a symbol
    total = _parse_num(match.group(1)) * _SCALE[unit]
    if match.group(3):
        if (unit, unit2) not in {("crore", "lakh"), ("lakh", "thousand")}:
            return text
        total += _parse_num(match.group(3)) * _SCALE[unit2]
    return ("₹" if rupees else "") + _indian_grouping(total)


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
_ORDINAL_TOKEN = re.compile(rf"\b({'|'.join(_ORDINALS)})\b[,.:;]?", re.IGNORECASE)
_MAX_ITEM_CHARS = 600  # the next ordinal must follow within this distance, or it is not the same list


def _ordinal_chain(matches: list[re.Match], start: int) -> list[re.Match]:
    """Ordinals in order from ``matches[start]`` on ("second, third, fourth..."), each close to the last."""
    chain = [matches[start]]
    first = _ORDINALS.index(matches[start].group(1).lower())
    for m in matches[start + 1:]:
        nxt = first + len(chain)
        if nxt >= len(_ORDINALS):
            break
        if m.group(1).lower() == _ORDINALS[nxt] and m.start() - chain[-1].end() <= _MAX_ITEM_CHARS:
            chain.append(m)
    return chain


def _sentence(text: str) -> str:
    text = text.strip(" ,;:-")
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def format_spoken_lists(text: str) -> str:
    """"first ... second ... third ..." (at least three, in order) -> a numbered list.

    The list may start at any ordinal and keeps the spoken numbers ("second, third, fourth" ->
    2. 3. 4.), since people often skip "first". One or two ordinals ("fix the speed first, then the
    accuracy") are ordinary speech and are never touched. The ordinal words are consumed, so a "second." that Whisper glued to the end of the
    previous sentence lands on the right line. Text after the last item's first sentence follows
    the list as a normal paragraph.
    """
    matches = list(_ORDINAL_TOKEN.finditer(text))
    best: list[re.Match] = []
    for k in range(len(matches)):
        chain = _ordinal_chain(matches, k)
        if len(chain) > len(best):  # the longest run wins; on a tie the earlier one is kept
            best = chain
    if len(best) < 3:
        return text
    items, rest = [], ""
    start_number = _ORDINALS.index(best[0].group(1).lower()) + 1
    for n, m in enumerate(best):
        if n + 1 < len(best):
            body = text[m.end():best[n + 1].start()]
        else:
            body = text[m.end():]
            end = re.search(r"[.!?](?:\s|$)", body)
            if end:
                body, rest = body[:end.end()], body[end.end():].strip()
        item = _sentence(body)
        if not item:
            return text  # an empty item: this is not a list
        items.append(f"{start_number + n}. {item}")
    lead = _sentence(text[:best[0].start()])
    listing = "\n".join(([lead] if lead else []) + items)
    return listing + ("\n\n" + rest if rest else "")


_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)"
)
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_CURRENCY_SYMBOL = {"dollar": "$", "dollars": "$", "buck": "$", "bucks": "$", "euro": "\u20ac", "euros": "\u20ac",
                    "yen": "\u00a5", "rupee": "\u20b9", "rupees": "\u20b9"}
# "pounds" is deliberately absent: "five pounds of rice" is a weight, and a wrong "\u00a35" is worse than words.
_MONEY = re.compile(
    rf"\b(?:a\s+)?(?P<num>\d[\d,]*(?:\.\d+)?|{_NUMBER_WORD}(?:[ -](?:and\s+)?{_NUMBER_WORD})*)\s+"
    r"(?P<cur>dollars?|bucks?|euros?|yen|rupees?)\b",
    re.IGNORECASE,
)


def _words_to_int(words: str) -> int | None:
    total = current = 0
    for w in re.split(r"[ -]+", words.lower()):
        if w == "and":
            continue
        if w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in _SCALES:
            total += max(current, 1) * _SCALES[w]
            current = 0
        else:
            return None
    return total + current


def _money(match: re.Match) -> str:
    raw, cur = match.group("num"), match.group("cur").lower()
    if raw[0].isdigit():
        number = raw
    else:
        value = _words_to_int(raw)
        if value is None:
            return match.group(0)
        number = _indian_grouping(value) if cur.startswith("rupee") else f"{value:,}"
    return f"{_CURRENCY_SYMBOL[cur]}{number}"


def format_spoken_numbers(text: str) -> str:
    """Spoken dates, lakh/crore amounts and percents -> digits ("twenty third of december" ->
    "23rd of December", "four lakh fifty thousand rupees" -> "₹4,50,000", "fifty percent" -> "50%").

    Conservative on purpose: every pattern needs its own anchor word (of <month>, lakh/crore,
    rupees, percent), so ordinary speech like "one of them" is never touched.
    """
    text = _DATE_WORDS.sub(_date_from_words, text)
    text = _DATE_DIGITS.sub(lambda m: f"{m.group(1)} of {m.group(2).capitalize()}", text)
    text = _AMOUNT.sub(_amount, text)
    text = _MONEY.sub(_money, text)
    text = _PERCENT.sub(lambda m: f"{_parse_num(m.group(1))}%", text)
    return _LABEL_NUMBER.sub(lambda m: f"{m.group(1)} {_parse_num(m.group(2))}", text)


def _drop_soft_fillers(text: str) -> str:
    """Only comma-delimited 'you know' / 'like' go; bare ones stay (conservative)."""
    text = re.sub(r",\s*you know\s*,", ",", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*you know\s*,\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r",\s*like\s*,", ",", text, flags=re.IGNORECASE)
    return text


def _fix_spacing(text: str) -> str:
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


_PROPER_DAYS = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"january|february|april|june|july|september|october|november|december)\b"
)


def _capitalize(text: str) -> str:
    # Capitalise the first letter unless the text starts with a digit: "31st of March" must not
    # become "31St". A leading quote or bracket is skipped over, as before.
    text = re.sub(r"^([^A-Za-z0-9]*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text, count=1)
    text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r"\bi\b", "I", text)
    # Days and months are always proper nouns. "may", "march" and "august" are left alone:
    # they are also ordinary words.
    return _PROPER_DAYS.sub(lambda m: m.group(1).capitalize(), text)


def _looks_like_cli(text: str) -> bool:
    return bool(_CLI_START.match(text.strip()))


def _ensure_final_period(text: str, target_app: str) -> str:
    if not text or text[-1] in ".!?":
        return text
    if _looks_like_cli(text) or "terminal" in (target_app or "").lower():
        return text
    return text + "."


def light_clean(text: str, *, dictionary_words: list[str] | tuple[str, ...] = (), target_app: str = "") -> str:
    """Deterministic Light cleanup: fillers, explicit backtracks, dictionary, punctuation."""
    from cadence.core.cleaner import (  # lazy: cleaner imports this module
        _builtin_corrections,
        apply_phonetic_repairs,
        polish_cli,
        user_phonetic_rules,
    )

    normalized = " ".join((text or "").split())
    if not normalized:
        return ""

    normalized = _drop_soft_fillers(normalized)
    tokens = _resolve_corrections(normalized.split())
    tokens = _remove_fillers(tokens)
    result = format_spoken_lists(format_spoken_numbers(" ".join(tokens)))

    user_rules = user_phonetic_rules(list(dictionary_words))
    if user_rules:
        result = apply_phonetic_repairs(result, user_rules)
    result = apply_phonetic_repairs(result, _builtin_corrections())
    if user_rules:  # the user's own rules win over built-ins
        result = apply_phonetic_repairs(result, user_rules)

    result = _fix_spacing(result)
    result = _capitalize(result)
    result = _ensure_final_period(result, target_app)
    result = polish_cli(result, target_app)
    return "\n".join(" ".join(line.split()) for line in result.split("\n"))  # keep list/paragraph breaks
