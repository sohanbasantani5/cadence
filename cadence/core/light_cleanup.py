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


def _plausible_correction(tokens: list[str], index: int, trigger: str, length: int) -> bool:
    """Weak triggers need evidence that a replacement really follows."""
    if trigger not in _WEAK_TRIGGERS:
        return True
    before = _core(tokens[index - 1])
    after_raw = tokens[index + length]
    after = _core(after_raw)
    if not after:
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
        del tokens[i - 1:i + length]
        _collapse_stutters(tokens, i - 2)
        words = [_core(t) for t in tokens]
        i = max(0, i - 1)
    return tokens


def _remove_fillers(tokens: list[str]) -> list[str]:
    kept = [t for t in tokens if _core(t) not in _FILLERS or t[:1].isdigit()]
    _collapse_stutters(kept)
    return kept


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


def _capitalize(text: str) -> str:
    for index, char in enumerate(text):
        if char.isalpha():
            text = text[:index] + char.upper() + text[index + 1:]
            break
    text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r"\bi\b", "I", text)
    return text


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
    result = " ".join(tokens)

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
    return " ".join(result.split())
