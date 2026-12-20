"""Port of Genesis3 ``src/utils/ttsLanguageOptimizer/opaqueIdentifiers.ts`` (Genesis3 ``main`` at
``cf935b642``, 2026-12-20; Bug 970).

Shortens what nobody can use by ear. In automatic speech the long opaque part of an identifier (a
UUID, a 17-digit order number, a hash, an API key, the time stamp of a camera file) is spoken as its
short start and a trailing-off word of the bound language ("eins zwei drei und so weiter"), and the
four digits behind a card mask ("•••• 5465") are read one by one with the mask silent.

OmniVoice uses it only where Genesis3's table speech does: on a table narration, after the numeric
anchor check and before the deterministic floor (``reduceOpaqueIdentifiersForTts(narration, language,
{ abbreviateLong: true })``). The plain deterministic text optimization does not call it, as before.

Contracts kept from TS: structure and alphabet properties only, no word list; the two written words
come from the bound language (de/en/uk), without one nothing changes; linear time; pure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import regex

from .jsre import js, js_replace, js_trim

DIGIT_WORDS: dict[str, tuple[str, ...]] = {
    "de": ("null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"),
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "uk": ("нуль", "один", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять"),
}
TRAILING_OFF: dict[str, str] = {"de": "und so weiter", "en": "and so on", "uk": "і так далі"}


@dataclass
class OpaqueIdentifierReduction:
    text: str
    # Long identifiers spoken as their start.
    abbreviated: int = 0
    # Masked numbers whose digits are read one by one.
    masked_numbers: int = 0
    # What this step wrote, piece by piece.
    written: list[str] = field(default_factory=list)


# A span: ASCII letter and digit atoms joined by single hyphens or underscores.
_SPAN_PATTERN = js(
    r"(?<![\p{L}\p{N}_+@-]|\d[.,](?=\d))[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*(?![\p{L}\p{N}_@-]|[.,]\d)", "gu"
)
# The card mask: groups of four stars or four "x", or of two or more bullets, then four digits.
_MASKED_NUMBER_PATTERN = js(
    r"(?:(?<![\p{L}\p{N}•●])[•●]{2,}|(?<![\p{L}\p{N}*])\*{4}|(?<![\p{L}\p{N}])[xX]{4})"
    r"(?:[ \t-](?:[•●]{2,}|\*{4}|[xX]{4}))*[ \t-]?(\d{4})(?![\p{L}\p{N}]|[.,]\d)",
    "gu",
)
_COMPACT_IBAN_PATTERN = js(r"^[A-Z]{2}\d{2}(?:[A-Z0-9]{4}){2,7}[A-Z0-9]{0,4}$", "")
_DATE_LED_STAMP_PATTERN = js(r"^(?:\d{4}-\d{2}-\d{2}T|\d{8}T\d{4})", "")
_FORMULA_PATTERN = js(r"^(?:[A-Z][a-z]?\d{0,3})+$", "")
UUID_ATOM_LENGTHS = (8, 4, 4, 4, 12)
_GLUED_EXTENSION_PATTERN = js(
    r"^(?:\.(?:[a-z][a-z0-9]{1,4}|[A-Z][A-Z0-9]{1,4})){1,2}(?![\p{L}\p{N}_-]|\.[\p{L}\p{N}])", "u"
)
_DOTTED_PARTS_BEFORE_PATTERN = js(r"(?<![\p{L}\p{N}_.-])(?:(?=[A-Za-z_-]*\d)[A-Za-z0-9_-]{10,}\.)+$", "u")
_DOTTED_PARTS_AFTER_PATTERN = js(r"^(?:\.(?=[A-Za-z_-]*\d)[A-Za-z0-9_-]{10,})+(?![\p{L}\p{N}_-])", "u")
_BASE64_PADDING_PATTERN = js(r"^={1,2}(?![\p{L}\p{N}])", "u")
_OPENING_LETTERS_PATTERN = js(r"^[A-Za-z]{3,}(?=\d)", "")
_CASE_CHANGE_PATTERN = js(r"[a-z](?=[A-Z])", "g")
_LOWER_HEX_PATTERN = js(r"^[0-9a-f]+$", "")
_ANY_HEX_PATTERN = js(r"^[0-9a-fA-F]+$", "")
_YEAR_PATTERN = js(r"^(?:19|20)\d\d$", "")
_ATOM_SPLIT = regex.compile(r"[-_]")
_FIRST_GLYPHS_SPLIT = regex.compile(r"[-_.]")
DOTTED_PARTS_WINDOW = 400

DIGIT_CHAIN_MIN_DIGITS = 16
DIGIT_CHAIN_MIN_GROUPS = 3
DIGIT_CHAIN_MAX_GROUPS = 5
DIGIT_CHAIN_LONG_GROUP = 5
MIXED_ATOM_MIN_GLYPHS = 16
MIXED_ATOM_MIN_SWITCHES = 4
MIXED_ATOM_MIN_DIGITS = 6
HEX_ATOM_MIN_GLYPHS = 9
HEX_ATOM_MIN_DIGITS = 2
HEX_ATOM_MIN_SWITCHES = 2
RUN_MIN_MASS = 16
DENSE_ATOM_MIN_DIGITS = 3
START_GLYPHS = 4


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_ascii_letter(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


@dataclass
class _Atom:
    text: str
    kind: str  # 'digits' | 'letters' | 'mixed'
    start: int


def _kind_of(atom: str) -> str:
    has_digit = any(_is_digit(ch) for ch in atom)
    has_letter = any(_is_ascii_letter(ch) for ch in atom)
    if has_digit and has_letter:
        return "mixed"
    return "digits" if has_digit else "letters"


def _digit_count(text: str) -> int:
    return sum(1 for ch in text if _is_digit(ch))


def _switch_count(atom: str) -> int:
    """The changes between a letter and a digit inside one atom."""
    return sum(1 for index in range(1, len(atom)) if _is_digit(atom[index]) != _is_digit(atom[index - 1]))


def _is_opaque_atom(atom: str) -> bool:
    """One atom that is opaque by itself: a long mixed code or a hash."""
    if _kind_of(atom) != "mixed" or _FORMULA_PATTERN.test(atom):
        return False
    if len(atom) >= MIXED_ATOM_MIN_GLYPHS and (
        _switch_count(atom) >= MIXED_ATOM_MIN_SWITCHES or _digit_count(atom) >= MIXED_ATOM_MIN_DIGITS
    ):
        return True
    return (
        _LOWER_HEX_PATTERN.test(atom)
        and len(atom) >= HEX_ATOM_MIN_GLYPHS
        and _digit_count(atom) >= HEX_ATOM_MIN_DIGITS
        and _switch_count(atom) >= HEX_ATOM_MIN_SWITCHES
    )


def _opaque_mass(atom: _Atom) -> int:
    """What one atom adds to the mass of a run."""
    if atom.kind == "letters":
        return 0
    digits = _digit_count(atom.text)
    if atom.kind == "digits":
        return 0 if digits <= 2 or _YEAR_PATTERN.test(atom.text) else digits
    return len(atom.text) if digits >= DENSE_ATOM_MIN_DIGITS and digits * 4 >= len(atom.text) else digits


def _is_long_digit_chain(span: str, atoms: list[_Atom]) -> bool:
    """Whether a span of digit groups alone is one long number."""
    if "_" in span or _digit_count(span) < DIGIT_CHAIN_MIN_DIGITS:
        return False
    if len(atoms) == 1:
        return True
    if len(atoms) < DIGIT_CHAIN_MIN_GROUPS or len(atoms) > DIGIT_CHAIN_MAX_GROUPS:
        return False
    lengths = [len(atom.text) for atom in atoms]
    return any(length != lengths[0] for length in lengths) and max(lengths) >= DIGIT_CHAIN_LONG_GROUP


def _split_atoms(span: str) -> list[_Atom]:
    atoms: list[_Atom] = []
    start = 0
    for text in _ATOM_SPLIT.split(span):
        atoms.append(_Atom(text, _kind_of(text), start))
        start += len(text) + 1
    return atoms


def _opaque_ranges(span: str) -> list[tuple[int, int]]:
    """The opaque parts of one span as ranges of atoms [first, last]; never a letters-only atom."""
    if _COMPACT_IBAN_PATTERN.test(_ATOM_SPLIT.sub("", span).upper()) or _DATE_LED_STAMP_PATTERN.test(span):
        return []
    atoms = _split_atoms(span)
    if all(atom.kind == "digits" for atom in atoms):
        return [(0, len(atoms) - 1)] if _is_long_digit_chain(span, atoms) else []
    ranges: list[tuple[int, int]] = []

    def uuid_at(first: int) -> bool:
        for offset, length in enumerate(UUID_ATOM_LENGTHS):
            if first + offset >= len(atoms):
                return False
            atom = atoms[first + offset]
            if len(atom.text) != length or not _ANY_HEX_PATTERN.test(atom.text):
                return False
            if offset != 0 and span[atom.start - 1] != "-":
                return False
        return True

    in_uuid = [False] * len(atoms)
    first = 0
    while first + len(UUID_ATOM_LENGTHS) <= len(atoms):
        if uuid_at(first):
            for offset in range(len(UUID_ATOM_LENGTHS)):
                in_uuid[first + offset] = True
        first += 1

    def in_run(at: int) -> bool:
        return in_uuid[at] or atoms[at].kind != "letters"

    index = 0
    while index < len(atoms):
        if not in_run(index):
            index += 1
            continue
        last = index
        while last + 1 < len(atoms) and in_run(last + 1):
            last += 1
        run = atoms[index : last + 1]
        mass = sum(_opaque_mass(atom) for atom in run)
        holds_uuid = any(in_uuid[index : last + 1])
        if holds_uuid or any(_is_opaque_atom(atom.text) for atom in run) or (len(run) >= 2 and mass >= RUN_MIN_MASS):
            ranges.append((index, last))
        index = last + 1
    return ranges


def is_long_opaque_identifier(span: str) -> bool:
    """Whether one span holds a long opaque identifier (exported for the threshold tests)."""
    return len(_opaque_ranges(span)) > 0


def _spell_glyphs(glyphs: str, language: str) -> str:
    """Digits as digit words, letters as capitals; a run of letters is joined with hyphens (Bug 964)."""
    parts: list[str] = []
    letters: list[str] = []

    def close_letters() -> None:
        nonlocal letters
        if letters:
            parts.append("-".join(letters))
        letters = []

    for glyph in glyphs:
        if _is_digit(glyph):
            close_letters()
            parts.append(DIGIT_WORDS[language][int(glyph)])
        else:
            letters.append(glyph.upper())
    close_letters()
    return " ".join(parts)


def _speak_start(first: str, language: str) -> str:
    """The short start of an opaque part that opens its span."""
    opening = _OPENING_LETTERS_PATTERN.search(first)
    opening_letters = opening.group(0) if opening else None
    if (
        opening_letters
        and not _LOWER_HEX_PATTERN.test(first)
        and len(_CASE_CHANGE_PATTERN.match_all(opening_letters)) <= 2
    ):
        return opening_letters
    head = first if _kind_of(first) == "digits" and 2 <= len(first) <= START_GLYPHS else first[:START_GLYPHS]
    return _spell_glyphs(head, language)


def _abbreviate_long_identifiers(text: str, language: str, written: list[str]) -> tuple[str, int]:
    trail = TRAILING_OFF[language]
    out = ""
    cursor = 0
    abbreviated = 0
    for match in _SPAN_PATTERN.finditer(text):
        span_start = match.start()
        span = match.group(0)
        if span_start < cursor:
            continue
        ranges = _opaque_ranges(span)
        if not ranges:
            continue
        atoms = _split_atoms(span)
        whole_span = len(ranges) == 1 and ranges[0][0] == 0 and ranges[0][1] == len(atoms) - 1
        start_at = span_start
        end_at = span_start + len(span)
        if whole_span:
            # The parts of a signed token around the value, and the hash sign of "#305-…".
            before_match = _DOTTED_PARTS_BEFORE_PATTERN.search(
                text[max(cursor, span_start - DOTTED_PARTS_WINDOW) : span_start]
            )
            before = before_match.group(0) if before_match else ""
            start_at -= len(before)
            after_match = _DOTTED_PARTS_AFTER_PATTERN.search(text[end_at : end_at + DOTTED_PARTS_WINDOW])
            end_at += len(after_match.group(0)) if after_match else 0
            if start_at - 1 >= 0 and text[start_at - 1] == "#" and start_at - 1 >= cursor:
                start_at -= 1
        out += text[cursor:start_at]
        if whole_span and start_at < span_start:
            first_glyphs = text[(start_at + 1 if text[start_at] == "#" else start_at) : span_start + len(span)]
        else:
            first_glyphs = span
        position = 0
        for first, last in ranges:
            range_start = atoms[first].start
            range_end = atoms[last].start + len(atoms[last].text)
            if first == 0:
                start = _speak_start(_FIRST_GLYPHS_SPLIT.split(first_glyphs)[0] if whole_span else atoms[0].text, language)
                piece = f"{start} {trail}"
                out += piece
                written.append(piece)
            else:
                # The words before it stay; the joiner in front of the value becomes the blank.
                out += f"{span[position : range_start - 1]} {trail}"
                written.append(trail)
            abbreviated += 1
            position = range_end
        out += span[position:]
        cursor = end_at
        if ranges[-1][1] == len(atoms) - 1:
            # The value ends the span: base64 padding goes with it, and so does a glued extension,
            # but not behind a number ("…1234567.ist verschickt" is the next sentence).
            padding = _BASE64_PADDING_PATTERN.search(text[cursor:])
            cursor += len(padding.group(0)) if padding else 0
            if not all(atom.kind == "digits" for atom in atoms):
                extension = _GLUED_EXTENSION_PATTERN.search(text[cursor:])
                cursor += len(extension.group(0)) if extension else 0
    return out + text[cursor:], abbreviated


def reduce_opaque_identifiers_for_tts(
    text: str, language: Optional[str], *, abbreviate_long: bool = False
) -> OpaqueIdentifierReduction:
    """``reduceOpaqueIdentifiersForTts``. ``language``: the bound speech language; anything but
    German, English or Ukrainian leaves the text as it is. ``abbreviate_long``: automatic speech, long
    identifiers are shortened; without it only the masked numbers are read."""
    source = text or ""
    bound = (language or "").strip().lower()[:2]
    if not js_trim(source) or bound not in ("de", "en", "uk"):
        return OpaqueIdentifierReduction(source)
    written: list[str] = []
    masked_numbers = 0

    def read_mask(_match: str, digits: str, *_rest) -> str:
        nonlocal masked_numbers
        masked_numbers += 1
        piece = _spell_glyphs(digits, bound)
        written.append(piece)
        return piece

    next_text = js_replace(_MASKED_NUMBER_PATTERN, source, read_mask)
    abbreviated = 0
    if abbreviate_long:
        next_text, abbreviated = _abbreviate_long_identifiers(next_text, bound, written)
    return OpaqueIdentifierReduction(next_text, abbreviated, masked_numbers, written)
