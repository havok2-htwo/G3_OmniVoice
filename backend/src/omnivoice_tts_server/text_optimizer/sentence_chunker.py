"""Port of Genesis3 ``src/utils/ttsLanguageOptimizer/sentenceChunker.ts`` (main ``cf935b642``, 2026-12-20).

Only what the table speech needs: the block layer of the speculative stream asks the chunker whether
the prose line pushed last is still whole (``try_retract_line``, Bug 828: the line heads a table
without edge pipes), and the duplicate guard of the verbalize branch splits a narration into
sentences with it (``splitIntegritySentences``: ``minWords 1``, language ``null``, push then flush).

Ported: ``pushWithLineEnds``/``push``, ``tryExtract``, ``isConfirmedSentenceEnd``, ``isAbbreviation``
with the DE and EN abbreviation sets and ``exactAbbreviationSpellings`` (spokenAbbreviations.ts),
``flush``, ``flushKeepingIndentation``, ``takeLine`` and ``tryRetractLine``. Not ported: the lead
clause and lead word cuts of a stream's first chunk (``takeLeadingClause``, ``takeLeadingWords``);
OmniVoice has whole texts, no first chunk to speak early.

JavaScript semantics kept: ``\\s`` and ``trim`` are the ECMAScript whitespace set, ``\\d`` is ASCII,
an index before the start of the buffer is ``undefined`` (never a character).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .jsre import JS_WHITESPACE, js, js_trim
from .spoken_abbreviations import SPOKEN_ABBREVIATIONS_DE, SPOKEN_ABBREVIATIONS_EN, SPOKEN_ABBREVIATIONS_UK

COMMON_ABBREVIATIONS_DE = frozenset({
    'z.b.', 'd.h.', 'i.d.r.', 'u.a.', 'u.u.', 'u.ä.', 'v.a.', 'o.ä.', 'u.v.m.', 'uvm.',
    'bzw.', 'ggf.', 'ggfs.', 'ca.', 'etc.', 'usw.', 'inkl.', 'exkl.', 'evtl.', 'vgl.', 'sog.', 'bspw.',
    'zzgl.', 'mwst.', 'max.', 'min.', 'mind.', 'abs.', 'art.', 'jh.', 'pkt.', 'hbf.', 'str.',
    'dr.', 'hr.', 'fr.', 'prof.', 'mio.', 'mrd.', 'tsd.', 'nr.', 'st.', 'tel.',
    'jan.', 'feb.', 'mär.', 'mar.', 'apr.', 'jun.', 'jul.',
    'aug.', 'sep.', 'sept.', 'okt.', 'nov.', 'dez.',
})

COMMON_ABBREVIATIONS_EN = frozenset({
    'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'sr.', 'jr.', 'st.',
    'inc.', 'ltd.', 'co.', 'corp.', 'etc.', 'e.g.', 'i.e.', 'vs.', 'approx.', 'no.',
    'vol.', 'fig.', 'p.', 'pp.', 'dept.', 'est.', 'min.', 'max.', 'ave.', 'blvd.',
    'jan.', 'feb.', 'mar.', 'apr.', 'jun.', 'jul.',
    'aug.', 'sep.', 'sept.', 'oct.', 'nov.', 'dec.',
})

# spokenAbbreviations.ts, the chunker-only lists.
NO_SENTENCE_END_DE = ('med.', 'gem.', 'Zt.', 'Dipl.', 'Ing.')
NO_SENTENCE_END_EN = ('Dr.',)
NOT_BEFORE_NUMBER_DE = ('Mo.', 'Di.', 'Mi.', 'Do.', 'Sa.', 'Std.', 'Sek.', 'geb.', 'Tab.')
NOT_BEFORE_NUMBER_EN = ('Mon.', 'Tue.', 'Wed.', 'Thu.', 'Fri.', 'Sat.')


def _normalized_language(language: Optional[str]) -> str:
    return js_trim(str(language or '')).lower()


def _build_abbrev_set(language: Optional[str]) -> frozenset[str]:
    normalized = _normalized_language(language)
    if normalized.startswith('de'):
        return COMMON_ABBREVIATIONS_DE
    if normalized.startswith('en'):
        return COMMON_ABBREVIATIONS_EN
    return COMMON_ABBREVIATIONS_DE | COMMON_ABBREVIATIONS_EN


def _spellings_of(entries, kinds: tuple[str, ...]) -> list[str]:
    return [spelling for spelling, _spoken, kind in entries if kind in kinds]


@dataclass(frozen=True)
class ExactAbbreviationSpellings:
    never_sentence_end: frozenset[str]
    no_sentence_end_before_number: frozenset[str]


def exact_abbreviation_spellings(language: Optional[str]) -> ExactAbbreviationSpellings:
    """``exactAbbreviationSpellings``: an unknown language counts all."""
    normalized = _normalized_language(language)
    german = not normalized.startswith('en')
    english = not normalized.startswith('de')
    ukrainian = not normalized.startswith('de') and not normalized.startswith('en')
    never: list[str] = []
    if ukrainian:
        never += _spellings_of(SPOKEN_ABBREVIATIONS_UK, ('title', 'word'))
    if german:
        never += _spellings_of(SPOKEN_ABBREVIATIONS_DE, ('title', 'word')) + list(NO_SENTENCE_END_DE)
    if english:
        never += _spellings_of(SPOKEN_ABBREVIATIONS_EN, ('title', 'word')) + list(NO_SENTENCE_END_EN)
    before_number: list[str] = []
    if german:
        before_number += _spellings_of(SPOKEN_ABBREVIATIONS_DE, ('number',)) + list(NOT_BEFORE_NUMBER_DE)
    if english:
        before_number += _spellings_of(SPOKEN_ABBREVIATIONS_EN, ('number',)) + list(NOT_BEFORE_NUMBER_EN)
    return ExactAbbreviationSpellings(frozenset(never), frozenset(before_number))


@dataclass
class ChunkedSentence:
    text: str
    ends_line: bool


_LEADING_WHITESPACE = js(r"^\s*", "")
_WHITESPACE_RUN = js(r"\s+", "")
_PUNCT = js(r"[.!?]", "g")
_LETTER_OR_NUMBER = js(r"[\p{L}\p{N}]", "u")
_DIGIT = js(r"\d", "")
_DIGIT_AHEAD = js(r"^\s*\d", "")
_WORD_OR_DOT = js(r"[A-Za-zÀ-ſ0-9.]", "")
_SENTENCE_START_CHAR = js(r"[A-ZÄÖÜ0-9\"'“”„«»‹›(\[\-—]", "")
_CLOSING_TOKEN = js(r"[\s\"')\]\}»›“”]", "")
_SINGLE_LETTER = js(r"[A-Za-zÄÖÜäöü]", "")


def _leading_whitespace(text: str) -> str:
    match = _LEADING_WHITESPACE.match_at(text, 0)
    return match.group(0) if match else ''


def _without_leading_line_breaks(text: str) -> str:
    """Whitespace up to the last line break of a leading run goes; the indentation after it stays."""
    leading = _leading_whitespace(text)
    last_break = leading.rfind('\n')
    return text[last_break + 1:] if last_break >= 0 else text


def _trim_end(text: str) -> str:
    return text.rstrip(JS_WHITESPACE)


def _count_words(text: str) -> int:
    trimmed = js_trim(str(text or ''))
    if not trimmed:
        return 0
    return len(_WHITESPACE_RUN.split(trimmed))


def _char_at(text: str, index: int) -> Optional[str]:
    """``text[index]`` as JavaScript reads it: undefined outside the string."""
    return text[index] if 0 <= index < len(text) else None


def _test_char(pattern, char: Optional[str]) -> bool:
    # RegExp.test(undefined) tests the string "undefined"; every caller here guards that case.
    return char is not None and pattern.test(char)


class SentenceChunker:
    """``SentenceChunker`` without the lead cuts (see the module docstring)."""

    def __init__(self, *, min_words: int = 20, language: Optional[str] = None) -> None:
        self.buffer = ''
        self.min_words = max(1, int(min_words))
        self.abbrev_set = _build_abbrev_set(language)
        self.exact_spellings = exact_abbreviation_spellings(language)

    def push(self, delta: str) -> list[str]:
        return [js_trim(sentence.text) for sentence in self.push_with_line_ends(delta)]

    def push_with_line_ends(self, delta: str) -> list[ChunkedSentence]:
        if delta:
            self.buffer += delta
        out: list[ChunkedSentence] = []
        while True:
            chunk = self._try_extract()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def flush(self) -> Optional[str]:
        rest = js_trim(self.buffer)
        self.buffer = ''
        return rest or None

    def flush_keeping_indentation(self) -> Optional[str]:
        rest = _trim_end(_without_leading_line_breaks(self.buffer))
        self.buffer = ''
        return rest if js_trim(rest) else None

    def take_line(self) -> Optional[ChunkedSentence]:
        sentence = _trim_end(_without_leading_line_breaks(self.buffer))
        self.buffer = ''
        return ChunkedSentence(sentence, True) if js_trim(sentence) else None

    def try_retract_line(self, line: str) -> bool:
        pushed = f"{str(line or '').lstrip(JS_WHITESPACE)}\n"
        if not self.buffer.endswith(pushed):
            return False
        self.buffer = self.buffer[: len(self.buffer) - len(pushed)]
        return True

    def peek_buffer(self) -> str:
        return self.buffer

    def _try_extract(self) -> Optional[ChunkedSentence]:
        buf = self.buffer
        if not buf:
            return None
        for match in _PUNCT.finditer(buf):
            pos = match.start()
            if not self._is_confirmed_sentence_end(pos):
                continue
            if _count_words(buf[: pos + 1]) < self.min_words:
                continue
            chunk = _trim_end(_without_leading_line_breaks(buf[: pos + 1]))
            rest = buf[pos + 1:]
            gap = _leading_whitespace(rest)
            ends_line = '\n' in gap
            self.buffer = rest[gap.rfind('\n') + 1:] if ends_line else rest[len(gap):]
            return ChunkedSentence(chunk, ends_line) if js_trim(chunk) else None
        return None

    def _is_confirmed_sentence_end(self, pos: int) -> bool:
        buf = self.buffer
        ch = buf[pos]
        # A mark glued to the next letter or digit is inside a word (URL, file name).
        if pos + 1 < len(buf) and _LETTER_OR_NUMBER.test(buf[pos + 1]):
            return False
        # Markdown image and HTML comment: the "!" is syntax.
        if ch == '!' and (_char_at(buf, pos + 1) == '[' or _char_at(buf, pos - 1) == '<'):
            return False
        if ch == '.':
            # Preceded by a digit: date, decimal or list marker.
            if pos > 0 and _DIGIT.test(buf[pos - 1]):
                return False
            # Ellipsis.
            if _char_at(buf, pos + 1) == '.' or _char_at(buf, pos - 1) == '.':
                return False
            if self._is_abbreviation(pos):
                return False
        j = pos + 1
        while j < len(buf) and _CLOSING_TOKEN.test(buf[j]):
            j += 1
        if j >= len(buf):
            return False  # no follow-up content yet
        if _SENTENCE_START_CHAR.test(buf[j]):
            return True
        # Lowercase right after: a sentence end only when the gap held a line break.
        return '\n' in buf[pos + 1: j]

    def _is_abbreviation(self, dot_pos: int) -> bool:
        buf = self.buffer
        start = dot_pos
        while start > 0 and _WORD_OR_DOT.test(buf[start - 1]):
            start -= 1
        spelled = buf[start: dot_pos + 1]
        if spelled.lower() in self.abbrev_set or spelled in self.exact_spellings.never_sentence_end:
            return True
        if spelled in self.exact_spellings.no_sentence_end_before_number and _DIGIT_AHEAD.test(buf[dot_pos + 1:]):
            return True
        # A single letter before the dot is an initial or half of a spaced abbreviation ("z. B.").
        letter_only = buf[start:dot_pos]
        return len(letter_only) == 1 and _test_char(_SINGLE_LETTER, letter_only)


def split_chunker_sentences(text: str) -> list[str]:
    """``splitIntegritySentences`` before normalizing: push the whole text, then flush."""
    chunker = SentenceChunker(min_words=1, language=None)
    sentences = chunker.push(str(text or ''))
    tail = chunker.flush()
    if tail:
        sentences.append(tail)
    return sentences
