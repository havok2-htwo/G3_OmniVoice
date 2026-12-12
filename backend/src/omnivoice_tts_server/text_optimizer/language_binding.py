"""Language binding from Genesis3 ``hintInjector.ts`` (detection only, no hint injection).

``detect_hint_language_from_text`` votes with notation that only one of German
or English writes; ``resolve_tts_language_binding`` falls back to a UI/default
language unless the text carries the other convention's digit grouping or its writing does not
fit that language (text_orthography.py). Under a Ukrainian UI language a text written in Ukrainian
binds Ukrainian before the notation vote (docs/257 §6).
"""

from __future__ import annotations

from typing import Optional

from .jsre import js, js_trim
from .text_orthography import text_orthography_allows_language

GERMAN_LANGUAGE_ANCHORS = (
    js(r"\b(?:januar|februar|märz|maerz|mai|juni|juli|oktober|dezember)\b", "gi"),
    js(r"\b\d{1,2}\.\s*(?:januar|februar|m[aä]e?rz|april|mai|juni|juli|august|september|oktober|november|dezember)\s+\d{2,4}\b", "gi"),
    js(r"\b\d{1,2}(?::\d{2})?\s*Uhr\b", "gi"),
    js(r"\b\d{1,2}\.\d{1,2}\.(?:19|20)\d{2}\b", "g"),
    js(r"\b\d{1,3}(?:\.\d{3})+,\d{1,2}\b(?![.,]?\d)", "g"),
    js(r"\b\d+,\d{1,2}\s?(?:€|EUR\b)", "g"),
    js(r"\b\d[\d.]*,\d+\s?(?:Mio|Mrd|Tsd)\b\.?", "g"),
    js(r"\b(?:am|vom|bis|zum|ab)\s+\d{1,2}\.\d{1,2}\.", "g"),
    js(r"\b\d{1,2}\.\s?(?:Jan|Feb|Mär|Mrz|Apr|Jun|Jul|Aug|Sept?|Okt|Nov|Dez)\.?(?![\p{L}])", "gu"),
)
ENGLISH_LANGUAGE_ANCHORS = (
    js(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},\s*\d{4}\b", "gi"),
    js(r"\b(?:january|february|march|june|july|october|december)\b", "gi"),
    js(r"\b\d{1,2}(?::\d{2})?\s*(?:[ap]\.m\.?|[AP]M)\b", "g"),
    js(r"\b\d{1,2}(?::\d{2})?[ap]m\b", "g"),
    js(r"\b\d{1,3}(?:,\d{3})+\.\d{1,2}\b(?![.,]?\d)", "g"),
    js(r"\$\s?\d[\d,]*\.\d{2}\b", "g"),
    js(r"\b\d+\.\d{2}\s?(?:USD|GBP)\b", "g"),
    js(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b", "g"),
    js(r"\b\d{1,3}(?:st|nd|rd|th)\b", "g"),
)

FOREIGN_GROUPING_BY_LANGUAGE = {
    "de": js(r"(?<![\d.,])\b[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?\b(?![.,]\d)", ""),
    "en": js(r"(?<![\d.,])\b[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?\b(?![.,]\d)", ""),
    # Ukrainian reader (decimal comma, as German), English-grouped digits.
    "uk": js(r"(?<![\d.,])\b[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?\b(?![.,]\d)", ""),
}


def _count_language_anchors(text: str, patterns) -> int:
    return sum(sum(1 for _ in pattern.finditer(text)) for pattern in patterns)


def detect_hint_language_from_text(text: str) -> Optional[str]:
    """``detectHintLanguageFromText``: 'de', 'en' or None (ties go to German)."""
    source = text or ""
    german = _count_language_anchors(source, GERMAN_LANGUAGE_ANCHORS)
    english = _count_language_anchors(source, ENGLISH_LANGUAGE_ANCHORS)
    if german == 0 and english == 0:
        return None
    return "de" if german >= english else "en"


def resolve_tts_language_binding(
    text: str, ui_language: Optional[str], answer_language: Optional[dict] = None
) -> tuple[str, str]:
    """``resolveTtsLanguageBinding`` -> (language '' | 'de' | 'en' | 'uk', origin).

    origin is 'chunk_notation', 'ui_locale_fallback', 'writing_not_ui_language' (the text's writing
    does not fit the fallback language, Bugs 182/424) or 'none'; with a detector verdict
    (``answer_language`` = {'language', 'origin': 'detector' | 'sentence'}, Bug 424) also
    'answer_detector' or 'sentence_detector'. G3_OmniVoice runs no language detector and passes
    none; the parameter keeps the port complete for the TS unit tests.
    """
    verdict = answer_language or {}
    if verdict.get("origin") in ("detector", "sentence") and verdict.get("language"):
        language = verdict["language"]
        origin = "sentence_detector" if verdict["origin"] == "sentence" else "answer_detector"
        if detect_hint_language_from_text(text) == language:
            return language, origin
        foreign_grouping = FOREIGN_GROUPING_BY_LANGUAGE.get(language)
        if foreign_grouping is not None and foreign_grouping.test(text or ""):
            return "", "none"
        return language, origin
    # Without a detector verdict the set language is the rule, exactly as before.
    ui = js_trim(ui_language or "").lower()
    fallback = "de" if ui.startswith("de") else "en" if ui.startswith("en") else "uk" if ui.startswith("uk") else ""
    # docs/257 §6: under a Ukrainian UI a text written in Ukrainian binds Ukrainian before the de/en
    # notation anchors, which read a dotted date or a decimal comma as German ("02.12.2026" in a
    # Ukrainian answer got German number words). Only the writing decides (text_orthography.py).
    if fallback == "uk" and text_orthography_allows_language(text or "", "uk"):
        if FOREIGN_GROUPING_BY_LANGUAGE["uk"].test(text or ""):
            return "", "none"
        return "uk", "ui_locale_fallback"
    detected = detect_hint_language_from_text(text)
    if detected:
        return detected, "chunk_notation"
    if not fallback:
        return "", "none"
    foreign = FOREIGN_GROUPING_BY_LANGUAGE.get(fallback)
    if foreign is not None and foreign.test(text or ""):
        return "", "none"
    if not text_orthography_allows_language(text or "", fallback):
        return "", "writing_not_ui_language"
    return fallback, "ui_locale_fallback"
