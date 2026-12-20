"""Server-facing glue: request flag resolution, language binding, OmniVoice tag protection."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import regex

from .jsre import time_budget
from .language_binding import resolve_tts_language_binding
from .modes import (  # noqa: F401  (re-exported)
    TABLE_SPEECH_MODES,
    TEXT_OPTIMIZATION_MODES,
    parse_table_speech_mode,
    parse_text_optimization_mode,
    resolve_table_speech_mode,
    resolve_text_optimization_mode,
)
from .omnivoice_tags import protect_inline_tags, restore_inline_tags
from .opaque_identifiers import reduce_opaque_identifiers_for_tts
from .pipeline import build_deterministic_tts_text
from .table_narration import NARRATION_LIMIT_REASON, NarrationResult
from .table_speech import (
    TABLE_SPEECH_BLOCK_MODES,
    BlockOutcome,
    NarrationPlan,
    PreparedBlock,
    TextSegment,
    announcement_gate,
    block_outcome,
    build_block_announcement,
    check_verbalize_sentence_integrity,
    narration_anchors_hold,
    narration_input,
    plan_narrations,
    prepare_block,
    segment_table_blocks,
    verbalize_language_for,
)
from .text_language import detect_word_language, words_contradict
from .text_orthography import text_orthography_allows_language

logger = logging.getLogger("omnivoice_tts_server.text_optimizer")

_LANG_DE = regex.compile(r"^(?:de|deu|ger)(?:[-_].*)?$")
_LANG_EN = regex.compile(r"^(?:en|eng)(?:[-_].*)?$")
_LANG_UK = regex.compile(r"^(?:uk|ukr)(?:[-_].*)?$")
_LANGUAGE_NAMES = {
    "deutsch": "de",
    "german": "de",
    "englisch": "en",
    "english": "en",
    "ukrainian": "uk",
    "ukrainisch": "uk",
    "українська": "uk",
}

# Wall-clock budget for the rule passes of one text. Prose runs ~1 s per 25k characters;
# number-dense input (long "1.1.1..." or CSV digit runs) is quadratic in the Genesis
# patterns and would otherwise hold a worker thread for minutes. On timeout the raw
# text is spoken (binding_origin 'timeout').
OPTIMIZER_TIME_BUDGET_SECONDS = 5.0


def resolve_optimizer_language(request_language: Optional[str], text: str) -> tuple[Optional[str], str]:
    """Bind the optimizer language: (language 'de'/'en'/'uk' or None, origin).

    An explicit de/en/uk request language is used as given ('request'). Any other explicit
    language is a no-op ('unsupported_language'): the German/English/Ukrainian rule sets
    would otherwise rewrite e.g. French text.

    'Auto' or no language:

    * text written in Ukrainian (Genesis textOrthography: more Cyrillic than Latin letters,
      a letter only Ukrainian writes - і ї є ґ -, Russian ы э ъ ё in no more than the odd
      word) binds Ukrainian ('text_writing') through the Genesis binding with Ukrainian as
      the set language, which still refuses English digit grouping ("12,500" -> 'none');
    * the Genesis notation vote (dd.mm.yyyy, 1.234,56, 29,90 €, 3:30 PM, ...) binds
      ('chunk_notation') unless the text's function words say another language or the
      text is mostly non-Latin script ('other_language') - Dutch, Polish, Italian,
      French, Turkish or Russian write the same dates and amounts;
    * without a notation anchor, German or English function words bind ('text_words');
    * otherwise nothing is bound ('none' when undecided, 'other_language' when the
      words name another language).
    """
    value = (request_language or "").strip().lower()
    if not value or value == "auto":
        if text_orthography_allows_language(text, "uk"):
            language, _origin = resolve_tts_language_binding(text, "uk")
            return (language, "text_writing") if language else (None, "none")
        language, origin = resolve_tts_language_binding(text, None)
        if language:
            if words_contradict(text, language):
                return None, "other_language"
            return language, origin
        detected = detect_word_language(text)
        if detected in ("de", "en"):
            return detected, "text_words"
        return None, ("other_language" if detected is not None else "none")
    value = _LANGUAGE_NAMES.get(value, value)
    if _LANG_DE.match(value):
        return "de", "request"
    if _LANG_EN.match(value):
        return "en", "request"
    if _LANG_UK.match(value):
        return "uk", "request"
    return None, "unsupported_language"


@dataclass
class TextOptimizationOutcome:
    mode: str
    text: str
    language: Optional[str] = None
    binding_origin: str = "none"
    applied_rules: list[str] = field(default_factory=list)
    protected_tags: int = 0
    error: Optional[str] = None
    # The resolved table_speech mode and, unless it is 'off', what happened to each table / code block.
    table_speech: str = "off"
    blocks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.applied_rules)

    def as_dict(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "mode": self.mode,
            "language": self.language,
            "binding_origin": self.binding_origin,
            "applied_rules": list(self.applied_rules),
            "table_speech": self.table_speech,
        }
        # None for 'off', as TextOptimizationInfo serializes it in the synthesize response.
        info["blocks"] = [dict(block) for block in self.blocks] if self.table_speech != "off" else None
        if self.error:
            info["error"] = self.error
        return info


_PARAGRAPH_BREAK = regex.compile(r"[ \t]*\n(?:[ \t]*\n)+[ \t]*")
_LINE_BREAKS = regex.compile(r"\r\n?| | ")


def _normalize_line_breaks(text: str) -> str:
    """CRLF / CR / U+2028 -> '\\n', U+2029 (paragraph separator) -> blank line."""
    return _LINE_BREAKS.sub(lambda m: "\n\n" if m.group(0) == " " else "\n", text)


def _unify_line_breaks_for_blocks(text: str) -> str:
    """Every line break as one, as Genesis3's stream ``feed`` reads it (``/\\r\\n?|[\\u2028\\u2029]/g``
    to a line break): the table speech segmentation, where a table may use U+2029 between its lines.
    The prose segments collapse blank lines anyway, so only the block boundaries differ from
    :func:`_normalize_line_breaks`."""
    return _LINE_BREAKS.sub("\n", text)


def optimize_text(
    text: str,
    language: Optional[str],
    *,
    stage: str = "final",
    time_budget_seconds: Optional[float] = OPTIMIZER_TIME_BUDGET_SECONDS,
    table_speech: str = "off",
    narrations: Optional[Mapping[int, NarrationResult]] = None,
) -> TextOptimizationOutcome:
    """Run the deterministic pipeline on ``text`` for a request language (de/en/uk/Auto).

    ``table_speech`` 'announce' / 'narrate' speak tables and code blocks as Genesis3 does
    (:func:`_optimize_text_with_blocks`); ``narrations`` holds the model's narrations of the
    tables for 'narrate' (from :func:`narrate_request_tables`). 'off' is the plain pipeline.
    """
    if table_speech in TABLE_SPEECH_BLOCK_MODES:
        return _optimize_text_with_blocks(
            text,
            language,
            stage=stage,
            time_budget_seconds=time_budget_seconds,
            table_speech=table_speech,
            narrations=narrations,
        )
    return _optimize_plain_text(text, language, stage=stage, time_budget_seconds=time_budget_seconds)


def _optimize_plain_text(
    text: str,
    language: Optional[str],
    *,
    stage: str = "final",
    time_budget_seconds: Optional[float] = OPTIMIZER_TIME_BUDGET_SECONDS,
) -> TextOptimizationOutcome:
    """The deterministic pipeline on the whole text (table_speech 'off').

    OmniVoice-specific wrappers around the Genesis pipeline: line endings are
    normalised (CRLF, CR, U+2028/U+2029), paragraph breaks are reduced to a single
    newline first, because the pipeline folds a blank line into a space and the sentence
    splitter would then glue a heading onto the next paragraph; and OmniVoice control
    spans (``[laughter]``, ``[B EY1 S]``) are protected. When no rule applies the
    original text is returned unchanged, so sentence splitting stays identical. The rule
    passes run under ``time_budget_seconds``; when it is spent the raw text comes back
    with binding_origin 'timeout'.
    """
    bound, origin = resolve_optimizer_language(language, text)
    if bound is None:
        return TextOptimizationOutcome(mode="deterministic", text=text, language=None, binding_origin=origin)
    prepared = _PARAGRAPH_BREAK.sub("\n", _normalize_line_breaks(text))
    protection = protect_inline_tags(prepared)
    if protection is None:
        # No free placeholder for every control span: skip rather than speak the tags.
        return TextOptimizationOutcome(mode="deterministic", text=text, language=bound, binding_origin="tags_unprotected")
    protected, spans = protection
    try:
        with time_budget(time_budget_seconds):
            result = build_deterministic_tts_text(protected, bound, stage=stage)
    except TimeoutError:
        logger.warning(
            "text optimization exceeded %.1f s for %d characters; speaking the raw text",
            time_budget_seconds or 0.0,
            len(text),
        )
        return TextOptimizationOutcome(mode="deterministic", text=text, language=bound, binding_origin="timeout")
    if not result.applied_rules:
        return TextOptimizationOutcome(
            mode="deterministic", text=text, language=bound, binding_origin=origin, protected_tags=len(spans)
        )
    return TextOptimizationOutcome(
        mode="deterministic",
        text=restore_inline_tags(result.text, spans),
        language=bound,
        binding_origin=origin,
        applied_rules=list(result.applied_rules),
        protected_tags=len(spans),
    )


def optimize_request_text(
    text: str,
    language: Optional[str],
    *,
    stage: str = "final",
    table_speech: str = "off",
    narrations: Optional[Mapping[int, NarrationResult]] = None,
) -> TextOptimizationOutcome:
    """What a synthesis request (and its dry-run preview) speaks for ``text``.

    Like :func:`optimize_text`, but a rule bug never costs the request its audio: any
    exception falls back to the raw text (binding_origin 'error'). The returned text is
    stripped; the caller rejects an empty result.
    """
    try:
        if table_speech == "off":
            outcome = optimize_text(text, language, stage=stage)
        else:
            outcome = optimize_text(text, language, stage=stage, table_speech=table_speech, narrations=narrations)
    except Exception as exc:
        logger.exception("text optimization failed; speaking the raw input")
        outcome = TextOptimizationOutcome(
            mode="deterministic", text=text, binding_origin="error", error=str(exc), table_speech=table_speech
        )
    outcome.text = outcome.text.strip()
    return outcome


# --- table and code speech (table_speech 'announce' / 'narrate') ------------------------------------


# Genesis3 runs the narration floor with the detected answer language; a language other than de/en/uk
# gets no language passes there (only Markdown, post-processor, whitespace). OmniVoice detects only
# de/en/uk, so an unbound text narrates with this stand-in for "some other language".
UNBOUND_NARRATION_LANGUAGE = "und"


def _merge_rules(target: list[str], rules: list[str]) -> None:
    for rule in rules:
        if rule not in target:
            target.append(rule)


def _speak_prose_segment(segment: str, bound: Optional[str], stage: str) -> Optional[tuple[str, list[str], int]]:
    """One prose segment through the plain pipeline: (text, rules, protected tags), None when the
    control spans cannot be protected. Unchanged (no rule applied) segments come back as written."""
    if bound is None or not segment.strip():
        return segment, [], 0
    protection = protect_inline_tags(_PARAGRAPH_BREAK.sub("\n", segment))
    if protection is None:
        return None
    protected, spans = protection
    result = build_deterministic_tts_text(protected, bound, stage=stage)
    if not result.applied_rules:
        return segment, [], len(spans)
    return restore_inline_tags(result.text, spans), list(result.applied_rules), len(spans)


def _spoken_floor(text: str, language: str) -> str:
    """buildDeterministicTtsFallback with the request's language (OmniVoice control spans protected)."""
    protection = protect_inline_tags(text)
    if protection is None:
        return build_deterministic_tts_text(text, language).text
    protected, spans = protection
    return restore_inline_tags(build_deterministic_tts_text(protected, language).text, spans)


def _narrated_block(
    block: PreparedBlock, language: str, narration: Optional[NarrationResult]
) -> tuple[Optional[str], Optional[str]]:
    """(spoken narration, None) or (None, reason to announce instead), as the verbalize branch of
    Genesis3 resolveGatedTtsSpeech checks a narration."""
    if narration is None:
        return None, "error_no_narration"
    if narration.error == NARRATION_LIMIT_REASON:
        return None, NARRATION_LIMIT_REASON
    if narration.error:
        return None, f"error_{narration.error}"
    # Bug 1025: a narration the output limit ended falls to the announcement.
    if narration.cut_at_limit:
        return None, "cut_at_token_limit"
    narrated_raw = narration.text
    # On the raw narration, while numbers are still digits: an invented value is announced instead.
    if not narration_anchors_hold(narrated_raw, block):
        return None, "numeric_anchor_violation"
    reduced = reduce_opaque_identifiers_for_tts(narrated_raw, language, abbreviate_long=True).text
    spoken = _spoken_floor(reduced, language)
    if not spoken or not spoken.strip():
        return None, "empty_narration"
    integrity = check_verbalize_sentence_integrity(narration_input(block), spoken)
    if integrity:
        return None, f"integrity_{integrity}"
    return spoken, None


def _speak_block(
    segment: TextSegment,
    mode: str,
    language: str,
    narration: Optional[NarrationResult],
    narration_language: Optional[str] = None,
) -> Optional[tuple[str, BlockOutcome, str]]:
    """A table or code block as spoken text: (text, outcome, rule); None for a block of nothing.

    ``language``: the announcement language (de/en/uk). ``narration_language``: the language the
    narration's opaque identifiers and floor read (default ``language``); for a text bound to no
    language it is :data:`UNBOUND_NARRATION_LANGUAGE`, so the narration keeps its own language."""
    block = prepare_block(segment)
    if not block.source:
        return None
    reason = announcement_gate(block, mode)
    if reason is None:
        try:
            spoken, reason = _narrated_block(block, narration_language or language, narration)
        except TimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001 - as Genesis3: any error announces the table
            logger.exception("table narration check failed; announcing the table")
            spoken, reason = None, f"error_{type(exc).__name__.lower()}"
        if spoken is not None:
            return spoken, block_outcome(block, "narrate", None), "table_narration"
    raw = build_block_announcement(block, language)
    announcement = build_deterministic_tts_text(raw, language).text or raw
    rule = "code_block_announcement" if block.is_code else "table_announcement"
    return announcement, block_outcome(block, "announce", reason), rule


def _optimize_text_with_blocks(
    text: str,
    language: Optional[str],
    *,
    stage: str,
    time_budget_seconds: Optional[float],
    table_speech: str,
    narrations: Optional[Mapping[int, NarrationResult]],
) -> TextOptimizationOutcome:
    """table_speech 'announce' / 'narrate': the raw text (before the paragraph-break collapse, a
    blank line ends a table) is split into prose and table/code blocks (table_speech.py). Prose
    goes through the plain pipeline as before; each block becomes its announcement or narration,
    in the language bound for the whole text (Bug 424; English when none is bound). The pieces are
    joined with line breaks. A text without blocks is optimized exactly as with 'off'."""
    try:
        with time_budget(time_budget_seconds):
            segments = segment_table_blocks(_unify_line_breaks_for_blocks(text))
    except TimeoutError:
        return TextOptimizationOutcome(
            mode="deterministic", text=text, binding_origin="timeout", table_speech=table_speech
        )
    if not any(segment.is_block for segment in segments):
        outcome = _optimize_plain_text(text, language, stage=stage, time_budget_seconds=time_budget_seconds)
        outcome.table_speech = table_speech
        return outcome
    bound, origin = resolve_optimizer_language(language, text)
    block_language = verbalize_language_for(bound)
    # Announcements speak de/en/uk (English when nothing is bound, as Genesis3's announcement
    # language); a narration speaks the table's own language and only gets the language passes of a
    # bound language, never English number words inside French speech.
    narration_language = bound or UNBOUND_NARRATION_LANGUAGE
    pieces: list[str] = []
    applied_rules: list[str] = []
    blocks: list[dict[str, Any]] = []
    protected_tags = 0
    try:
        with time_budget(time_budget_seconds):
            block_index = 0
            for segment in segments:
                if not segment.is_block:
                    spoken_prose = _speak_prose_segment(segment.text, bound, stage)
                    if spoken_prose is None:
                        return TextOptimizationOutcome(
                            mode="deterministic",
                            text=text,
                            language=bound,
                            binding_origin="tags_unprotected",
                            table_speech=table_speech,
                        )
                    prose_text, prose_rules, tags = spoken_prose
                    pieces.append(prose_text)
                    _merge_rules(applied_rules, prose_rules)
                    protected_tags += tags
                    continue
                narration = (narrations or {}).get(block_index)
                block_index += 1
                spoken_block = _speak_block(segment, table_speech, block_language, narration, narration_language)
                if spoken_block is None:
                    continue
                block_text, outcome, rule = spoken_block
                pieces.append(block_text)
                _merge_rules(applied_rules, [rule])
                blocks.append(outcome.as_dict())
    except TimeoutError:
        logger.warning(
            "text optimization exceeded %.1f s for %d characters; speaking the raw text",
            time_budget_seconds or 0.0,
            len(text),
        )
        return TextOptimizationOutcome(
            mode="deterministic", text=text, language=bound, binding_origin="timeout", table_speech=table_speech
        )
    return TextOptimizationOutcome(
        mode="deterministic",
        text="\n".join(piece.strip() for piece in pieces if piece.strip()),
        language=bound,
        binding_origin=origin,
        applied_rules=applied_rules,
        protected_tags=protected_tags,
        table_speech=table_speech,
        blocks=blocks,
    )


def _plan_narrations(text: str) -> NarrationPlan:
    with time_budget(OPTIMIZER_TIME_BUDGET_SECONDS):
        return plan_narrations(_unify_line_breaks_for_blocks(text))


async def narrate_request_tables(text: str, settings: Any) -> dict[int, NarrationResult]:
    """The model's narrations of the tables of ``text`` that narrate mode may narrate, all at once
    (block index -> result). Never raises: without a plan or a model every table is announced."""
    try:
        plan = await asyncio.to_thread(_plan_narrations, text)
    except Exception:  # noqa: BLE001 - optimize_text then announces every table
        logger.exception("table narration plan failed; announcing the tables")
        return {}
    if not plan.requests:
        return {}
    from . import table_narration

    narrations = await table_narration.narrate_tables(plan.requests, settings)
    for index in plan.over_limit:
        narrations[index] = NarrationResult("", error=NARRATION_LIMIT_REASON)
    return narrations


async def optimize_request_text_async(
    text: str,
    language: Optional[str],
    *,
    stage: str = "final",
    table_speech: str = "off",
    settings: Any = None,
) -> TextOptimizationOutcome:
    """:func:`optimize_request_text` for the event loop: the narrate model calls are awaited here,
    outside the worker thread and its time budget, then the deterministic part runs in a thread."""
    if table_speech == "off":
        return await asyncio.to_thread(optimize_request_text, text, language, stage=stage)
    narrations = await narrate_request_tables(text, settings) if table_speech == "narrate" else None
    return await asyncio.to_thread(
        optimize_request_text, text, language, stage=stage, table_speech=table_speech, narrations=narrations
    )
