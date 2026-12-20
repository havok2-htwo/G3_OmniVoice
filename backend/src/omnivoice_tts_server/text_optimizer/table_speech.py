"""Table and code speech (``table_speech``): Genesis3 ``ttsTableSpeech`` for a whole request text.

Ported from Genesis3 ``main`` at ``cf935b642`` (2026-12-20):

* the block layer of ``src/runtime/foregroundTurn/speculativeMessageStream.ts``
  (``processCompleteLine``, ``opensTableWithoutEdgePipes``, ``emitBlock``, ``finalizeBlockLayer``),
  run over complete lines instead of a token stream;
* the verbalize branch of ``resolveGatedTtsSpeech`` (``src/runtime/foregroundTurn/ttsDispatch.ts``):
  the pre-fork source steps, the announcement gate with its reason priority, the narration checks;
* the duplicate guard of ``checkTtsCandidateSentenceIntegrity`` (``src/runtime/ttsOptimizationGuard.ts``)
  for ``mode: 'verbalize'``.

Deviations, each because OmniVoice has whole texts instead of a stream:

* Genesis3 takes an edge-less table header (Bug 828) back from its sentence chunker only while the
  chunker still holds the whole line (``tryRetractLine``). Here the header line alone goes through the
  ported ``SentenceChunker`` (``sentence_chunker.py``). That gives the same answer as the stream's
  chunker with all prose before it: a sentence end on an earlier line is cut before the header's
  first visible character, the abbreviation walk-back stops at the line break, and whether a mark
  inside the header ends a sentence depends only on the header line. It stays linear on long texts.
  Not modelled: the lead clause and lead word cuts of a stream's first chunk.
* Line breaks: CRLF, CR, U+2028 and U+2029 are all one line break for the segmentation, as Genesis3's
  ``feed`` unifies them; only the prose of the 'off' path keeps OmniVoice's paragraph reading of U+2029.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .jsre import js, js_replace, js_trim
from .markdown_table_parser import (
    ParsedMarkdownTable,
    build_code_block_announcement,
    build_table_announcement,
    build_verbalize_optimizer_input,
    count_markdown_code_lines,
    is_markdown_code_fence_block,
    is_markdown_code_fence_line,
    is_markdown_pipe_line,
    is_markdown_separator_for,
    is_markdown_table_row_line,
    is_markdown_table_separator_line,
    may_be_markdown_header_without_edge_pipes,
    parse_markdown_table,
    verify_verbalize_numeric_anchors,
)
from .reference_links import (
    reduce_reference_urls_to_spoken_domain_for_tts,
    strip_link_reference_definitions_for_tts,
    strip_stack_trace_frames_for_tts,
)
from .sentence_chunker import SentenceChunker, split_chunker_sentences
from .shared import (
    remove_invisible_characters_for_tts,
    remove_zero_width_joiners_for_tts,
    strip_emoji_lines_for_tts,
    trim_keeping_list_item_depth_for_tts,
    unify_line_breaks_for_tts,
)

TABLE_SPEECH_BLOCK_MODES = ("announce", "narrate")
# Tables above either bound are only announced, even in narrate mode (ttsDispatch.ts).
VERBALIZE_MAX_NARRATE_ROWS = 8
VERBALIZE_MAX_NARRATE_COLS = 4
INTEGRITY_MIN_SENTENCE_CHARS = 25
# OmniVoice only: at most this many tables of one request go to the model (Genesis3 narrates one
# chunk at a time as the answer streams); every further table is announced (reason narration_limit).
MAX_NARRATED_TABLES_PER_REQUEST = 4


@dataclass
class TextSegment:
    kind: str  # 'prose' | 'table' | 'code'
    text: str

    @property
    def is_block(self) -> bool:
        return self.kind != "prose"


# --- block layer (speculativeMessageStream.ts) ----------------------------------------------------

def _chunker_keeps_line_whole(line: str) -> bool:
    """``tryRetractLine`` after the line was pushed: no sentence end inside it was confirmed."""
    chunker = SentenceChunker(min_words=1, language=None)
    chunker.push_with_line_ends(line + "\n")
    return chunker.try_retract_line(line)


class _BlockLayer:
    def __init__(self) -> None:
        self.segments: list[TextSegment] = []
        self.prose_lines: list[str] = []
        self.block_state = "none"  # 'none' | 'table' | 'fence'
        self.block_lines: list[str] = []
        self.held_candidate: Optional[str] = None
        self.pipe_candidate: Optional[str] = None

    def _flush_prose(self) -> None:
        if self.prose_lines:
            self.segments.append(TextSegment("prose", "\n".join(self.prose_lines)))
            self.prose_lines = []

    def _emit_block(self) -> None:
        raw = "\n".join(self.block_lines)
        kind = "code" if self.block_state == "fence" else "table"
        self.block_lines = []
        self.block_state = "none"
        if js_trim(raw):
            self._flush_prose()
            self.segments.append(TextSegment(kind, raw))

    def _push_prose(self, line: str) -> None:
        self.prose_lines.append(line)

    def _end_prose_line(self, line: str) -> None:
        # A prose line with a pipe may head a table without edge pipes (Bug 828). Headings and
        # bullets never do (may_be_markdown_header_without_edge_pipes says so already).
        if may_be_markdown_header_without_edge_pipes(line):
            self.pipe_candidate = line

    def _opens_table_without_edge_pipes(self, line: str) -> bool:
        header = self.pipe_candidate
        self.pipe_candidate = None
        if header is None or not is_markdown_separator_for(line, header):
            return False
        # The header is the prose line pushed last; the chunker gives it back unless a sentence end
        # inside it was confirmed ("Preis in Euro. Menge | Datum" stays prose).
        if not self.prose_lines or self.prose_lines[-1] != header or not _chunker_keeps_line_whole(header):
            return False
        self.prose_lines.pop()
        self.block_state = "table"
        self.block_lines = [header, line]
        return True

    def _is_row_without_edge_pipes(self, line: str) -> bool:
        return (
            len(self.block_lines) > 0
            and not is_markdown_table_row_line(self.block_lines[0])
            and is_markdown_pipe_line(line)
        )

    def process_complete_line(self, line: str) -> None:
        if self.block_state == "fence":
            self.block_lines.append(line)
            if is_markdown_code_fence_line(line):
                self._emit_block()
            return
        if self.block_state == "table":
            if (
                is_markdown_table_row_line(line)
                or is_markdown_table_separator_line(line)
                or self._is_row_without_edge_pipes(line)
            ):
                self.block_lines.append(line)
                return
            self._emit_block()
            self.process_complete_line(line)
            return
        if self.pipe_candidate is not None and self._opens_table_without_edge_pipes(line):
            return
        if self.held_candidate is not None:
            candidate = self.held_candidate
            self.held_candidate = None
            if is_markdown_table_separator_line(line):
                self.block_state = "table"
                self.block_lines = [candidate, line]
                return
            # False positive: prose that merely contained pipes - release as prose.
            self._push_prose(candidate)
            self.process_complete_line(line)
            return
        if is_markdown_code_fence_line(line):
            self.block_state = "fence"
            self.block_lines = [line]
            return
        if is_markdown_table_row_line(line):
            self.held_candidate = line
            return
        self._push_prose(line)
        self._end_prose_line(line)

    def finalize(self) -> list[TextSegment]:
        if self.block_state != "none":
            self._emit_block()
        elif self.held_candidate is not None:
            candidate = self.held_candidate
            self.held_candidate = None
            self._push_prose(candidate)
        self._flush_prose()
        return self.segments


def segment_table_blocks(text: str) -> list[TextSegment]:
    """Split a text (line breaks already "\\n") into prose and table/code blocks, in order.

    Tables: an edge-pipe header needs its separator row on the very next line; rows go on while a
    line is a row or a separator; under a header without edge pipes (Bug 828) every line with an
    unescaped pipe is a row. Any other line, a blank one too, ends the table. Code: a line opening
    with ``` or ~~~ opens the block, the next fence line closes it, an unclosed fence runs to the
    end. A lone ``|…|`` line without separator stays prose. Joining every segment's text with "\\n"
    gives the input back.
    """
    layer = _BlockLayer()
    lines = (text or "").split("\n")
    for index, line in enumerate(lines):
        if index == len(lines) - 1 and line == "":
            break  # the empty rest after a final line break is no line
        layer.process_complete_line(line)
    return layer.finalize()


# --- verbalize branch (ttsDispatch.ts) ---------------------------------------------------------------

_HORIZONTAL_RUN_AFTER_TEXT = js(r"(?<=\S)[^\S\n]{2,}", "g")
_HORIZONTAL_RUN_BEFORE_BREAK = js(r"[^\S\n]+(?=\n)", "g")


def prepare_block_source(raw: str) -> str:
    """The pre-fork steps resolveGatedTtsSpeech runs on a verbalize chunk before it forks: one kind
    of line break, invisible characters, stack-trace frames, link reference definitions, URL
    domains, emoji. Returns '' for a block of whitespace."""
    spoken = trim_keeping_list_item_depth_for_tts(remove_invisible_characters_for_tts(unify_line_breaks_for_tts(raw or "")))
    if not js_trim(spoken):
        return ""
    frame_text, stripped_frames = strip_stack_trace_frames_for_tts(spoken)
    if stripped_frames > 0:
        spoken = trim_keeping_list_item_depth_for_tts(frame_text) or spoken
    definition_text, stripped_definitions = strip_link_reference_definitions_for_tts(spoken)
    if stripped_definitions > 0:
        spoken = trim_keeping_list_item_depth_for_tts(definition_text) or spoken
    url_text, reduced_urls = reduce_reference_urls_to_spoken_domain_for_tts(spoken)
    if reduced_urls > 0:
        spoken = trim_keeping_list_item_depth_for_tts(url_text) or spoken
    emoji_stripped = remove_zero_width_joiners_for_tts(strip_emoji_lines_for_tts(spoken))
    if emoji_stripped != spoken:
        tidied = trim_keeping_list_item_depth_for_tts(
            js_replace(_HORIZONTAL_RUN_BEFORE_BREAK, js_replace(_HORIZONTAL_RUN_AFTER_TEXT, emoji_stripped, " "), "")
        )
        if tidied:
            spoken = tidied
    return spoken


@dataclass
class PreparedBlock:
    """One block as the verbalize branch reads it."""

    kind: str  # 'table' | 'code'
    source: str
    table: Optional[ParsedMarkdownTable] = None

    @property
    def is_code(self) -> bool:
        return self.kind == "code"

    @property
    def rows(self) -> int:
        return len(self.table.rows) if self.table else 0

    @property
    def cols(self) -> int:
        return len(self.table.header) if self.table else 0


def prepare_block(segment: TextSegment) -> PreparedBlock:
    source = prepare_block_source(segment.text)
    is_code = is_markdown_code_fence_block(source)
    table = None if is_code else parse_markdown_table(source)
    return PreparedBlock("code" if is_code else "table", source, table)


def announcement_gate(block: PreparedBlock, mode: str) -> Optional[str]:
    """The reason a block is only announced, in Genesis3's priority; None when it may be narrated."""
    if block.is_code:
        return "code_block"
    if block.table is None:
        return "unparseable_table"
    if block.rows == 0:
        return "empty_table"
    if mode != "narrate":
        return "announce_mode"
    if block.rows > VERBALIZE_MAX_NARRATE_ROWS or block.cols > VERBALIZE_MAX_NARRATE_COLS:
        return "size_threshold"
    return None


def verbalize_language_for(bound_language: Optional[str]) -> str:
    """The announcement and narration language: the language bound for the whole request text
    (Bug 424, never the block's own), anything but de/uk English."""
    return bound_language if bound_language in ("de", "en", "uk") else "en"


def announcement_language_for(language: str):
    return "uk" if language == "uk" else language == "de"


def build_block_announcement(block: PreparedBlock, language: str) -> str:
    """The raw announcement of a block (before the deterministic floor)."""
    announcement_language = announcement_language_for(language)
    if block.is_code:
        return build_code_block_announcement(announcement_language, block.source)
    return build_table_announcement(
        block.rows, block.cols, announcement_language, block.table.header if block.table else None
    )


def narration_input(block: PreparedBlock) -> str:
    assert block.table is not None
    return build_verbalize_optimizer_input(block.table)


def narration_anchors_hold(narration: str, block: PreparedBlock) -> bool:
    return block.table is not None and verify_verbalize_numeric_anchors(narration, block.table)


@dataclass
class BlockOutcome:
    kind: str
    action: str  # 'announce' | 'narrate'
    reason: Optional[str]
    rows: Optional[int] = None
    cols: Optional[int] = None
    lines: Optional[int] = None

    def as_dict(self) -> dict:
        """Every key, as TextOptimizationInfo's blocks carry them (rows/cols for a table, lines for code,
        None for the others), so the job and stream objects match the synthesize response."""
        return {
            "kind": self.kind,
            "action": self.action,
            "reason": self.reason,
            "rows": self.rows,
            "cols": self.cols,
            "lines": self.lines,
        }


def block_outcome(block: PreparedBlock, action: str, reason: Optional[str]) -> BlockOutcome:
    if block.is_code:
        return BlockOutcome("code", action, reason, lines=count_markdown_code_lines(block.source))
    return BlockOutcome("table", action, reason, rows=block.rows, cols=block.cols)


# --- integrity duplicate guard (ttsOptimizationGuard.ts, mode 'verbalize') ----------------------------

_WHITESPACE_RUN = js(r"\s+", "g")
_NON_WORD_RUN = js(r"[^\p{L}\p{N}\s]+", "gu")


def _normalize_integrity_sentence(value: str) -> str:
    return js_trim(js_replace(_WHITESPACE_RUN, value or "", " ")).lower()


def _split_integrity_sentences(text: str) -> list[str]:
    """``splitIntegritySentences``: Genesis3's chunker (minWords 1, no language), push then flush."""
    sentences = split_chunker_sentences(text or "")
    return [normalized for normalized in (_normalize_integrity_sentence(s) for s in sentences) if normalized]


def _flatten_integrity_text(value: str) -> str:
    return js_trim(js_replace(_WHITESPACE_RUN, js_replace(_NON_WORD_RUN, (value or "").lower(), " "), " "))


def _count_integrity_source_occurrences(flat_source: str, sentence: str) -> int:
    flat_sentence = _flatten_integrity_text(sentence)
    if not flat_sentence:
        return 0
    needle = f" {flat_sentence} "
    haystack = f" {flat_source} "
    count = 0
    start = 0
    while True:
        at = haystack.find(needle, start)
        if at < 0:
            return count
        count += 1
        # Share the separating space with an immediately adjacent repeat.
        start = at + len(needle) - 1


def check_verbalize_sentence_integrity(source_text: str, candidate_text: str) -> Optional[str]:
    """'duplicated_sentence' when the narration speaks a sentence of 25+ characters more than once
    and more often than the source holds it; None otherwise (verbalize keeps only this guard)."""
    source = js_trim(source_text or "")
    candidate = js_trim(candidate_text or "")
    if not source or not candidate or candidate == source:
        return None
    counts: dict[str, int] = {}
    for sentence in _split_integrity_sentences(candidate):
        counts[sentence] = counts.get(sentence, 0) + 1
    flat_source = _flatten_integrity_text(source)
    for sentence, candidate_count in counts.items():
        if candidate_count < 2 or len(sentence) < INTEGRITY_MIN_SENTENCE_CHARS:
            continue
        if candidate_count > _count_integrity_source_occurrences(flat_source, sentence):
            return "duplicated_sentence"
    return None


@dataclass
class NarrationPlan:
    """The tables of one text that narrate mode sends to the model: block index -> optimizer input;
    ``over_limit``: the block indices of qualifying tables beyond :data:`MAX_NARRATED_TABLES_PER_REQUEST`."""

    requests: dict[int, str] = field(default_factory=dict)
    over_limit: list[int] = field(default_factory=list)


def plan_narrations(text: str) -> NarrationPlan:
    """The narration requests of a text (line breaks unified), in the block order of
    :func:`segment_table_blocks`; only tables that pass the announcement gate in narrate mode."""
    plan = NarrationPlan()
    block_index = 0
    for segment in segment_table_blocks(text):
        if not segment.is_block:
            continue
        block = prepare_block(segment)
        if block.source and announcement_gate(block, "narrate") is None:
            if len(plan.requests) < MAX_NARRATED_TABLES_PER_REQUEST:
                plan.requests[block_index] = narration_input(block)
            else:
                plan.over_limit.append(block_index)
        block_index += 1
    return plan
