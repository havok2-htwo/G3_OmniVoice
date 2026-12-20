"""Port of Genesis3 ``src/utils/ttsLanguageOptimizer/markdownTableParser.ts`` (Genesis3 ``main`` at
``cf935b642``, 2026-12-20).

Deterministic markdown-table parsing and the verbalize helpers of the table speech
(``ttsTableSpeech``): turn a raw GFM table block into header and rows, build the pipe-free input the
narration model reads, verify the numeric anchors of a narration against the cells, and build the
deterministic German, English and Ukrainian announcements that are the fail-closed floor of a table
or a code block. Structure detection stays LLM-free by design.

The announcement language is ``True`` (German), ``False`` (English) or ``'uk'`` (Ukrainian), as in TS.
Pure module: no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from .jsre import js, js_replace, js_trim
from .markdown_inline import strip_inline_markdown_for_tts
from .reference_links import reduce_reference_urls_to_spoken_domain_for_tts
from .shared import strip_emoji_for_tts
from .uk import ukrainian_count

AnnouncementLanguage = Union[bool, str]

UK_ROWS = {"gender": "m", "one": "рядок", "few": "рядки", "many": "рядків"}
UK_COLUMNS = {"gender": "m", "one": "стовпець", "few": "стовпці", "many": "стовпців"}


@dataclass
class ParsedMarkdownTable:
    header: list[str]
    rows: list[list[str]] = field(default_factory=list)


_TABLE_ROW_RE = js(r"^\s*\|.*\|\s*$", "")
# Mirrors the stripper's separator-row shape: cells of 3+ dashes with optional alignment colons,
# pipes optional at the edges.
_TABLE_SEPARATOR_RE = js(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$", "")
_CODE_FENCE_RE = js(r"^\s*(?:```|~~~)", "")
_DIGIT_TOKEN_RE = js(r"\d[\d.,]*\d|\d", "g")

# Bug 827: the line shapes the block layer reads at a line break.
_HEADING_LINE_RE = js(r"^[ \t]{0,3}#{1,6}[ \t]+\S|^[ \t]*(?:\*\*[^*\n]+\*\*|__[^_\n]+__)[ \t]*$", "")
_BULLET_ITEM_LINE_RE = js(r"^[ \t]*[-+*•·][ \t]+\S", "")
_ORDERED_ITEM_LINE_RE = js(r"^[ \t]*\d{1,2}[.)][ \t]+\S", "")


def is_markdown_table_row_line(line: str) -> bool:
    return _TABLE_ROW_RE.test(line)


def is_markdown_table_separator_line(line: str) -> bool:
    return _TABLE_SEPARATOR_RE.test(line)


def is_markdown_code_fence_line(line: str) -> bool:
    return _CODE_FENCE_RE.test(line)


def is_markdown_heading_line(line: str) -> bool:
    """An ATX heading ("## Ergebnis") or a line of bold text alone ("**Rechnung**")."""
    return _HEADING_LINE_RE.test(line)


def is_markdown_bullet_item_line(line: str) -> bool:
    """A bullet item ("- Milch"), also a task item; an ordered item is none."""
    return _BULLET_ITEM_LINE_RE.test(line)


def is_markdown_list_item_line(line: str) -> bool:
    return _BULLET_ITEM_LINE_RE.test(line) or _ORDERED_ITEM_LINE_RE.test(line)


def is_markdown_code_fence_block(raw: str) -> bool:
    first_line = (raw or "").split("\n", 1)[0]
    return _CODE_FENCE_RE.test(first_line)


def _split_table_row_cells(line: str) -> list[str]:
    # Split on unescaped pipes; keep escaped \| as a literal pipe in the cell.
    trimmed = js_trim(line)
    if trimmed.startswith("|"):
        trimmed = trimmed[1:]
    if trimmed.endswith("|"):
        trimmed = trimmed[:-1]
    cells: list[str] = []
    current = ""
    i = 0
    while i < len(trimmed):
        ch = trimmed[i]
        if ch == "\\" and i + 1 < len(trimmed) and trimmed[i + 1] == "|":
            current += "|"
            i += 2
            continue
        if ch == "|":
            cells.append(js_trim(current))
            current = ""
            i += 1
            continue
        current += ch
        i += 1
    cells.append(js_trim(current))
    return cells


# Bug 828: GFM tables without edge pipes ("Name | Punkte\n--- | ---\nAnna | 12").
_UNESCAPED_PIPE_RE = js(r"(?<!\\)\|", "")
_SEPARATOR_CHARACTERS_RE = js(r"^[ \t|:\-]*$", "")
_QUOTE_LINE_RE = js(r"^[ \t]*>", "")


def is_markdown_pipe_line(line: str) -> bool:
    """A line with a pipe that is not escaped: a table row, with or without edge pipes, or prose."""
    return _UNESCAPED_PIPE_RE.test(line)


def may_be_markdown_header_without_edge_pipes(line: str) -> bool:
    """A prose line that may head a table without edge pipes (never a heading, item, quote or fence)."""
    if not is_markdown_pipe_line(line) or _TABLE_ROW_RE.test(line) or _TABLE_SEPARATOR_RE.test(line):
        return False
    return (
        not is_markdown_heading_line(line)
        and not is_markdown_bullet_item_line(line)
        and not _QUOTE_LINE_RE.test(line)
        and not _CODE_FENCE_RE.test(line)
    )


def may_become_markdown_separator(partial_line: str) -> bool:
    return _SEPARATOR_CHARACTERS_RE.test(partial_line)


def is_markdown_separator_for(separator: str, header: str) -> bool:
    """GFM's rule for a header without edge pipes: the separator row below it has as many cells."""
    return _TABLE_SEPARATOR_RE.test(separator) and len(_split_table_row_cells(separator)) == len(
        _split_table_row_cells(header)
    )


def parse_markdown_table(raw: str) -> Optional[ParsedMarkdownTable]:
    """GFM basics: line 1 = header row, line 2 = separator row (mandatory, else None), later lines =
    data rows. Ragged rows are padded with '' to the header width; extra cells are kept. A header
    without edge pipes needs a separator of as many cells and takes every line with a pipe as a row."""
    lines = [line for line in (raw or "").replace("\r\n", "\n").split("\n") if len(js_trim(line)) > 0]
    if len(lines) < 2:
        return None
    with_edge_pipes = _TABLE_ROW_RE.test(lines[0])
    if with_edge_pipes:
        if not _TABLE_SEPARATOR_RE.test(lines[1]):
            return None
    elif not (may_be_markdown_header_without_edge_pipes(lines[0]) and is_markdown_separator_for(lines[1], lines[0])):
        return None
    header = _split_table_row_cells(lines[0])
    if not header:
        return None
    rows: list[list[str]] = []
    for line in lines[2:]:
        if _TABLE_SEPARATOR_RE.test(line):
            continue
        if not (_TABLE_ROW_RE.test(line) if with_edge_pipes else is_markdown_pipe_line(line)):
            continue
        cells = _split_table_row_cells(line)
        while len(cells) < len(header):
            cells.append("")
        rows.append(cells)
    return ParsedMarkdownTable(header=header, rows=rows)


def build_verbalize_optimizer_input(table: ParsedMarkdownTable) -> str:
    """Pipe-free structured representation the verbalize optimizer narrates from."""
    lines = [f"Table columns: {', '.join(table.header)}"]
    for index, row in enumerate(table.rows):
        bound = "; ".join(
            f"{(table.header[cell_index] if cell_index < len(table.header) else '') or f'Column {cell_index + 1}'}"
            f" = {cell or '(empty)'}"
            for cell_index, cell in enumerate(row)
        )
        lines.append(f"Row {index + 1}: {bound}")
    return "\n".join(lines)


def collect_table_digit_tokens(table: ParsedMarkdownTable) -> dict[str, int]:
    counts: dict[str, int] = {}

    def add_from(cell: str) -> None:
        for token in _DIGIT_TOKEN_RE.match_all(cell or ""):
            counts[token] = counts.get(token, 0) + 1

    for cell in table.header:
        add_from(cell)
    for row in table.rows:
        for cell in row:
            add_from(cell)
    return counts


def verify_verbalize_numeric_anchors(raw_narration: str, table: ParsedMarkdownTable) -> bool:
    """Every digit token the raw narration speaks must exist in the table's cell/header multiset,
    occurrence-bounded. Invented totals, deltas or averages fail. Checked before any wordification."""
    budget = collect_table_digit_tokens(table)
    for token in _DIGIT_TOKEN_RE.match_all(raw_narration or ""):
        remaining = budget.get(token, 0)
        if remaining <= 0:
            return False
        budget[token] = remaining - 1
    return True


MAX_NAMED_COLUMNS = 6
MAX_COLUMN_NAME_LENGTH = 40
MAX_COLUMN_NAMES_LENGTH = 120
_COLUMN_NAME_RE = js(r"^[\p{L}\p{N} -]+$", "u")
_BR_TAG_RE = js(r"<br\s*\/?>", "gi")
_HORIZONTAL_SPACE_RUN_RE = js(r"[^\S\n]+", "g")


def _js_length(text: str) -> int:
    """String.prototype.length (UTF-16 code units)."""
    return len(text.encode("utf-16-le")) // 2


def clean_markdown_table_cell_for_speech(cell: str) -> str:
    """A header cell as the announcement speaks about it (Bug 830): a URL becomes its domain, emoji
    go, inline Markdown is read as in prose, a line break tag separates the parts with "; "."""
    reduced, _ = reduce_reference_urls_to_spoken_domain_for_tts(cell or "")
    without_emoji = js_replace(_BR_TAG_RE, strip_emoji_for_tts(reduced), "; ")
    return js_trim(js_replace(_HORIZONTAL_SPACE_RUN_RE, strip_inline_markdown_for_tts(without_emoji), " "))


def _namable_columns(header: Sequence[str]) -> Optional[list[str]]:
    if len(header) == 0 or len(header) > MAX_NAMED_COLUMNS:
        return None
    names = [clean_markdown_table_cell_for_speech(cell) for cell in header]
    namable = all(
        0 < _js_length(name) <= MAX_COLUMN_NAME_LENGTH and _COLUMN_NAME_RE.test(name) for name in names
    )
    return names if namable and _js_length("".join(names)) <= MAX_COLUMN_NAMES_LENGTH else None


def _join_column_names(names: list[str], language: AnnouncementLanguage) -> str:
    last = " і " if language == "uk" else (" und " if language else " and ")
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])}{last}{names[-1]}"


def build_table_announcement(
    rows: int, cols: int, language: AnnouncementLanguage, header: Optional[Sequence[str]] = None
) -> str:
    """Deterministic fail-closed floor of a table: names no cell value, so it can never be wrong."""
    if language == "uk":
        return _build_ukrainian_table_announcement(rows, cols, header)
    is_german = bool(language)
    if is_german:
        row_part = "einer Zeile" if rows == 1 else f"{rows} Zeilen"
    else:
        row_part = "1 row" if rows == 1 else f"{rows} rows"
    names = _namable_columns(header) if header is not None else None
    if names:
        if is_german:
            col_part = f"{'der Spalte' if len(names) == 1 else 'den Spalten'} {_join_column_names(names, True)}"
        else:
            col_part = f"{'the column' if len(names) == 1 else 'the columns'} {_join_column_names(names, False)}"
    elif is_german:
        col_part = "einer Spalte" if cols == 1 else f"{cols} Spalten"
    else:
        col_part = "1 column" if cols == 1 else f"{cols} columns"
    if header is not None and rows == 0:
        return (
            f"Es folgt eine leere Tabelle mit {col_part}. Die Details stehen im Chat."
            if is_german
            else f"An empty table with {col_part} follows. The details are in the chat."
        )
    return (
        f"Es folgt eine Tabelle mit {row_part} und {col_part}. Die Details stehen im Chat."
        if is_german
        else f"A table with {row_part} and {col_part} follows. The details are in the chat."
    )


def _build_ukrainian_table_announcement(rows: int, cols: int, header: Optional[Sequence[str]]) -> str:
    names = _namable_columns(header) if header is not None else None
    col_part = (
        f"{'стовпець' if len(names) == 1 else 'стовпці'} {_join_column_names(names, 'uk')}"
        if names
        else ukrainian_count(cols, UK_COLUMNS)
    )
    if header is not None and rows == 0:
        return f"Далі порожня таблиця: {col_part}. Подробиці в чаті."
    return f"Далі таблиця: {ukrainian_count(rows, UK_ROWS)}, {col_part}. Подробиці в чаті."


# Bug 829: the names a code block announcement speaks for the info string of its fence ("```ts").
CODE_LANGUAGE_NAMES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("bash", "sh", "shell", "zsh", "console"), "Bash"),
    (("powershell", "ps1", "pwsh"), "PowerShell"),
    (("csharp", "cs", "c#"), "C Sharp"),
    (("javascript", "js", "jsx"), "JavaScript"),
    (("typescript", "ts", "tsx"), "TypeScript"),
    (("python", "py"), "Python"),
    (("json",), "JSON"),
    (("yaml", "yml"), "YAML"),
    (("xml",), "XML"),
    (("xaml",), "XAML"),
    (("html",), "HTML"),
    (("css", "scss"), "CSS"),
    (("sql",), "SQL"),
    (("java",), "Java"),
    (("go", "golang"), "Go"),
    (("rust", "rs"), "Rust"),
    (("cpp", "c++"), "C plus plus"),
    (("c",), "C"),
    (("kotlin", "kt"), "Kotlin"),
    (("swift",), "Swift"),
    (("php",), "PHP"),
    (("ruby", "rb"), "Ruby"),
    (("dockerfile", "docker"), "Dockerfile"),
    (("diff", "patch"), "Diff"),
    (("markdown", "md"), "Markdown"),
)
_OPENING_FENCE_RE = js(r"^\s*(?:`{3,}|~{3,})[ \t]*([^\s`~]*)", "")


def _code_language_name(info_string: str) -> Optional[str]:
    for ids, name in CODE_LANGUAGE_NAMES:
        if info_string in ids:
            return name
    return None


def markdown_code_block_info_string(block: str) -> str:
    """The first word behind the opening fence, lower case ("ts" for "```TS"); '' when it names nothing."""
    match = _OPENING_FENCE_RE.search(block or "")
    return (match.group(1) or "").lower() if match else ""


def count_markdown_code_lines(block: str) -> int:
    """The lines that hold something between the fences; an unclosed block counts to its end."""
    lines = (block or "").replace("\r\n", "\n").split("\n")
    end = len(lines) - 1 if len(lines) > 1 and _CODE_FENCE_RE.test(lines[-1]) else len(lines)
    return sum(1 for line in lines[1:end] if len(js_trim(line)) > 0)


def build_code_block_announcement(announcement_language: AnnouncementLanguage, block: Optional[str] = None) -> str:
    """The fail-closed floor of a code block: the language of its info string and its lines."""
    is_german = announcement_language is True
    lines = 0 if block is None else count_markdown_code_lines(block)
    if announcement_language == "uk":
        if lines == 0:
            return "Далі блок коду. Подробиці в чаті."
        code_name = _code_language_name(markdown_code_block_info_string(str(block)))
        language_part = f" мовою {code_name}" if code_name else ""
        return f"Далі блок коду{language_part}: {ukrainian_count(lines, UK_ROWS)}. Подробиці в чаті."
    if lines == 0:
        return (
            "Es folgt ein Codeblock. Die Details stehen im Chat."
            if is_german
            else "A code block follows. The details are in the chat."
        )
    if is_german:
        line_text = "einer Zeile" if lines == 1 else f"{lines} Zeilen"
    else:
        line_text = "1 line" if lines == 1 else f"{lines} lines"
    language = _code_language_name(markdown_code_block_info_string(str(block)))
    if not language:
        return (
            f"Es folgt ein Codeblock mit {line_text}. Die Details stehen im Chat."
            if is_german
            else f"A code block with {line_text} follows. The details are in the chat."
        )
    return (
        f"Es folgt ein Codeblock in {language} mit {line_text}. Die Details stehen im Chat."
        if is_german
        else f"A code block in {language} with {line_text} follows. The details are in the chat."
    )
