"""Table and code speech (table_speech), ported from Genesis3 main cf935b642.

Cases from Genesis3 tests/tts-language-optimizer/markdown-table-parser.test.ts,
tests/speculative-message-stream/speculative-message-stream.test.ts (block classifier and tables without
edge pipes, as whole texts), tests/tts-language-binding/verbalize-announcement-language.test.ts,
tests/tts-language-optimizer-uk/uk-floor-and-binding.test.ts, tests/tts-optimization-guard/sentence-integrity.test.ts,
tests/tts-optimizer-token-limit/cut-at-token-limit.test.ts and tests/tts-language-optimizer/opaque-identifiers.test.ts.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pytest

from omnivoice_tts_server.text_optimizer import service, table_narration
from omnivoice_tts_server.text_optimizer.markdown_table_parser import (
    build_code_block_announcement,
    build_table_announcement,
    build_verbalize_optimizer_input,
    collect_table_digit_tokens,
    is_markdown_code_fence_block,
    is_markdown_separator_for,
    may_be_markdown_header_without_edge_pipes,
    parse_markdown_table,
    verify_verbalize_numeric_anchors,
)
from omnivoice_tts_server.text_optimizer.modes import parse_table_speech_mode, resolve_table_speech_mode
from omnivoice_tts_server.text_optimizer.opaque_identifiers import (
    is_long_opaque_identifier,
    reduce_opaque_identifiers_for_tts,
)
from omnivoice_tts_server.text_optimizer.pipeline import build_deterministic_tts_text
from omnivoice_tts_server.text_optimizer.service import optimize_request_text
from omnivoice_tts_server.text_optimizer.table_narration import NarrationResult
from omnivoice_tts_server.text_optimizer.table_speech import (
    check_verbalize_sentence_integrity,
    plan_narrations,
    segment_table_blocks,
)

EXAMPLE_TABLE = '\n'.join(
    [
        '| Kennzahl | Q2 2026 (Ist) | Q2 2025 (Vorjahr) | Veränderung |',
        '|---|---|---|---|',
        '| Gesamtumsatz | 1.250,00 | 1.180,00 | +5,9 % |',
        '| Materialkosten | 450,00 | 430,00 | +4,7 % |',
    ]
)


def spoken_in(text: str, language: str) -> str:
    return build_deterministic_tts_text(text, language).text


# --- markdown-table-parser.test.ts -------------------------------------------------------------------


def test_parses_the_finance_example() -> None:
    table = parse_markdown_table(EXAMPLE_TABLE)
    assert table.header == ['Kennzahl', 'Q2 2026 (Ist)', 'Q2 2025 (Vorjahr)', 'Veränderung']
    assert len(table.rows) == 2
    assert table.rows[0] == ['Gesamtumsatz', '1.250,00', '1.180,00', '+5,9 %']


def test_alignment_colons_ragged_rows_and_escaped_pipes() -> None:
    table = parse_markdown_table('| A | B |\n|:---|---:|\n| eins |\n| zwei | drei | vier |')
    assert table.header == ['A', 'B']
    assert table.rows[0] == ['eins', '']
    assert table.rows[1] == ['zwei', 'drei', 'vier']
    assert parse_markdown_table('| Wert |\n|---|\n| a\\|b |').rows[0] == ['a|b']


def test_the_separator_row_is_mandatory() -> None:
    assert parse_markdown_table('| a | b |\n| c | d |') is None
    assert parse_markdown_table('| a | b |') is None
    assert parse_markdown_table('Prosa mit | Pipe im Satz.') is None


def test_code_fence_block_detection() -> None:
    assert is_markdown_code_fence_block('```ts\nconst a = 1;\n```')
    assert is_markdown_code_fence_block('~~~\nx\n~~~')
    assert not is_markdown_code_fence_block(EXAMPLE_TABLE)
    assert not is_markdown_code_fence_block('Normale Prosa.')


def test_numeric_anchors() -> None:
    table = parse_markdown_table(EXAMPLE_TABLE)
    tokens = collect_table_digit_tokens(table)
    assert tokens['1.250,00'] == 1 and tokens['2026'] == 1 and tokens['5,9'] == 1
    narration = (
        'Der Gesamtumsatz liegt bei 1.250,00 nach 1.180,00 im Vorjahr, ein Plus von 5,9 %. '
        'Die Materialkosten liegen bei 450,00 nach 430,00, plus 4,7 %.'
    )
    assert verify_verbalize_numeric_anchors(narration, table)
    assert not verify_verbalize_numeric_anchors('Zusammen sind das 1.700,00.', table)
    assert not verify_verbalize_numeric_anchors('450,00 und nochmal 450,00.', table)
    assert not verify_verbalize_numeric_anchors('Der Umsatz beträgt 1250.00.', table)


def test_bilingual_announcements_and_optimizer_input() -> None:
    assert build_table_announcement(2, 4, True) == 'Es folgt eine Tabelle mit 2 Zeilen und 4 Spalten. Die Details stehen im Chat.'
    assert build_table_announcement(1, 1, True) == (
        'Es folgt eine Tabelle mit einer Zeile und einer Spalte. Die Details stehen im Chat.'
    )
    assert build_table_announcement(2, 4, False) == 'A table with 2 rows and 4 columns follows. The details are in the chat.'
    assert build_code_block_announcement(True) == 'Es folgt ein Codeblock. Die Details stehen im Chat.'
    assert build_code_block_announcement(False) == 'A code block follows. The details are in the chat.'
    optimizer_input = build_verbalize_optimizer_input(parse_markdown_table(EXAMPLE_TABLE))
    assert 'Table columns: Kennzahl, Q2 2026 (Ist), Q2 2025 (Vorjahr), Veränderung' in optimizer_input
    assert 'Row 1: Kennzahl = Gesamtumsatz; Q2 2026 (Ist) = 1.250,00;' in optimizer_input
    assert '|' not in optimizer_input
    assert build_verbalize_optimizer_input(parse_markdown_table('| A |  |\n|---|---|\n| x |  | z |')) == (
        'Table columns: A, \nRow 1: A = x; Column 2 = (empty); Column 3 = z'
    )


def test_tables_without_edge_pipes_parse() -> None:
    table = parse_markdown_table('Name | Punkte\n--- | ---\nAnna | 12\n| Ben | 7 |')
    assert table.header == ['Name', 'Punkte'] and table.rows == [['Anna', '12'], ['Ben', '7']]
    assert parse_markdown_table('Name | Punkte\n---\nText') is None
    assert parse_markdown_table('- Name | Punkte\n--- | ---\n- Anna | 12') is None
    assert parse_markdown_table('## Name | Punkte\n--- | ---\nAnna | 12') is None
    assert parse_markdown_table('> Name | Punkte\n--- | ---\nAnna | 12') is None
    assert may_be_markdown_header_without_edge_pipes('Kontakt: Büro | Mobil | Fax stehen im Profil.')
    assert is_markdown_separator_for('--- | ---', 'Name | Punkte')
    assert not is_markdown_separator_for('---', 'Name | Punkte')


def _announce(text: str, is_german) -> str:
    table = parse_markdown_table(text)
    return build_table_announcement(
        len(table.rows) if table else 0, len(table.header) if table else 0, is_german, table.header if table else None
    )


def test_announcement_names_up_to_six_short_columns() -> None:
    one = _announce('| Wert |\n|---|\n| 100 |', True)
    assert one == 'Es folgt eine Tabelle mit einer Zeile und der Spalte Wert. Die Details stehen im Chat.'
    assert spoken_in(one, 'de') == one
    english = _announce('| Metric | Value | Change |\n|---|---|---|\n| Revenue | 100 | +5 % |', False)
    assert english == 'A table with 1 row and the columns Metric, Value and Change follows. The details are in the chat.'
    assert spoken_in(english, 'en') == (
        'A table with one row and the columns Metric, Value and Change follows. The details are in the chat.'
    )
    assert _announce('Name | Punkte\n--- | ---\nAnna | 12\n| Ben | 7 |', True) == (
        'Es folgt eine Tabelle mit 2 Zeilen und den Spalten Name und Punkte. Die Details stehen im Chat.'
    )
    rows = [f'| M{i + 1} | {901 + i} € | 1,{i + 1} kg | 10 h | 14 Zoll |' for i in range(10)]
    laptops = _announce('\n'.join(['| Modell | Preis | Gewicht | Akku | Bildschirm |', '|---|---|---|---|---|', *rows]), True)
    assert laptops == (
        'Es folgt eine Tabelle mit 10 Zeilen und den Spalten Modell, Preis, Gewicht, Akku und Bildschirm. '
        'Die Details stehen im Chat.'
    )
    assert spoken_in(laptops, 'de') == (
        'Es folgt eine Tabelle mit zehn Zeilen und den Spalten Modell, Preis, Gewicht, Akku und Bildschirm. '
        'Die Details stehen im Chat.'
    )
    assert _announce('| E-Mail | Fällig am | Umsatz 2024 |\n|---|---|---|\n| a@b.de | 1. Mai | 12 |', True) == (
        'Es folgt eine Tabelle mit einer Zeile und den Spalten E-Mail, Fällig am und Umsatz 2024. Die Details stehen im Chat.'
    )


def test_announcement_reads_header_cells_as_prose() -> None:
    assert _announce(
        '| **Posten** | [Betrag](https://x.de/b/2024) | `Fällig` | ~~Alt~~ Status 🚀 |\n|---|---|---|---|\n'
        '| Miete | 950 € | 1. Mai | offen |',
        True,
    ) == 'Es folgt eine Tabelle mit einer Zeile und den Spalten Posten, Betrag, Fällig und Status. Die Details stehen im Chat.'


def test_announcement_counts_when_a_name_would_not_read_well() -> None:
    escaped = _announce('| Name | Rolle \\| Team |\n|:---|---:|\n\n| Anna | Leitung |\n|---|---|\n| Ben | Technik |', True)
    assert escaped == 'Es folgt eine Tabelle mit 2 Zeilen und 2 Spalten. Die Details stehen im Chat.'
    assert spoken_in(escaped, 'de') == 'Es folgt eine Tabelle mit zwei Zeilen und zwei Spalten. Die Details stehen im Chat.'
    seven = _announce(
        '| A | B | C | D | E | F | G |\n|---|---|---|---|---|---|---|\n| 1 | 2 | 3 | 4 | 5 | 6 | 7 |\n| 1 | 2 | 3 | 4 | 5 | 6 | 7 |', True
    )
    assert spoken_in(seven, 'de') == 'Es folgt eine Tabelle mit zwei Zeilen und sieben Spalten. Die Details stehen im Chat.'
    counted = 'Es folgt eine Tabelle mit einer Zeile und 2 Spalten. Die Details stehen im Chat.'
    assert _announce('| Name |  |\n|---|---|\n| Anna | 12 |', True) == counted
    assert _announce('| Name, Vorname | Alter |\n|---|---|\n| Weber, Anna | 41 |', True) == counted
    assert _announce('| Eine Spalte mit einem wirklich sehr langen Namen | Kurz |\n|---|---|\n| a | b |', True) == counted
    assert _announce(
        '| Erste Spalte mit einem langen Namen | Zweite Spalte mit einem langen Namen | Dritte Spalte mit einem langen Namen '
        '| Vierte Spalte mit Namen |\n|---|---|---|---|\n| a | b | c | d |',
        True,
    ) == 'Es folgt eine Tabelle mit einer Zeile und 4 Spalten. Die Details stehen im Chat.'
    abbreviations = _announce('| Nr. | Bez. | Std. |\n|---|---|---|\n| 1 | Test | 2 |', True)
    assert abbreviations == 'Es folgt eine Tabelle mit einer Zeile und 3 Spalten. Die Details stehen im Chat.'
    assert spoken_in(abbreviations, 'de') == 'Es folgt eine Tabelle mit einer Zeile und drei Spalten. Die Details stehen im Chat.'
    assert _announce('| Nr. | Bez. | Std. |\n|---|---|---|\n| 1 | Test | 2 |', False) == (
        'A table with 1 row and 3 columns follows. The details are in the chat.'
    )
    assert _announce('| Preis (€) | Gewicht (kg) | Temp. °C |\n|---|---|---|\n| 1 | 2 | 3 |', True) == (
        'Es folgt eine Tabelle mit einer Zeile und 3 Spalten. Die Details stehen im Chat.'
    )
    assert _announce('| Name | Wert |\n| Anna | 12 |', True) == (
        'Es folgt eine Tabelle mit 0 Zeilen und 0 Spalten. Die Details stehen im Chat.'
    )


def test_a_table_without_data_rows_is_announced_as_empty() -> None:
    german = _announce('| Datum | Kunde | Umsatz |\n|---|---|---|', True)
    assert german == 'Es folgt eine leere Tabelle mit den Spalten Datum, Kunde und Umsatz. Die Details stehen im Chat.'
    assert spoken_in(german, 'de') == german
    assert _announce('| Date | Customer |\n|---|---|', False) == (
        'An empty table with the columns Date and Customer follows. The details are in the chat.'
    )
    assert _announce('| A | B | C | D | E | F | G |\n|---|---|---|---|---|---|---|', True) == (
        'Es folgt eine leere Tabelle mit 7 Spalten. Die Details stehen im Chat.'
    )
    assert build_table_announcement(0, 3, True) == 'Es folgt eine Tabelle mit 0 Zeilen und 3 Spalten. Die Details stehen im Chat.'


def test_code_block_announcement_names_language_and_lines() -> None:
    assert build_code_block_announcement(True, '```ts\nconst gesamt = summe(a, b);\n```') == (
        'Es folgt ein Codeblock in TypeScript mit einer Zeile. Die Details stehen im Chat.'
    )
    bash = build_code_block_announcement(True, '```bash\nnpm install\nnpm run build\nnpm test\n```')
    assert bash == 'Es folgt ein Codeblock in Bash mit 3 Zeilen. Die Details stehen im Chat.'
    assert spoken_in(bash, 'de') == 'Es folgt ein Codeblock in Bash mit drei Zeilen. Die Details stehen im Chat.'
    assert build_code_block_announcement(True, '```c++\nint main() {}\n```') == (
        'Es folgt ein Codeblock in C plus plus mit einer Zeile. Die Details stehen im Chat.'
    )
    assert build_code_block_announcement(True, '```python\nprint(1)\nprint(2)') == (
        'Es folgt ein Codeblock in Python mit 2 Zeilen. Die Details stehen im Chat.'
    )
    assert build_code_block_announcement(False, '~~~ PS1\nGet-Date\n\nGet-Location\n~~~') == (
        'A code block in PowerShell with 2 lines follows. The details are in the chat.'
    )
    english = build_code_block_announcement(False, '```\nls -la\n```')
    assert english == 'A code block with 1 line follows. The details are in the chat.'
    assert spoken_in(english, 'en') == 'A code block with one line follows. The details are in the chat.'
    assert build_code_block_announcement(True, '```foo\na\n\nb\n```') == 'Es folgt ein Codeblock mit 2 Zeilen. Die Details stehen im Chat.'
    assert build_code_block_announcement(True, '```text\nNur ein Hinweis\n```') == (
        'Es folgt ein Codeblock mit einer Zeile. Die Details stehen im Chat.'
    )
    assert build_code_block_announcement(True, '```bash\n\n```') == 'Es folgt ein Codeblock. Die Details stehen im Chat.'


@pytest.mark.parametrize(
    'identifier,spoken',
    [
        ('bash', 'Bash'), ('powershell', 'PowerShell'), ('csharp', 'C Sharp'), ('javascript', 'JavaScript'),
        ('typescript', 'TypeScript'), ('python', 'Python'), ('json', 'J-S-O-N'), ('yaml', 'YAML'), ('xml', 'X-M-L'),
        ('xaml', 'XAML'), ('html', 'H-T-M-L'), ('css', 'C-S-S'), ('sql', 'S-Q-L'), ('java', 'Java'), ('go', 'Go'),
        ('rust', 'Rust'), ('cpp', 'C plus plus'), ('c', 'C'), ('kotlin', 'Kotlin'), ('swift', 'Swift'), ('php', 'PHP'),
        ('ruby', 'Ruby'), ('dockerfile', 'Dockerfile'), ('diff', 'Diff'), ('markdown', 'Markdown'),
    ],
)
def test_every_known_code_language_is_spoken(identifier: str, spoken: str) -> None:
    block = f'```{identifier}\na\nb\nc\n```'
    assert spoken_in(build_code_block_announcement(True, block), 'de') == (
        f'Es folgt ein Codeblock in {spoken} mit drei Zeilen. Die Details stehen im Chat.'
    )
    assert spoken_in(build_code_block_announcement(False, block), 'en') == (
        f'A code block in {spoken} with three lines follows. The details are in the chat.'
    )


def test_ukrainian_announcements() -> None:
    assert build_table_announcement(5, 3, 'uk') == "Далі таблиця: п'ять рядків, три стовпці. Подробиці в чаті."
    assert build_table_announcement(1, 2, 'uk', ['Дата', 'Сума']) == 'Далі таблиця: один рядок, стовпці Дата і Сума. Подробиці в чаті.'
    assert build_table_announcement(0, 1, 'uk', ['Дата']) == 'Далі порожня таблиця: стовпець Дата. Подробиці в чаті.'
    assert build_code_block_announcement('uk') == 'Далі блок коду. Подробиці в чаті.'
    assert build_code_block_announcement('uk', '```ts\nconst a = 1;\nconst b = 2;\n```') == (
        'Далі блок коду мовою TypeScript: два рядки. Подробиці в чаті.'
    )


# --- block classifier (speculative-message-stream.test.ts, whole texts) ------------------------------


def blocks(text: str) -> list[str]:
    return [f'TABLE:{s.text}' if s.kind == 'table' else f'CODE:{s.text}' if s.kind == 'code' else s.text
            for s in segment_table_blocks(text)]


def test_a_table_is_one_block_with_prose_before_and_after() -> None:
    intro = 'Hier sind die Zahlen im Überblick für dich heute:'
    outro = 'Sag Bescheid, wenn du mehr Details brauchst.'
    assert blocks(f'{intro}\n{EXAMPLE_TABLE}\n{outro}') == [intro, f'TABLE:{EXAMPLE_TABLE}', outro]


def test_prose_stays_one_segment() -> None:
    text = 'Ja klar. Das mache ich sofort für dich.\nEinen kurzen Moment bitte noch dazu. Und ein letzter Rest.'
    assert blocks(text) == [text]


def test_a_lone_pipe_line_without_separator_stays_prose() -> None:
    text = '| nur eine Zeile mit Pipes |\nGanz normale Prosa folgt danach hier direkt.'
    assert blocks(text) == [text]
    assert blocks('Davor.\n| a | b |') == ['Davor.\n| a | b |']


def test_a_code_fence_is_one_block() -> None:
    fence = '```ts\nconst gesamt = summe(a, b);\nreturn gesamt;\n```'
    assert blocks(f'Der Code dazu sieht so aus für dich:\n{fence}\nDanach geht es normal weiter im Text.') == [
        'Der Code dazu sieht so aus für dich:',
        f'CODE:{fence}',
        'Danach geht es normal weiter im Text.',
    ]
    # Any later fence line closes it, ``` or ~~~; an unclosed fence runs to the end.
    assert blocks('~~~\na\n```\nweiter') == ['CODE:~~~\na\n```', 'weiter']
    assert blocks('Davor:\n```python\nprint(1)\n\nprint(2)') == ['Davor:', 'CODE:```python\nprint(1)\n\nprint(2)']


def test_a_table_row_follows_its_header() -> None:
    assert blocks('Erster Satz steht komplett hier vorne.\n| Kennzahl | Wert |\n|---|---|\n| Umsatz | 100 |\nFertig ist die Übersicht jetzt.') == [
        'Erster Satz steht komplett hier vorne.',
        'TABLE:| Kennzahl | Wert |\n|---|---|\n| Umsatz | 100 |',
        'Fertig ist die Übersicht jetzt.',
    ]


def test_a_blank_line_ends_the_table_and_a_table_at_the_end_is_flushed() -> None:
    assert blocks(f'{EXAMPLE_TABLE}\n\nDanach kommt noch normale Prosa hier.') == [
        f'TABLE:{EXAMPLE_TABLE}',
        '\nDanach kommt noch normale Prosa hier.',
    ]
    assert blocks(f'Kurze Einleitung steht hier vorne.\n{EXAMPLE_TABLE}')[-1] == f'TABLE:{EXAMPLE_TABLE}'


def test_tables_without_edge_pipes_stay_whole() -> None:
    table = 'Name | Punkte\n--- | ---\nAnna | 12\nBen | 7'
    assert blocks(table) == [f'TABLE:{table}']
    assert blocks('Hier ist die Übersicht der Punkte:\nName | Punkte\n|---|---|\nAnna | 12\n| Ben | 7 |\nDas war es schon.') == [
        'Hier ist die Übersicht der Punkte:',
        'TABLE:Name | Punkte\n|---|---|\nAnna | 12\n| Ben | 7 |',
        'Das war es schon.',
    ]
    assert blocks('Name | Punkte\n--- | ---\nAnna | 12\n\nBen | 7\nDas war es.') == [
        'TABLE:Name | Punkte\n--- | ---\nAnna | 12',
        '\nBen | 7\nDas war es.',
    ]
    assert blocks('| A | B |\n|---|---|\n| 1 | 2 |\n3 | 4\nEnde.') == ['TABLE:| A | B |\n|---|---|\n| 1 | 2 |', '3 | 4\nEnde.']


@pytest.mark.parametrize(
    'text',
    [
        'Kontakt: Büro | Mobil | Fax stehen im Profil.\nDanach kommt mehr dazu hier.',
        'Name | Punkte\n---\nText',
        'Kontakt: Büro | Mobil | Fax stehen im Profil\n---\nDanach mehr dazu.',
        '- Name | Punkte\n--- | ---\n- Anna | 12',
        'Preis in Euro. Menge | Datum\n--- | ---\n12 | heute',
    ],
)
def test_prose_with_pipes_stays_prose(text: str) -> None:
    assert blocks(text) == [text]


def test_crlf_texts_are_segmented_after_the_line_break_unification() -> None:
    outcome = optimize_request_text('Die Werte:\r\nName | Punkte\r\n---|---\r\nAnna | 12\r\n', 'de', table_speech='announce')
    assert outcome.blocks == [{'kind': 'table', 'action': 'announce', 'reason': 'announce_mode', 'rows': 1, 'cols': 2, 'lines': None}]


def _golden_inputs() -> list[str]:
    path = Path(__file__).resolve().parent / 'fixtures' / 'text_optimizer' / 'golden.json.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return sorted({record['input'] for record in json.load(handle)})


def test_segments_give_the_text_back() -> None:
    for text in _golden_inputs() + [EXAMPLE_TABLE, 'a\n\n| x |\n|---|\n\nb', '```\nx']:
        normalized = service._normalize_line_breaks(text)
        if normalized.endswith('\n'):
            normalized = normalized[:-1]
        assert '\n'.join(segment.text for segment in segment_table_blocks(normalized)) == normalized


def test_a_text_without_blocks_speaks_as_with_off() -> None:
    # Every ninth input of the golden corpus that holds no table or code block: 'announce' and
    # 'narrate' give the very outcome of 'off' (and 'off' itself stays the golden pipeline).
    checked = 0
    for text in _golden_inputs()[::9]:
        if any(segment.is_block for segment in segment_table_blocks(service._normalize_line_breaks(text))):
            continue
        plain = optimize_request_text(text, 'de')
        for mode in ('announce', 'narrate'):
            other = optimize_request_text(text, 'de', table_speech=mode)
            assert (other.text, other.applied_rules, other.binding_origin) == (plain.text, plain.applied_rules, plain.binding_origin)
            assert other.blocks == []
        checked += 1
    assert checked > 300


def test_off_keeps_tables_and_code_to_the_markdown_rules() -> None:
    text = 'So geht es:\n\n```python\ndef add(a, b):\n    return a + b\n```\n\nDanach läuft es.'
    off = optimize_request_text(text, 'de')
    assert off.text == 'So geht es:\nDanach läuft es.'
    assert off.table_speech == 'off' and 'table_speech' in off.as_dict() and off.as_dict()['blocks'] is None


# --- the spoken text of a request ---------------------------------------------------------------------


def test_announce_replaces_each_block_and_keeps_the_prose() -> None:
    text = (
        'Hier die Übersicht:\n\n| Name | Preis | Menge |\n|---|---|---|\n| Äpfel | 2,50 € | 3 kg |\n| Birnen | 1,99 € | 2 kg |\n\n'
        'Das kostet 5 € und mehr.\n\n```bash\nnpm install\nnpm test\n```'
    )
    outcome = optimize_request_text(text, 'de', table_speech='announce')
    assert outcome.text == (
        'Hier die Übersicht:\n'
        'Es folgt eine Tabelle mit zwei Zeilen und den Spalten Name, Preis und Menge. Die Details stehen im Chat.\n'
        'Das kostet fünf Euro und mehr.\n'
        'Es folgt ein Codeblock in Bash mit zwei Zeilen. Die Details stehen im Chat.'
    )
    assert outcome.applied_rules == ['table_announcement', 'currency_suffix', 'code_block_announcement']
    assert outcome.blocks == [
        {'kind': 'table', 'action': 'announce', 'reason': 'announce_mode', 'rows': 2, 'cols': 3, 'lines': None},
        {'kind': 'code', 'action': 'announce', 'reason': 'code_block', 'rows': None, 'cols': None, 'lines': 2},
    ]
    assert outcome.as_dict()['table_speech'] == 'announce'


def test_inline_tags_stay_protected_around_blocks() -> None:
    text = 'Um 9 Uhr [laughter] geht es los.\n| A | B |\n|---|---|\n| 1 | 2 |'
    outcome = optimize_request_text(text, 'de', table_speech='announce')
    assert outcome.text.startswith('Um neun Uhr [laughter] geht es los.\nEs folgt eine Tabelle mit einer Zeile')


GERMAN_CODE_ANSWER = (
    'Hier ist der Code, der den Namen holt:\n\n```ts\nconst user = await getUser(id);\nreturn user.name;\n```\n\n'
    'Danach steht der Name in der Variable.'
)


def test_the_announcement_speaks_the_language_of_the_whole_text() -> None:
    # Bug 424: the block itself reads English; the announcement follows the text around it.
    said = optimize_request_text(GERMAN_CODE_ANSWER, 'Auto', table_speech='announce').text
    assert 'Codeblock' in said and 'code block' not in said
    table_answer = 'Die Übersicht der Dienste:\n\n| Name | Status | Server |\n| --- | --- | --- |\n\nMehr gibt es im Moment nicht.'
    said = optimize_request_text(table_answer, 'de', table_speech='announce').text
    assert 'leere Tabelle' in said and not any(word in said for word in ('table', 'column', 'follows'))
    english = GERMAN_CODE_ANSWER.replace('Hier ist der Code, der den Namen holt:', 'Here is the code that fetches the name:').replace(
        'Danach steht der Name in der Variable.', 'After that the name is in the variable.'
    )
    assert 'code block' in optimize_request_text(english, 'Auto', table_speech='announce').text
    ukrainian = optimize_request_text('Ось код:\n```ts\nconst a = 1;\nconst b = 2;\n```\nГотово.', 'uk', table_speech='announce')
    assert ukrainian.text == 'Ось код:\nДалі блок коду мовою TypeScript: два рядки. Подробиці в чаті.\nГотово.'
    # A language the optimizer does not bind announces in English and leaves the prose as written.
    french = optimize_request_text('Voici le code :\n```\nx\n```', 'fr', table_speech='announce')
    assert french.text == 'Voici le code :\nA code block with one line follows. The details are in the chat.'
    assert french.language is None and french.binding_origin == 'unsupported_language'


NARRATED_TABLE = 'Punkte:\n| Name | Punkte |\n|---|---|\n| Anna | 7 |\n| Ben | 9 |\nFertig.'


def narrate(narration: NarrationResult | None, text: str = NARRATED_TABLE):
    return optimize_request_text(text, 'de', table_speech='narrate', narrations={} if narration is None else {0: narration})


def test_narrate_speaks_a_checked_narration() -> None:
    outcome = narrate(NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte.'))
    assert outcome.text == 'Punkte:\nAnna hat sieben Punkte, Ben hat neun Punkte.\nFertig.'
    assert outcome.applied_rules == ['table_narration']
    assert outcome.blocks == [{'kind': 'table', 'action': 'narrate', 'reason': None, 'rows': 2, 'cols': 2, 'lines': None}]


@pytest.mark.parametrize(
    'narration,reason',
    [
        (NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte, zusammen 16.'), 'numeric_anchor_violation'),
        (NarrationResult('Anna hat 7 Punkte, Ben hat', cut_at_limit=True), 'cut_at_token_limit'),
        (NarrationResult('', error='timeout'), 'error_timeout'),
        (NarrationResult('', error='llm_unavailable'), 'error_llm_unavailable'),
        (NarrationResult('🚀'), 'empty_narration'),
        (
            NarrationResult('Anna hat sieben Punkte und ist vorne. Anna hat sieben Punkte und ist vorne. Ben hat 9.'),
            'integrity_duplicated_sentence',
        ),
        (None, 'error_no_narration'),
    ],
)
def test_narrate_falls_back_to_the_announcement(narration, reason) -> None:
    outcome = narrate(narration)
    assert outcome.text == (
        'Punkte:\nEs folgt eine Tabelle mit zwei Zeilen und den Spalten Name und Punkte. Die Details stehen im Chat.\nFertig.'
    )
    assert outcome.blocks == [{'kind': 'table', 'action': 'announce', 'reason': reason, 'rows': 2, 'cols': 2, 'lines': None}]
    assert outcome.applied_rules == ['table_announcement']


def test_narrate_announces_code_empty_and_large_tables_without_a_model() -> None:
    rows = '\n'.join(f'| M{i} | {i} |' for i in range(9))
    wide = '| A | B | C | D | E |\n|---|---|---|---|---|\n| 1 | 2 | 3 | 4 | 5 |'
    text = f'```\nx\n```\n| Datum | Kunde |\n|---|---|\n\n| Modell | Preis |\n|---|---|\n{rows}\n\n{wide}'
    assert plan_narrations(text).requests == {}
    outcome = optimize_request_text(text, 'de', table_speech='narrate', narrations={})
    assert [(block['action'], block['reason']) for block in outcome.blocks] == [
        ('announce', 'code_block'),
        ('announce', 'empty_table'),
        ('announce', 'size_threshold'),
        ('announce', 'size_threshold'),
    ]


def test_the_narration_plan_numbers_the_blocks_in_order() -> None:
    text = '```\nx\n```\n| A | B |\n|---|---|\n| 1 | 2 |\n\nText.\n\n| C |\n|---|\n| 3 |'
    plan = plan_narrations(text)
    assert plan.requests == {
        1: 'Table columns: A, B\nRow 1: A = 1; B = 2',
        2: 'Table columns: C\nRow 1: C = 3',
    }
    outcome = optimize_request_text(
        text, 'en', table_speech='narrate',
        narrations={1: NarrationResult('A is 1 and B is 2.'), 2: NarrationResult('C is 3.')},
    )
    assert outcome.text == 'A code block with one line follows. The details are in the chat.\nA is one and B is two.\nText.\nC is three.'


def test_a_narration_takes_the_opaque_identifier_step() -> None:
    text = '| Bestellung | Betrag |\n|---|---|\n| 305-3607570-9502753 | 12 |'
    outcome = narrate(NarrationResult('Bestellung 305-3607570-9502753 über 12 Euro.'), text)
    assert outcome.text == 'Bestellung drei null fünf und so weiter über zwölf Euro.'


# --- sentence-integrity.test.ts (verbalize) -----------------------------------------------------------

ITEM_1 = 'Der Umsatz stieg im vergangenen Quartal deutlich auf ein neues Hoch.'
ITEM_2 = 'Mit dem Investitionsvolumen soll die internationale Expansion beschleunigt werden.'
ITEM_3 = 'Analysten prognostizieren einen stabilen freien Cashflow pro Jahr.'
SOURCE = f'{ITEM_1} {ITEM_2} {ITEM_3}'


def test_verbalize_skips_the_count_guard_and_keeps_the_duplicate_guard() -> None:
    assert check_verbalize_sentence_integrity(SOURCE, ITEM_1) is None
    assert check_verbalize_sentence_integrity(SOURCE, f'{ITEM_1} {ITEM_1}') == 'duplicated_sentence'
    # A short sentence may repeat, and so may one the source repeats.
    assert check_verbalize_sentence_integrity(SOURCE, 'Ja. Ja.') is None
    assert check_verbalize_sentence_integrity(f'{ITEM_1} {ITEM_1}', f'{ITEM_1} {ITEM_1}') is None


# --- the model call (cut-at-token-limit.test.ts, prompts) ---------------------------------------------


def test_the_verbalize_budget_keeps_its_target_and_twice_its_old_cap() -> None:
    table = parse_markdown_table('| Name | Punkte |\n|---|---|\n| Anna | 7 |\n| Ben | 9 |')
    sent = build_verbalize_optimizer_input(table)
    estimated = table_narration.estimate_content_tokens(sent)
    old_cap = max(160, -(-estimated * 12 // 10))
    max_tokens, target = table_narration.verbalize_token_budget(sent)
    assert target == old_cap * 3 // 4 and max_tokens >= old_cap * 2
    system = table_narration.build_verbalize_system_prompt(target)
    assert system.startswith(table_narration.CURRENT_TTS_OPTIMIZER_PROMPT)
    assert system.count(table_narration.TTS_SEMANTIC_SPEECH_RENDERING_CONTRACT) == 1
    assert table_narration.UNBOUND_LANGUAGE_INSTRUCTION in system
    assert system.endswith(
        f'TOKEN BUDGET: Narrate the whole table within approximately {target} tokens. '
        'Always finish with a complete sentence — never cut off mid-sentence or mid-thought.'
    )
    user = table_narration.build_verbalize_user_message(sent)
    assert f'--- BEGIN TABLE ---\n{sent}\n--- END TABLE ---' in user


def test_strip_filter_artifacts() -> None:
    assert table_narration.strip_filter_artifacts('<think>hm</think> Anna hat 7.') == 'Anna hat 7.'
    assert table_narration.strip_filter_artifacts('```text\nAnna hat 7.\n```') == 'Anna hat 7.'
    assert table_narration.strip_filter_artifacts('<think>never closed') == ''


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _Client:
    calls: list[dict] = []
    finish_reason = 'stop'

    def __init__(self, *args, **kwargs) -> None:
        assert kwargs.get('trust_env') is False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args) -> None:
        return None

    async def get(self, url: str, **kwargs):
        _Client.calls.append({'url': url})
        return _Response({'data': [{'id': 'first-model'}]})

    async def post(self, url: str, json: dict):
        _Client.calls.append({'url': url, 'json': json})
        return _Response({'choices': [{'message': {'content': 'Anna hat 7 Punkte.'}, 'finish_reason': _Client.finish_reason}]})


def test_request_narration_sends_the_genesis_call(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setattr(table_narration.httpx, 'AsyncClient', _Client)
    _Client.calls = []
    settings = SimpleNamespace(vllm_base_url='http://llm:8000/v1/', vllm_model='', runtime_backend='omnivoice')
    result = asyncio.run(table_narration.request_narration('Table columns: Name\nRow 1: Name = Anna', settings))
    assert result == NarrationResult('Anna hat 7 Punkte.')
    assert _Client.calls[0]['url'] == 'http://llm:8000/v1/models'
    body = _Client.calls[1]['json']
    assert _Client.calls[1]['url'] == 'http://llm:8000/v1/chat/completions'
    assert body['model'] == 'first-model' and body['temperature'] == 0.3
    assert body['chat_template_kwargs'] == {'enable_thinking': False}
    assert body['messages'][0]['role'] == 'system' and body['messages'][1]['role'] == 'user'
    _Client.finish_reason = 'length'
    try:
        cut = asyncio.run(table_narration.request_narration('Table columns: Name\nRow 1: Name = Anna', settings))
    finally:
        _Client.finish_reason = 'stop'
    assert cut.cut_at_limit and cut.text == 'Table columns: Name\nRow 1: Name = Anna'
    for mock in (SimpleNamespace(vllm_base_url='mock', vllm_model='m', runtime_backend='omnivoice'),
                 SimpleNamespace(vllm_base_url='http://llm:8000', vllm_model='m', runtime_backend='mock')):
        assert asyncio.run(table_narration.request_narration('x', mock)) == NarrationResult('', error='llm_unavailable')


def test_narrate_tables_runs_concurrently_and_bounds_each_call(monkeypatch) -> None:
    import asyncio

    async def slow(verbalize_input: str, settings, **_session) -> NarrationResult:
        await asyncio.sleep(0.3 if 'fast' in verbalize_input else 5)
        return NarrationResult(verbalize_input)

    monkeypatch.setattr(table_narration, 'request_narration', slow)
    started = time.monotonic()
    results = asyncio.run(
        table_narration.narrate_tables({0: 'fast a', 1: 'fast b', 2: 'slow'}, None, timeout_seconds=1.0)
    )
    assert time.monotonic() - started < 2.5
    assert results[0] == NarrationResult('fast a') and results[1] == NarrationResult('fast b')
    assert results[2] == NarrationResult('', error='timeout')


# --- request flag ---------------------------------------------------------------------------------------


def test_table_speech_flag_parsing_and_precedence() -> None:
    assert parse_table_speech_mode(None) is None
    assert parse_table_speech_mode('') is None and parse_table_speech_mode(' Default ') is None
    assert parse_table_speech_mode('Narrate') == 'narrate'
    for bad in ('llm', 'on', True, 1):
        with pytest.raises(ValueError):
            parse_table_speech_mode(bad)
    assert resolve_table_speech_mode('announce', {'table_speech': 'narrate'}, 'off', 'public') == 'announce'
    assert resolve_table_speech_mode(None, {'table_speech': 'narrate'}, 'announce', 'public') == 'narrate'
    assert resolve_table_speech_mode(None, {}, 'announce', 'public') == 'announce'
    assert resolve_table_speech_mode(None, {}, 'announce', 'benchmark') == 'off'
    assert resolve_table_speech_mode(None, None, 'bogus', 'public') == 'off'


# --- opaque-identifiers.test.ts ---------------------------------------------------------------------


def auto(text: str, language: str | None = 'de') -> str:
    return reduce_opaque_identifiers_for_tts(text, language, abbreviate_long=True).text


@pytest.mark.parametrize(
    'text,language,expected',
    [
        ('nur die Bestellseite von 305-3607570-9502753 öffnen', 'de', 'nur die Bestellseite von drei null fünf und so weiter öffnen'),
        ('Buchungs-ID: 01a1b7fe-4637-7531-b26b-ea589ae218c9 – 192,44 Euro', 'de', 'Buchungs-ID: null eins A eins und so weiter – 192,44 Euro'),
        (
            'Die Datei heißt IMG_20261107_184512_a3f9c2e1.jpg, der Schlüssel ist sk-proj-9fK2xLq7Zt4BvN8mRw3YcA1dE6hJ0uPs.',
            'de',
            'Die Datei heißt IMG und so weiter, der Schlüssel ist sk-proj und so weiter.',
        ),
        (
            'Commit 7cef04133 ist drauf, SHA 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08.',
            'de',
            'Commit sieben C-E-F und so weiter ist drauf, SHA neun F acht sechs und so weiter.',
        ),
        ('Deine Bestellung #305-3607570-9502753 ist unterwegs.', 'de', 'Deine Bestellung drei null fünf und so weiter ist unterwegs.'),
        ('Tracking 1Z999AA10123456784 is on its way.', 'en', 'Tracking one Z nine nine and so on is on its way.'),
        ('Nummer 305-3607570-9502753', '', 'Nummer 305-3607570-9502753'),
        ('Nummer 305-3607570-9502753', None, 'Nummer 305-3607570-9502753'),
        ('Task task_1794285652479_ae6d13 läuft.', 'de', 'Task task und so weiter läuft.'),
        (
            'Datei 20251118_25811-60821_Angebot_Zusatzbuchung_Cottbus.pdf liegt bei.',
            'de',
            'Datei zwei null zwei fünf und so weiter_Angebot_Zusatzbuchung_Cottbus.pdf liegt bei.',
        ),
        (
            'Datei PXL_20230223_204342509.MP.jpg und hf_20260324_153200_95542123-de68-4057-882d-45d33637f48a.png liegen bei.',
            'de',
            'Datei PXL und so weiter und hf und so weiter liegen bei.',
        ),
        ('StrataQ38FN1793027810123456.pdf und doc01449920260724103341.tif', 'de', 'StrataQ und so weiter und doc und so weiter'),
        ('ghp_16C7e42F292c6912E7710c838347Ae178B4a', 'en', 'ghp and so on'),
        ('UUID 0a1b2c3d-beef-cafe-face-0123456789ab ist vergeben.', 'de', 'UUID null A eins B und so weiter ist vergeben.'),
        ('Anhang 8F4C6989-B646-7810-5F83-585B83C0C5E6.png liegt bei.', 'de', 'Anhang acht F vier C und so weiter liegt bei.'),
        (
            'token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c done',
            'en',
            'token E-Y-J-H and so on done',
        ),
        ('Anhang 8f4c6989b64678105f83585b83c0c5e6.png liegt bei.', 'de', 'Anhang acht F vier C und so weiter liegt bei.'),
        ('Clip A001_A003_0430YZ_001.R3D ist da.', 'de', 'Clip A null null eins und so weiter ist da.'),
        (
            'Der Ordner X:\\tmp\\claude\\651fc4acb0c87820\\scratchpad ist leer.',
            'de',
            'Der Ordner X:\\tmp\\claude\\sechs fünf eins F und so weiter\\scratchpad ist leer.',
        ),
        (
            'Der Bucket ist d111111abcdef8.cloudfront.net, bitte merken.',
            'de',
            'Der Bucket ist D eins eins eins und so weiter.cloudfront.net, bitte merken.',
        ),
        ('Bestellung 305-3607570-9502753.ist verschickt', 'de', 'Bestellung drei null fünf und so weiter.ist verschickt'),
        ('Wert 1234567890123456=ok', 'de', 'Wert eins zwei drei vier und so weiter=ok'),
    ],
)
def test_long_opaque_identifiers_are_shortened(text: str, language, expected: str) -> None:
    assert auto(text, language) == expected


@pytest.mark.parametrize(
    'text,language',
    [
        ('Dein Einmalcode ist 482913, Fach 23, PIN 4711. Ruf an unter 0341 2468 1357 oder +49 171 2345678 oder 01712345678.', 'de'),
        ('Rechnungsnummer QGEOPQID-0003, Datum 07.11.2026, 192,44 Euro, 1.234.567,89 und 10.000.000.000.000.000.', 'de'),
        ('RTX4090, iPhone15, A320, B08N5WRWNW, Qwen3.8, GPT-4o, H264, WD-40, ISO-8601, COVID-19, RFC-2616, LH2034, QE65QN90BATXZG, STM32F103C8T6.', 'de'),
        ('gpt-4o-mini-2024-07-18, claude-3-5-sonnet-20241022, CVE-2021-44228, tool_matrix_20260712_2210, i7-13700K, Bug 964, docs/148.', 'en'),
        ('IBAN DE89370400440532013000 oder DE89 3704 0044 0532 0130 00, BIC COBADEFFXXX.', 'de'),
        ('BIC COBADEFFXXX, IBAN DE89-3704-0044-0532-0130-00 oder de89370400440532013000.', 'de'),
        ('Stand 2026-11-07T18-45-12Z, 20261107T184512Z, 2026-11-07, 18:45:12, Version 2.4.1-rc1, IP 192.168.20.146.', 'de'),
        ('EAN 4006381333931, IMEI 356938035643809, 4917123456789@s.whatsapp.net, 555-123-4567, 1-800-222-1222.', 'en'),
        ('face2face, dec2026, abc1234, 1000cc, 3f2a9-c1b7d, A1B2-C3D4, x7k2-9mq4, SAVE20, G-482913.', 'en'),
        ('Deutschland wurde 1954 1974 1990 2014 Weltmeister.', 'de'),
        ('Die Ports 3000 3001 5173 8080 8443 sind belegt. Backup-Codes: 4821 9937 1827 3391 9912 0034', 'de'),
        ('Die Folge 1-1-2-3-5-8-13-21-34-55-89-144 ist Fibonacci. Zeitraum 20261107-20261114. Postleitzahlen 04103-04109-04155-04177.', 'de'),
        (
            'Ich habe Rechnung_2026-10_Telekom_4829130012.pdf, Rechnung_2026-11_Telekom_4829130013.pdf und '
            'Vertrag_Mietwohnung_2019-03-01_unterschrieben.pdf gefunden.',
            'de',
        ),
        ('Die Datei Kontoauszug_2026_10_Girokonto_0532013000.pdf und Teamseite-03-Kreation-hoch-500-x-1042-144x300.jpeg liegen bei.', 'de'),
        (
            'Das Modell Qwen3-235B-A22B-Instruct-2507-FP8 läuft, Wan2_1-T2V-14B_fp8_e4m3fn.safetensors liegt in models, '
            'der Tag manylinux2014_x86_64 passt.',
            'de',
        ),
        ('Installiere numpy-2.1.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl bitte.', 'de'),
        ('Pentanol hat die Formel CH3CH2CH2CH2CH2OH, Insulin C254H377N65O75S6.', 'de'),
        ('Schreib an thomasmueller19850412@gmail.com.', 'de'),
        ('Der MiniMaxH3ReferenceToVideo-Node erwartet das so, Ordner Trikotlaunch23_24_Thi liegt bereit.', 'de'),
        ('Wir empfangen heute **15 Uhr** ein Team. Die Datei **0100_Hintergrund_extra.psd** fehlt, *** 3 Sterne, a ** b 2.', 'de'),
        (
            'Das Hotel **** 120 Euro pro Nacht. Bewertung ***** 45 Rezensionen. Hotel Adlon ***** 2024 ausgezeichnet. '
            'PIN: •••• 30 Tage gültig. Datum xxxx-12-24.',
            'de',
        ),
        ('Super Bowl XXX 1996, Größe XXXL 54, Kapitel 1 ·········· 12.', 'de'),
    ],
)
def test_what_the_listener_needs_stays(text: str, language: str) -> None:
    assert auto(text, language) == text


def test_opaque_identifier_thresholds_and_masks() -> None:
    assert is_long_opaque_identifier('305-3607570-9502753')
    assert not is_long_opaque_identifier('0049-171-2345678')
    assert not is_long_opaque_identifier('123456789012345')
    assert is_long_opaque_identifier('1234567890123456')
    assert not is_long_opaque_identifier('4111-1111-1111-1111')
    assert is_long_opaque_identifier('7cef04133')
    assert not is_long_opaque_identifier('a3f9c2e1')
    assert not is_long_opaque_identifier('7CEF04133')
    assert not is_long_opaque_identifier('DE89370400440532013000')
    assert is_long_opaque_identifier('CMK32GX5M2B5600C36')
    masked = lambda text, language='de': reduce_opaque_identifiers_for_tts(text, language).text  # noqa: E731
    assert masked('bezahlt mit Mastercard •••• 5465 – passt') == 'bezahlt mit Mastercard fünf vier sechs fünf – passt'
    assert masked('Karte **** **** **** 5465 wurde belastet, Konto xxxx-1234.') == (
        'Karte fünf vier sechs fünf wurde belastet, Konto eins zwei drei vier.'
    )
    assert masked('paid with Visa ****5465', 'en') == 'paid with Visa five four six five'
    assert masked('Bezahlt mit **Mastercard •••• 5465** – passt. Zahlungsart: *Visa •••• 5465*, **Visa **** 5465**') == (
        'Bezahlt mit **Mastercard fünf vier sechs fünf** – passt. Zahlungsart: *Visa fünf vier sechs fünf*, '
        '**Visa fünf vier sechs fünf**'
    )
    assert masked('Die Nummer ist 305-3607570-9502753.') == 'Die Nummer ist 305-3607570-9502753.'


def test_opaque_identifiers_stay_linear_on_long_runs() -> None:
    started = time.monotonic()
    for glyph in ('*', '•', 'x', '-', '_', 'a', '7'):
        auto(f'Hier die Zusammenfassung.\n{glyph * 5000}\nAlles erledigt. {glyph * 5000} 5465')
    assert time.monotonic() - started < 2.0
