"""Port of Genesis3 ``src/utils/ttsLanguageOptimizer/uk.ts`` (Ukrainian replace passes, docs/257 §6).

Writes the numbers, dates, times, years, amounts, percentages and units of a Ukrainian text as
words. Only what is unambiguous is written out: the case of a numeral comes from the word right
before the value (a closed set of prepositions and comparatives), the gender of 1 and 2 from the
noun behind it (this module's own unit tables, or an ending with no second reading). Where the
text does not settle that, the digits stay for the voice. Rule names, order and patterns as in
uk.ts; the patterns keep their JS source form (jsre.py).

Ukrainian has no floor/final distinction (uk.ts reads only ``startsInsideLine`` and
``holdListOpener`` of the options).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from .jsre import js, js_trim
from .markdown_line_structure import MarkdownSpokenWords
from .shared import (
    PHONE_NUMBER_PATTERN_SOURCE,
    SpeakPass,
    TtsAlgorithmOptimizationResult,
    TtsOptimizeOptions,
    finalize_optimized_text,
    parse_phone_number_match,
    replace_ordered_sequence_markers,
    replace_with_tracking,
)

# The words the Markdown line pass speaks for a task item's state and a status mark (Bug 826).
UKRAINIAN_MARKDOWN_WORDS = MarkdownSpokenWords(
    task_open='Відкрито', task_done='Виконано', status_yes='Так', status_no='Ні', status_warning='Увага'
)

# Gender: 'm' | 'f' | 'n'. NumeralCase: 'nom' | 'acc' | 'gen' | 'anim' ('anim': the accusative of a
# masculine animate noun, "бачу двох користувачів": the last numeral takes its genitive).

# ---------------------------------------------------------------------------------------------
# Cardinals
# ---------------------------------------------------------------------------------------------

UNITS_NOM = ['нуль', 'один', 'два', 'три', 'чотири', "п'ять", 'шість', 'сім', 'вісім', "дев'ять"]
UNITS_GEN = ['нуля', 'одного', 'двох', 'трьох', 'чотирьох', "п'яти", 'шести', 'семи', 'восьми', "дев'яти"]
TEENS_NOM = [
    'десять',
    'одинадцять',
    'дванадцять',
    'тринадцять',
    'чотирнадцять',
    "п'ятнадцять",
    'шістнадцять',
    'сімнадцять',
    'вісімнадцять',
    "дев'ятнадцять",
]
TEENS_GEN = [f'{word[:-1]}и' for word in TEENS_NOM]
TENS_NOM = ['', '', 'двадцять', 'тридцять', 'сорок', "п'ятдесят", 'шістдесят', 'сімдесят', 'вісімдесят', "дев'яносто"]
TENS_GEN = ['', '', 'двадцяти', 'тридцяти', 'сорока', "п'ятдесяти", 'шістдесяти', 'сімдесяти', 'вісімдесяти', "дев'яноста"]
HUNDREDS_NOM = ['', 'сто', 'двісті', 'триста', 'чотириста', "п'ятсот", 'шістсот', 'сімсот', 'вісімсот', "дев'ятсот"]
HUNDREDS_GEN = ['', 'ста', 'двохсот', 'трьохсот', 'чотирьохсот', "п'ятисот", 'шестисот', 'семисот', 'восьмисот', "дев'ятисот"]


@dataclass(frozen=True, eq=False)
class NounForms:
    """Noun forms after a count: [one, few (2-4), many], and the singular genitive after a fraction.

    ``acc_sg``: the accusative singular where it differs from the nominative (feminine nouns).
    Compared by identity, as the TS objects in a Set."""

    gender: str
    one: str
    few: str
    many: str
    gen_sg: str
    acc_sg: Optional[str] = None


SCALES: tuple[tuple[int, NounForms], ...] = (
    (1_000_000_000_000, NounForms('m', 'трильйон', 'трильйони', 'трильйонів', 'трильйона')),
    (1_000_000_000, NounForms('m', 'мільярд', 'мільярди', 'мільярдів', 'мільярда')),
    (1_000_000, NounForms('m', 'мільйон', 'мільйони', 'мільйонів', 'мільйона')),
    (1_000, NounForms('f', 'тисяча', 'тисячі', 'тисяч', 'тисячі', 'тисячу')),
)


def plural_class(value: int) -> int:
    """0: one ("1", "21"), 1: few ("2"-"4", "22"), 2: many ("5"-"20", "11"-"14", "0")."""
    absolute = -value if value < 0 else value
    last_two = absolute % 100
    last = absolute % 10
    if 11 <= last_two <= 14:
        return 2
    if last == 1:
        return 0
    if 2 <= last <= 4:
        return 1
    return 2


def noun_form_for(forms: NounForms, value: int, grammatical_case: str) -> str:
    """The noun form a count asks for in the given case."""
    kind = plural_class(value)
    if grammatical_case == 'gen':
        return forms.gen_sg if kind == 0 else forms.many
    if grammatical_case == 'acc' and kind == 0:
        return forms.acc_sg if forms.acc_sg is not None else forms.one
    if grammatical_case == 'anim':
        return forms.gen_sg if kind == 0 else forms.many
    return forms.one if kind == 0 else forms.few if kind == 1 else forms.many


def _unit_digit_word(digit: int, gender: str, grammatical_case: str) -> str:
    if digit == 1:
        if grammatical_case == 'gen':
            return 'однієї' if gender == 'f' else 'одного'
        if grammatical_case == 'anim':
            return 'одну' if gender == 'f' else 'одного'
        if gender == 'f':
            return 'одну' if grammatical_case == 'acc' else 'одна'
        return 'одне' if gender == 'n' else 'один'
    if digit == 2:
        if grammatical_case in ('gen', 'anim'):
            return 'двох'
        return 'дві' if gender == 'f' else 'два'
    return UNITS_GEN[digit] if grammatical_case in ('gen', 'anim') else UNITS_NOM[digit]


def _under_thousand_words(value: int, gender: str, grammatical_case: str) -> list[str]:
    genitive = grammatical_case == 'gen'
    words: list[str] = []
    hundreds = value // 100
    rest = value % 100
    if hundreds > 0:
        words.append(HUNDREDS_GEN[hundreds] if genitive else HUNDREDS_NOM[hundreds])
    if 10 <= rest < 20:
        words.append(TEENS_GEN[rest - 10] if genitive else TEENS_NOM[rest - 10])
    else:
        tens = rest // 10
        unit = rest % 10
        if tens > 0:
            words.append(TENS_GEN[tens] if genitive else TENS_NOM[tens])
        if unit > 0:
            words.append(_unit_digit_word(unit, gender, grammatical_case))
    return words


def integer_to_ukrainian_words(value: int, gender: str = 'm', grammatical_case: str = 'nom') -> str:
    """``integerToUkrainianWords``: a whole number in words. Gender and case reach the last numeral
    (and "тисяча")."""
    if value < 0:
        return f'мінус {integer_to_ukrainian_words(-value, gender, grammatical_case)}'
    if value == 0:
        return 'нуля' if grammatical_case == 'gen' else 'нуль'
    words: list[str] = []
    remaining = value
    for scale_value, forms in SCALES:
        if remaining < scale_value:
            continue
        count = remaining // scale_value
        remaining %= scale_value
        # The animate accusative reaches only the last numeral; a scale before it stays nominative.
        scale_case = 'nom' if grammatical_case == 'anim' else grammatical_case
        count_case = scale_case
        # "тисяча", "тисячу", "тисячі" without "одна": the count of one thousand is the noun itself.
        if not (count == 1 and forms.gender == 'f'):
            words.append(integer_to_ukrainian_words(count, forms.gender, count_case))
        words.append(noun_form_for(forms, count, scale_case))
    if remaining > 0:
        words.extend(_under_thousand_words(remaining, gender, grammatical_case))
    return ' '.join(words)


_NON_DIGIT = js(r'\D', 'g')


def spell_ukrainian_digits(digits: str) -> str:
    """``spellUkrainianDigits``: digit by digit ("нуль шість сім")."""
    return ' '.join(UNITS_NOM[int(digit)] for digit in _NON_DIGIT.compiled.sub('', digits or ''))


# ---------------------------------------------------------------------------------------------
# Ordinals
# ---------------------------------------------------------------------------------------------

ORDINAL_UNITS = ['нульов', 'перш', 'друг', 'трет', 'четверт', "п'ят", 'шост', 'сьом', 'восьм', "дев'ят"]
ORDINAL_TEENS = [
    'десят',
    'одинадцят',
    'дванадцят',
    'тринадцят',
    'чотирнадцят',
    "п'ятнадцят",
    'шістнадцят',
    'сімнадцят',
    'вісімнадцят',
    "дев'ятнадцят",
]
ORDINAL_TENS = ['', '', 'двадцят', 'тридцят', 'сороков', "п'ятдесят", 'шістдесят', 'сімдесят', 'вісімдесят', "дев'яност"]
ORDINAL_HUNDREDS = ['', 'сот', 'двохсот', 'трьохсот', 'чотирьохсот', "п'ятисот", 'шестисот', 'семисот', 'восьмисот', "дев'ятисот"]

# OrdinalForm: 'm_nom' | 'f_nom' | 'n_nom' | 'mn_gen' | 'f_gen' | 'mn_loc' | 'f_loc' | 'f_acc' | 'pl_gen_loc'
HARD_ENDINGS = {
    'm_nom': 'ий',
    'f_nom': 'а',
    'n_nom': 'е',
    'mn_gen': 'ого',
    'f_gen': 'ої',
    'mn_loc': 'ому',
    'f_loc': 'ій',
    'f_acc': 'у',
    'pl_gen_loc': 'их',
}
# "третій" is the one soft stem.
SOFT_ENDINGS = {
    'm_nom': 'ій',
    'f_nom': 'я',
    'n_nom': 'є',
    'mn_gen': 'ього',
    'f_gen': 'ьої',
    'mn_loc': 'ьому',
    'f_loc': 'ій',
    'f_acc': 'ю',
    'pl_gen_loc': 'іх',
}


def ordinal_to_ukrainian_words(value, form: str) -> Optional[str]:
    """``ordinalToUkrainianWords``: an ordinal from 0 to 9999; the numerals before the last part stay
    cardinal ("дві тисячі двадцять шостого")."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or int(value) != value:
        return None
    value = int(value)
    if value < 0 or value > 9999:
        return None
    prefix: list[str] = []
    thousands = value // 1000
    rest = value % 1000
    if thousands > 0 and rest == 0:
        stem = f"{'' if thousands == 1 else UNITS_GEN[thousands]}тисячн"
    else:
        if thousands > 0:
            prefix.append(integer_to_ukrainian_words(thousands * 1000))
        hundreds = rest // 100
        last_two = rest % 100
        if last_two == 0:
            stem = ORDINAL_HUNDREDS[hundreds] if hundreds > 0 else ORDINAL_UNITS[0]
        else:
            if hundreds > 0:
                prefix.append(HUNDREDS_NOM[hundreds])
            if last_two < 10:
                stem = ORDINAL_UNITS[last_two]
            elif last_two < 20:
                stem = ORDINAL_TEENS[last_two - 10]
            else:
                tens = last_two // 10
                unit = last_two % 10
                if unit == 0:
                    stem = ORDINAL_TENS[tens]
                else:
                    prefix.append(TENS_NOM[tens])
                    stem = ORDINAL_UNITS[unit]
    ending = SOFT_ENDINGS[form] if stem == 'трет' else HARD_ENDINGS[form]
    return ' '.join([*prefix, f'{stem}{ending}'])


def _capitalize(word: str) -> str:
    return f'{word[0].upper()}{word[1:]}' if word else word


# ---------------------------------------------------------------------------------------------
# The words this module writes: months, units, currencies
# ---------------------------------------------------------------------------------------------

MONTHS_GEN = ['січня', 'лютого', 'березня', 'квітня', 'травня', 'червня', 'липня', 'серпня', 'вересня', 'жовтня', 'листопада', 'грудня']
MONTHS_NOM = ['січень', 'лютий', 'березень', 'квітень', 'травень', 'червень', 'липень', 'серпень', 'вересень', 'жовтень', 'листопад', 'грудень']
MONTHS_LOC = ['січні', 'лютому', 'березні', 'квітні', 'травні', 'червні', 'липні', 'серпні', 'вересні', 'жовтні', 'листопаді', 'грудні']


# Lower case, and capitalised at a sentence start. No /i flag on the patterns that use them: under
# /i the "\p{Lu}" of ABBREVIATION_DOT matches every letter.
def _with_capital(names) -> list[str]:
    return [variant for name in names for variant in (name, _capitalize(name))]


MONTH_GEN_SOURCE = f"(?:{'|'.join(_with_capital(MONTHS_GEN))})"
MONTH_ANY_SOURCE = f"(?:{'|'.join(_with_capital([*MONTHS_GEN, *MONTHS_NOM, *MONTHS_LOC]))})"


def _masculine(one: str, few: str, many: str, gen_sg: str) -> NounForms:
    return NounForms('m', one, few, many, gen_sg)


def _feminine(one: str, acc_sg: str, few: str, many: str, gen_sg: str) -> NounForms:
    return NounForms('f', one, few, many, gen_sg, acc_sg)


KILOMETRE = _masculine('кілометр', 'кілометри', 'кілометрів', 'кілометра')
HOUR = _feminine('година', 'годину', 'години', 'годин', 'години')
MINUTE = _feminine('хвилина', 'хвилину', 'хвилини', 'хвилин', 'хвилини')
SECOND = _feminine('секунда', 'секунду', 'секунди', 'секунд', 'секунди')
DEGREE = _masculine('градус', 'градуси', 'градусів', 'градуса')
PERCENT = _masculine('відсоток', 'відсотки', 'відсотків', 'відсотка')


def _with_tail(forms: NounForms, tail: str) -> NounForms:
    return replace(
        forms,
        one=f'{forms.one} {tail}',
        few=f'{forms.few} {tail}',
        many=f'{forms.many} {tail}',
        gen_sg=f'{forms.gen_sg} {tail}',
        acc_sg=f'{forms.acc_sg} {tail}' if forms.acc_sg else forms.acc_sg,
    )


# Unit symbols after a value. "с" (seconds) is not here: after a number it is also "сторінок" of a
# bibliography ("250 с."). Longer symbols stand before their parts.
UNIT_FORMS: dict[str, NounForms] = {
    'км/год': _with_tail(KILOMETRE, 'на годину'),
    'м/с': _with_tail(_masculine('метр', 'метри', 'метрів', 'метра'), 'за секунду'),
    'км': KILOMETRE,
    'см': _masculine('сантиметр', 'сантиметри', 'сантиметрів', 'сантиметра'),
    'мм': _masculine('міліметр', 'міліметри', 'міліметрів', 'міліметра'),
    'мл': _masculine('мілілітр', 'мілілітри', 'мілілітрів', 'мілілітра'),
    'м': _masculine('метр', 'метри', 'метрів', 'метра'),
    'кг': _masculine('кілограм', 'кілограми', 'кілограмів', 'кілограма'),
    'год': HOUR,
    'г': _masculine('грам', 'грами', 'грамів', 'грама'),
    'л': _masculine('літр', 'літри', 'літрів', 'літра'),
    'хв': MINUTE,
    'сек': SECOND,
    'КБ': _masculine('кілобайт', 'кілобайти', 'кілобайтів', 'кілобайта'),
    'МБ': _masculine('мегабайт', 'мегабайти', 'мегабайтів', 'мегабайта'),
    'ГБ': _masculine('гігабайт', 'гігабайти', 'гігабайтів', 'гігабайта'),
    'ТБ': _masculine('терабайт', 'терабайти', 'терабайтів', 'терабайта'),
    '°C': _with_tail(DEGREE, 'Цельсія'),
    '°С': _with_tail(DEGREE, 'Цельсія'),
    '°': DEGREE,
}
UNIT_SOURCE = '|'.join(UNIT_FORMS)


@dataclass(frozen=True, eq=False)
class Currency:
    main: NounForms
    sub: NounForms


HRYVNIA = Currency(
    main=_feminine('гривня', 'гривню', 'гривні', 'гривень', 'гривні'),
    sub=_feminine('копійка', 'копійку', 'копійки', 'копійок', 'копійки'),
)
CENT = _masculine('цент', 'центи', 'центів', 'цента')
# "євро" does not decline; as an indeclinable loanword for a thing it is neuter ("одне євро").
EURO = Currency(main=NounForms('n', 'євро', 'євро', 'євро', 'євро'), sub=CENT)
DOLLAR = Currency(main=_masculine('долар', 'долари', 'доларів', 'долара'), sub=CENT)
CURRENCIES: dict[str, Currency] = {
    '₴': HRYVNIA,
    'грн': HRYVNIA,
    'UAH': HRYVNIA,
    '€': EURO,
    'EUR': EURO,
    '$': DOLLAR,
    'USD': DOLLAR,
}
CURRENCY_SUFFIX_SOURCE = r'₴|грн|UAH|€|EUR|\$|USD'
CURRENCY_PREFIX_SOURCE = r'₴|€|\$'

AMOUNT_SCALES: dict[str, NounForms] = {
    'тис': SCALES[3][1],
    'млн': SCALES[2][1],
    'млрд': SCALES[1][1],
}


@dataclass
class _KnownNoun:
    gender: str
    forms: set


# The nouns of the tables above, by the forms they show: the gender of a numeral before them
# ("2 години", "1 хвилину", "21 кілометр") is read here. One spelling may be two forms ("години").
KNOWN_NOUNS: dict[str, _KnownNoun] = {}


def _learn_noun(forms: NounForms) -> None:
    def add(word: Optional[str], form: str) -> None:
        if not word:
            return
        key = word.split(' ')[0].lower()
        known = KNOWN_NOUNS.get(key) or _KnownNoun(forms.gender, set())
        known.forms.add(form)
        KNOWN_NOUNS[key] = known

    add(forms.one, 'one')
    add(forms.acc_sg, 'accSg')
    add(forms.few, 'few')
    add(forms.many, 'many')
    add(forms.gen_sg, 'genSg')


def _unique(items) -> list:
    """``new Set([...])`` of objects: first occurrence by identity, in order."""
    seen: set[int] = set()
    out = []
    for item in items:
        if id(item) not in seen:
            seen.add(id(item))
            out.append(item)
    return out


for _forms in _unique([*UNIT_FORMS.values(), HOUR, MINUTE, SECOND, PERCENT, *(forms for _value, forms in SCALES)]):
    _learn_noun(_forms)
for _currency in _unique(CURRENCIES.values()):
    _learn_noun(_currency.main)
    _learn_noun(_currency.sub)
# The calendar nouns a count stands before ("2 дні", "1 тиждень", "3 місяці").
_learn_noun(_feminine('доба', 'добу', 'доби', 'діб', 'доби'))
_learn_noun(_masculine('день', 'дні', 'днів', 'дня'))
_learn_noun(_masculine('тиждень', 'тижні', 'тижнів', 'тижня'))
_learn_noun(_masculine('місяць', 'місяці', 'місяців', 'місяця'))
_learn_noun(_masculine('рік', 'роки', 'років', 'року'))

# The forms of "рік" that make a four-digit number a year; "роки"/"років" count years.
_YEAR_NOUN = js(r'^(?:рік|року|році|р)$', '')

# ---------------------------------------------------------------------------------------------
# Context: the case a preposition governs, the form of the noun behind a value
# ---------------------------------------------------------------------------------------------

# Prepositions and comparatives before a numeral, by the case they give it. Every other
# preposition leaves the value as written: "з" (genitive or instrumental), "у"/"в" (accusative or
# locative), "о", "по", "при", "між" ...
GENITIVE_GOVERNORS = frozenset({
    'до', 'від', 'без', 'для', 'після', 'біля', 'близько', 'протягом', 'крім', 'замість', 'серед', 'навколо', 'щодо',
    'більше', 'менше', 'більш', 'менш',
})
ACCUSATIVE_GOVERNORS = frozenset({'на', 'за', 'про', 'через', 'понад'})
OTHER_PREPOSITIONS = frozenset({
    'з', 'із', 'зі', 'зо', 'у', 'в', 'о', 'об', 'по', 'при', 'між', 'поміж', 'над', 'під', 'перед', 'поза', 'попри', 'к',
})

# Governed: 'nom' | 'acc' | 'gen' | None


def _lower(value: Optional[str]) -> str:
    return (value or '').lower()


def governed_case(previous_word: Optional[str]) -> Optional[str]:
    word = _lower(previous_word)
    if not word:
        return 'nom'
    if word in GENITIVE_GOVERNORS:
        return 'gen'
    if word in ACCUSATIVE_GOVERNORS:
        return 'acc'
    if word in OTHER_PREPOSITIONS:
        return None
    return 'nom'


def _governed_case_around(previous_word: Optional[str], next_word: Optional[str]) -> Optional[str]:
    """As governed_case; "з 100 до 120": "з" before a value that "до" follows means "from" and gives
    the genitive."""
    before = _lower(previous_word)
    if before in ('з', 'із', 'зі') and _lower(next_word) == 'до':
        return 'gen'
    return governed_case(previous_word)


# A noun (or adjective) behind the value in a dative, locative or instrumental ending: the numeral
# would have to follow it ("на 5 серверах", "з 2 файлами", "1 користувачеві").
_OBLIQUE_ENDING = js(r'(?:ах|ях|ами|ями|ові|еві|ою|ею|ому|ім)$', 'u')
_CYRILLIC = js(r'\p{Script=Cyrillic}', 'u')
_OTHER_CASE_ENDING = js(r'[аяіїуюи]$', 'u')
_GENITIVE_MASCULINE_ENDING = js(r'(?:ого|[аяу])$', 'u')
_GENITIVE_FEMININE_ENDING = js(r'(?:ої|[иії])$', 'u')
_MASCULINE_ENDING = js(r'(?:[иі]й|[бгґдзйклмнпрстфхц])$', 'u')
_ANIMATE_ENDING = js(r'ого$', 'u')
_NEUTER_ENDING = js(r'(?:ння|[еєо])$', 'u')
_FEMININE_IA_ENDING = js(r'ія$', 'u')
_GENITIVE_PLURAL_ENDING = js(r'(?:ів|їв|ей)$', 'u')
_A_YA_ENDING = js(r'[ая]$', 'u')
_PLURAL_NOMINATIVE_ENDING = js(r'[иії]$', 'u')
_PLURAL_I_ENDING = js(r'и$', 'u')


@dataclass(frozen=True)
class Agreement:
    gender: str
    grammatical_case: str


def _agreement_for(value: int, governed: Optional[str], next_word: Optional[str]) -> Optional[Agreement]:
    """Gender and case of a count before ``next_word`` in the governed case, or None when the text
    does not settle them. Only 1 and 2 have a gender, only 1 to 4 read the noun's form."""
    agreement = _agreement_from_text(value, governed, next_word)
    known = KNOWN_NOUNS.get(_lower(next_word))
    if not agreement or not known or agreement.grammatical_case == 'anim':
        return agreement
    # A noun of the tables in another form than the count asks for is no count of it ("до 18 години"
    # is a clock time, "5 хвилини" a slip): the digits stay.
    kind = plural_class(value)
    if agreement.grammatical_case == 'gen':
        expected = 'genSg' if kind == 0 else 'many'
    elif kind == 0:
        expected = 'accSg' if agreement.grammatical_case == 'acc' and known.gender == 'f' else 'one'
    else:
        expected = 'few' if kind == 1 else 'many'
    return agreement if expected in known.forms else None


def _agreement_from_text(value: int, governed: Optional[str], next_word: Optional[str]) -> Optional[Agreement]:
    if governed is None:
        return None
    word = _lower(next_word)
    if word and _OBLIQUE_ENDING.test(word):
        return None
    absolute = -value if value < 0 else value
    last = absolute % 10
    last_two = absolute % 100
    settled = Agreement('m', governed)
    if 11 <= last_two <= 14 or last == 0 or last >= 5 or not word:
        # After 5 and up the noun is a genitive plural; a Cyrillic word on another case ending ("на 5
        # поверсі" is the fifth floor, "5 хвилини" a slip) leaves the digits.
        if word and _CYRILLIC.test(word) and word not in KNOWN_NOUNS and _OTHER_CASE_ENDING.test(word):
            return None
        return settled
    known = KNOWN_NOUNS.get(word)
    cyrillic = _CYRILLIC.test(word)
    if last == 1:
        if known:
            if governed == 'gen':
                return Agreement(known.gender, 'gen') if 'genSg' in known.forms else None
            if 'one' in known.forms:
                return Agreement(known.gender, governed)
            if 'accSg' in known.forms:
                return Agreement(known.gender, 'acc')
            return None
        if not cyrillic:
            return None
        if governed == 'gen':
            if _GENITIVE_MASCULINE_ENDING.test(word):
                return Agreement('m', 'gen')
            if _GENITIVE_FEMININE_ENDING.test(word):
                return Agreement('f', 'gen')
            return None
        # A masculine adjective or a noun on a hard consonant ("1 новий", "1 файл"). Not "в", "ч", "ж",
        # "ш", "щ", "ь": "кров", "ніч", "подорож", "суміш", "відповідь" are feminine.
        if _MASCULINE_ENDING.test(word):
            return Agreement('m', governed)
        # "1 нового користувача": the animate accusative is the genitive.
        if _ANIMATE_ENDING.test(word):
            return Agreement('m', 'anim')
        if _NEUTER_ENDING.test(word):
            return Agreement('n', governed)
        if governed == 'nom' and _FEMININE_IA_ENDING.test(word):
            return Agreement('f', 'nom')
        return None
    # 2, 3, 4 and the numbers that end in them.
    if governed == 'gen':
        return settled
    if known:
        return Agreement(known.gender, governed) if 'few' in known.forms else None
    if not cyrillic:
        return None if last == 2 else settled
    # "бачу двох користувачів": only the simple numeral takes the animate accusative; "22 студенти"
    # keeps the nominative, and the text decides which one it is.
    if _GENITIVE_PLURAL_ENDING.test(word):
        return Agreement('m', 'anim') if absolute < 10 else None
    # Neuter plural ("два міста", "два завдання"): "два" as for the masculine.
    if _A_YA_ENDING.test(word):
        return settled
    # "-і" is also the locative singular ("на 3 поверсі"); after a preposition only "-и" is a plural.
    if last != 2 and (_PLURAL_NOMINATIVE_ENDING if governed == 'nom' else _PLURAL_I_ENDING).test(word):
        return settled
    return None


# ---------------------------------------------------------------------------------------------
# Pattern parts
# ---------------------------------------------------------------------------------------------

WORD_CHARS = r"\p{L}'’ʼ"
# The word right before the value, captured when there is one (empty alternative otherwise).
PREVIOUS_WORD = r'(?:(?<=(?<![' + WORD_CHARS + r'-])([' + WORD_CHARS + r'-]+)[ \t ]+)|)'
# The word right after the value, captured when there is one.
NEXT_WORD = r'(?:(?=[ \t ]+([' + WORD_CHARS + r']+))|)'
# A dot of an abbreviation that is no sentence end: mid-sentence it goes with the abbreviation; at
# the end of a line or before a capital it stays in the text as the sentence's.
ABBREVIATION_DOT = r'(?:\.(?![ \t]*(?:$|\n|\p{Lu})))?'
# A whole number: spaced thousands ("1 250 000", also NBSP and narrow NBSP), two or more dotted
# thousands ("1.250.000"), or plain digits. One dotted group ("1.250") is also a decimal elsewhere
# and stays out.
INTEGER_SOURCE = r'\d{1,3}(?:[   ]\d{3})+(?!\d)|\d{1,3}(?:\.\d{3}){2,}(?![\d.])|\d+'
NOT_AFTER_VALUE = r'(?<![\p{L}\p{N}_.,:/@#№+\-–—])'
# Not glued to a letter, a digit, a decimal part or a hyphenated ending ("5-ти", "5-річний").
NOT_BEFORE_VALUE = r'(?![\p{L}\p{N}_]|[.,:]\d|-\p{L})'
# A minus glued to the value, after a blank, a line start or an opening bracket (captured), or no
# sign and the start of a value.
SIGNED_START = r'(?:(?<=^|[\s(])([-−+])(?=\d)|' + NOT_AFTER_VALUE + r')'

_GROUP_SEPARATORS = js(r'[   .]', 'g')
_ALL_DIGITS = js(r'^\d+$', '')
_LEADING_ZERO = js(r'^0\d', '')


def _strip_separators(token: Optional[str]) -> str:
    return _GROUP_SEPARATORS.compiled.sub('', token or '')


def _parse_integer(token: Optional[str]) -> Optional[int]:
    digits = _strip_separators(token)
    if not _ALL_DIGITS.test(digits) or len(digits) > 15:
        return None
    return int(digits)


def _sign_word(sign: Optional[str]) -> str:
    """The word of a sign glued to a value: "мінус", "плюс", or nothing."""
    return 'плюс ' if sign == '+' else 'мінус ' if sign else ''


def _speak_count(token: str, agreement: Optional[Agreement], sign: Optional[str] = None) -> Optional[str]:
    """The value as a count in the given agreement; None leaves it as written."""
    if not agreement:
        return None
    digits = _strip_separators(token)
    # A number with a leading zero is a code ("007"), read digit by digit.
    if _LEADING_ZERO.test(digits):
        return None if sign else spell_ukrainian_digits(digits)
    value = _parse_integer(token)
    if value is None:
        return None
    words = integer_to_ukrainian_words(value, agreement.gender, agreement.grammatical_case)
    return f'{_sign_word(sign)}{words}'


_DENOMINATORS = {1: ('десята', 'десятих'), 2: ('сота', 'сотих'), 3: ('тисячна', 'тисячних')}


def _speak_decimal(whole: str, fraction: str) -> Optional[str]:
    """"3,5" as "три цілих п'ять десятих"; up to three decimals, more are read after "кома"."""
    whole_value = _parse_integer(whole)
    if whole_value is None or not _ALL_DIGITS.test(fraction):
        return None
    if len(fraction) > 3:
        return f'{integer_to_ukrainian_words(whole_value)} кома {spell_ukrainian_digits(fraction)}'
    fraction_value = int(fraction)
    denominator_one, denominator_many = _DENOMINATORS[len(fraction)]
    whole_words = f"{integer_to_ukrainian_words(whole_value, 'f')} {'ціла' if plural_class(whole_value) == 0 else 'цілих'}"
    fraction_words = (
        f"{integer_to_ukrainian_words(fraction_value, 'f')} "
        f'{denominator_one if plural_class(fraction_value) == 0 else denominator_many}'
    )
    return f'{whole_words} {fraction_words}'


_ALL_ZEROS = js(r'^0+$', '')


def _is_ambiguous_decimal(whole: str, fraction: str) -> bool:
    """A three-digit fraction after a whole number other than zero ("1,250") is also an English
    thousand; it stays as written."""
    return len(fraction) == 3 and not _ALL_ZEROS.test(whole)


def _speak_quantity(
    sign: Optional[str], whole: str, fraction: Optional[str], forms: NounForms, governed: Optional[str]
) -> Optional[str]:
    """A value (integer or decimal) with its noun forms in the governed case."""
    if governed is None:
        return None
    minus = _sign_word(sign)
    if fraction is not None:
        # A decimal in an oblique case would decline both parts; only the plain case is read.
        if governed not in ('nom', 'acc'):
            return None
        if _is_ambiguous_decimal(whole, fraction):
            return None
        decimal = _speak_decimal(whole, fraction)
        return f'{minus}{decimal} {forms.gen_sg}' if decimal else None
    value = _parse_integer(whole)
    if value is None:
        return None
    if sign and governed != 'nom':
        return None
    grammatical_case = governed
    return (
        f'{minus}{integer_to_ukrainian_words(value, forms.gender, grammatical_case)} '
        f'{noun_form_for(forms, value, grammatical_case)}'
    )


def _speak_phone_number(match: str) -> Optional[str]:
    parsed = parse_phone_number_match(match)
    if not parsed:
        return None
    plus, digits = parsed
    spoken = spell_ukrainian_digits(digits)
    return f'плюс {spoken}' if plus else spoken


def _day_form_for(previous_word: Optional[str], punctuation: Optional[str]) -> str:
    """The day of a date: genitive as a time ("2 грудня зустріч"), nominative as a label or after
    "на"/"по"."""
    word = _lower(previous_word)
    if punctuation or word in ('на', 'за', 'про', 'по'):
        return 'n_nom'
    return 'mn_gen'


def _speak_year_genitive(year_token: str) -> Optional[str]:
    year = int(year_token)
    if year < 1000 or year > 9999:
        return None
    words = ordinal_to_ukrainian_words(year, 'mn_gen')
    return f'{words} року' if words else None


def _speak_day_month_year(day: int, month: int, year_token: Optional[str], day_form: str) -> Optional[str]:
    if day < 1 or day > 31 or month < 1 or month > 12:
        return None
    day_words = ordinal_to_ukrainian_words(day, day_form)
    if not day_words:
        return None
    head = f'{day_words} {MONTHS_GEN[month - 1]}'
    if year_token is None:
        return head
    year = _speak_year_genitive(year_token)
    return f'{head} {year}' if year else None


def _time_form_for(previous_word: Optional[str]) -> Optional[str]:
    """The case of a clock time: "о чотирнадцятій", "до чотирнадцятої", "на чотирнадцяту"."""
    word = _lower(previous_word)
    if not word:
        return 'f_nom'
    if word in ('о', 'об'):
        return 'f_loc'
    if word in ('до', 'після', 'з', 'із', 'зі', 'від', 'близько', 'біля', 'протягом'):
        return 'f_gen'
    if word in ('на', 'за', 'через', 'про', 'по'):
        return 'f_acc'
    if word in OTHER_PREPOSITIONS or word in GENITIVE_GOVERNORS or word in ACCUSATIVE_GOVERNORS:
        return None
    return 'f_nom'


# The unit words of a span after a clock-like pair ("1:30 год" is a duration, not a time).
_DURATION_WORD_AFTER = js(r'^(?:год|годин|хв|хвилин|сек|секунд)', 'u')
# The parts of the day after an hour of the clock ("9 ранку", "6 вечора", "2 ночі").
CLOCK_PART_OF_DAY = frozenset({'ранку', 'вечора', 'ночі'})


def _speak_clock_time(hour_token: str, minute_token: str, form: Optional[str]) -> Optional[str]:
    hour = int(hour_token)
    minute = int(minute_token)
    # Hour 0 ("00:30") has no settled spoken form; it stays for the voice.
    if not form or hour < 1 or hour > 23 or minute < 0 or minute > 59:
        return None
    hour_words = ordinal_to_ukrainian_words(hour, form)
    if not hour_words:
        return None
    if minute == 0:
        return hour_words
    # The minutes are a count of "хвилина" and stay nominative in every case ("о чотирнадцятій тридцять").
    minute_words = (
        f"нуль {integer_to_ukrainian_words(minute, 'f')}" if minute < 10 else integer_to_ukrainian_words(minute, 'f')
    )
    return f'{hour_words} {minute_words}'


_SUFFIX_GO = js(r'го$', 'u')
_SUFFIX_MU = js(r'му$', 'u')
_SUFFIX_YI = js(r'ї$', 'u')
_SUFFIX_IY = js(r'ій$', 'u')
_SUFFIX_Y = js(r'й$', 'u')
_SUFFIX_A = js(r'[ая]$', 'u')
_SUFFIX_U = js(r'[ую]$', 'u')
_SUFFIX_E = js(r'[еє]$', 'u')
_SUFFIX_KH = js(r'х$', 'u')


def _ordinal_form_of_suffix(value: int, suffix: str) -> Optional[str]:
    """The ordinal form a written suffix shows ("5-й", "2-га", "3-тє", "4-го", "5-му", "1-ї", "2-гу")."""
    tail = suffix.lower()
    if _SUFFIX_GO.test(tail):
        return 'mn_gen'
    if _SUFFIX_MU.test(tail):
        return 'mn_loc'
    if _SUFFIX_YI.test(tail):
        return 'f_gen'
    if _SUFFIX_IY.test(tail):
        return 'm_nom' if value % 10 == 3 and value % 100 != 13 else 'f_loc'
    if _SUFFIX_Y.test(tail):
        return 'm_nom'
    if _SUFFIX_A.test(tail):
        return 'f_nom'
    if _SUFFIX_U.test(tail):
        return 'f_acc'
    if _SUFFIX_E.test(tail):
        return 'n_nom'
    # "1990-х", "20-х": a decade. After 2, 3, 4 "-х" is the cardinal ("2-х" is "двох").
    if _SUFFIX_KH.test(tail):
        return 'pl_gen_loc' if value >= 10 and value % 10 == 0 else None
    return None


_FOUR_DIGITS = js(r'^\d{4}$', '')


def _may_be_year(token: str, next_word: str) -> bool:
    """Four plain digits from 1000 to 2999 may be a year ("у 2026", "2020–2025", "Windows 2000"); they
    are read as a count only before a noun that the count settles: one of the tables, or a genitive
    plural ("2000 користувачів"). ``next_word`` is the following word in lower case."""
    if not _FOUR_DIGITS.test(token):
        return False
    value = int(token)
    if value < 1000 or value > 2999:
        return False
    if not next_word or _YEAR_NOUN.test(next_word):
        return True
    return next_word not in KNOWN_NOUNS and not _GENITIVE_PLURAL_ENDING.test(next_word)


def _speak_version_part(part: str) -> str:
    return spell_ukrainian_digits(part) if _LEADING_ZERO.test(part) else integer_to_ukrainian_words(int(part))


# ---------------------------------------------------------------------------------------------
# The passes, in the order they run (replace mode) and are tried (hint mode)
# ---------------------------------------------------------------------------------------------


def _speak_date_dotted(_match, punctuation=None, previous_word=None, day_token=None, month_token=None, year_token=None, *_r):
    return _speak_day_month_year(int(day_token), int(month_token), year_token, _day_form_for(previous_word, punctuation))


def _speak_date_iso(_match, punctuation=None, previous_word=None, year_token=None, month_token=None, day_token=None, *_r):
    return _speak_day_month_year(int(day_token), int(month_token), year_token, _day_form_for(previous_word, punctuation))


_DOTTED_THOUSANDS_ONLY = js(r'^\d{1,3}(?:\.\d{3}){2,}$', '')


def _speak_version(match, short_prefix=None, short_first=None, short_second=None, prefix=None, first=None,
                   second=None, third=None, fourth=None, *_r):
    # "1.250.000" is dotted thousands (integer_uk), not a version.
    if _DOTTED_THOUSANDS_ONLY.test(match):
        return None
    candidates = [short_first, short_second] if short_first is not None else [first, second, third, fourth]
    parts = [part for part in candidates if part is not None]
    spoken = ' крапка '.join(_speak_version_part(part) for part in parts)
    return f'версія {spoken}' if short_prefix or prefix else spoken


def _speak_date_day_month(_match, punctuation=None, previous_word=None, first_token=None, dash=None, connector=None,
                          day_token=None, month_name=None, year_token=None, *_r):
    month = MONTHS_GEN.index(month_name.lower()) + 1 if month_name.lower() in MONTHS_GEN else 0
    day = int(day_token)
    if first_token is None:
        governed = _lower(previous_word)
        # "з 2 грудня" (from), "у 2 грудня"? The day after "з" is the genitive, the others stay.
        if governed in ('з', 'із', 'зі', 'від', 'до', 'після', 'протягом'):
            form = 'mn_gen'
        elif governed in OTHER_PREPOSITIONS and governed not in ('по',):
            form = None
        else:
            form = _day_form_for(previous_word, punctuation)
        return _speak_day_month_year(day, month, year_token, form) if form else None
    first = int(first_token)
    if first < 1 or first > 31 or first >= day:
        return None
    first_words = ordinal_to_ukrainian_words(first, 'mn_gen')
    # "1–5 грудня" is "з першого по п'яте грудня"; "по"/"до" keep their own case.
    to_genitive = connector is not None and connector.lower() == 'до'
    rest = _speak_day_month_year(day, month, year_token, 'mn_gen' if to_genitive else 'n_nom')
    if not first_words or not rest:
        return None
    if dash:
        return f"{'' if _lower(previous_word) == 'з' else 'з '}{first_words} по {rest}"
    return f'{first_words} {connector} {rest}'


def _speak_date_month_year(_match, month_name=None, year_token=None, *_r):
    year = _speak_year_genitive(year_token)
    return f'{month_name} {year}' if year else None


def _speak_year(_match, previous_word=None, year_token=None, noun=None, *_r):
    year = int(year_token)
    if year < 1000:
        return None
    before = _lower(previous_word)
    if noun == 'року':
        form, word = 'mn_gen', 'року'
    elif noun == 'році':
        form, word = 'mn_loc', 'році'
    elif noun == 'рік':
        if plural_class(year) == 0:
            return None
        form, word = 'm_nom', 'рік'
    elif before in ('у', 'в'):
        form, word = 'mn_loc', 'році'
    elif before in ACCUSATIVE_GOVERNORS:
        form, word = 'm_nom', 'рік'
    elif before in OTHER_PREPOSITIONS and before not in ('з', 'із', 'зі'):
        return None
    else:
        form, word = 'mn_gen', 'року'
    words = ordinal_to_ukrainian_words(year, form)
    return f'{words} {word}' if words else None


def _speak_time_range(_match, previous_word=None, from_hour=None, from_minute=None, to_hour=None, to_minute=None, *_r):
    if governed_case(previous_word) != 'nom' or _time_form_for(previous_word) != 'f_nom':
        return None
    start = _speak_clock_time(from_hour, from_minute, 'f_gen')
    end = _speak_clock_time(to_hour, to_minute, 'f_gen')
    return f'з {start} до {end}' if start and end else None


def _speak_time(_match, previous_word=None, hour_token=None, minute_token=None, next_word=None, *_r):
    if next_word and _DURATION_WORD_AFTER.test(next_word.lower()):
        return None
    return _speak_clock_time(hour_token, minute_token, _time_form_for(previous_word))


def _speak_ordinal(_match, value_token=None, suffix=None, *_r):
    value = int(value_token)
    form = _ordinal_form_of_suffix(value, suffix)
    return ordinal_to_ukrainian_words(value, form) if form else None


PASSES_BEFORE_LIST_MARKERS: list[SpeakPass] = [
    SpeakPass('phone_number_uk', js(PHONE_NUMBER_PATTERN_SOURCE, 'gu'), lambda match, *_r: _speak_phone_number(match)),
    # "02.12.2026", "2.12.2026 р.": the day as an ordinal, the month in the genitive, the year as a
    # genitive ordinal with "року".
    SpeakPass(
        'date_uk_dotted',
        js(
            r'(?:(?<=([:—–])[ \t ]*)|)' + PREVIOUS_WORD
            + r'(?<![\p{N}.,])(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.(\d{4})(?![\p{N}]|[.,]\d)(?:[ \t ]+(?:року|р)(?![\p{L}])'
            + ABBREVIATION_DOT + r')?',
            'gu',
        ),
        _speak_date_dotted,
    ),
    # ISO "2026-12-02"; a time stamp ("2026-12-02T14:30") stays.
    SpeakPass(
        'date_uk_iso',
        js(
            r'(?:(?<=([:—–])[ \t ]*)|)' + PREVIOUS_WORD
            + r'(?<![\p{N}.,/-])(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![\p{N}]|[.,:-]\d|T\d)',
            'gu',
        ),
        _speak_date_iso,
    ),
    # "v2.4", "1.2.3", "3.122.1": the parts as numbers with "крапка". A bare two-part "2.4" is also
    # a decimal or a date and stays.
    SpeakPass(
        'version_uk',
        js(
            r'(?<![\p{L}\p{N}_.,])(?:([vV])(\d{1,3})\.(\d{1,4})(?!\d|\.\d)|([vV])?(\d{1,3})\.(\d{1,3})\.(\d{1,4})(?:\.(\d{1,4}))?)(?![\p{N}]|[.,]\d)',
            'gu',
        ),
        _speak_version,
    ),
    # "2 грудня", "2 грудня 2026 року", "1–5 грудня", "з 1 по 5 грудня", "до 5 грудня".
    SpeakPass(
        'date_uk_day_month',
        js(
            r'(?:(?<=([:—–])[ \t ]*)|)' + PREVIOUS_WORD
            + r'(?<![\p{L}\p{N}_.,:-])(?:(\d{1,2})(?:[ \t ]*([–—-])[ \t ]*|[ \t ]+(по|до)[ \t ]+))?(\d{1,2})[ \t ]+('
            + MONTH_GEN_SOURCE
            + r')(?![\p{L}])(?:[ \t ]+(\d{4})(?![\p{N}]|[.,]\d)(?:[ \t ]+(?:року|р)(?![\p{L}])'
            + ABBREVIATION_DOT + r')?)?',
            'gu',
        ),
        _speak_date_day_month,
    ),
    # "грудень 2026", "у грудні 2026 року", "з січня 2027": the year after a month name.
    SpeakPass(
        'date_uk_month_year',
        js(
            r'(?<![\p{L}])(' + MONTH_ANY_SOURCE
            + r')[ \t ]+(\d{4})(?![\p{N}]|[.,]\d)(?:[ \t ]+(?:року|р)(?![\p{L}])' + ABBREVIATION_DOT + r')?',
            'gu',
        ),
        _speak_date_month_year,
    ),
    # "2026 року", "у 2026 році", "2026 рік", "2026 р.": the year as an ordinal in the case of its
    # noun; "р." takes the case of the preposition. "2021 рік" stays: a count of 2021 years reads
    # the same noun.
    SpeakPass(
        'year_uk',
        js(PREVIOUS_WORD + NOT_AFTER_VALUE + r'(\d{4})[ \t ]+(року|році|рік|р)(?![\p{L}])' + ABBREVIATION_DOT, 'gu'),
        _speak_year,
    ),
    # "9:00–18:00" is "з дев'ятої до вісімнадцятої" (only without a preposition in front).
    SpeakPass(
        'time_uk_range',
        js(
            PREVIOUS_WORD
            + r'(?<![\p{L}\p{N}.,:])([01]?\d|2[0-3]):([0-5]\d)[ \t ]*[–—-][ \t ]*([01]?\d|2[0-3]):([0-5]\d)(?![\p{N}]|[.,:]\d)',
            'gu',
        ),
        _speak_time_range,
    ),
    # "14:30" is "чотирнадцята тридцять", "о 14:30" "о чотирнадцятій тридцять".
    SpeakPass(
        'time_uk',
        js(PREVIOUS_WORD + r'(?<![\p{L}\p{N}.,:])([01]?\d|2[0-3]):([0-5]\d)(?![\p{N}]|[.,:]\d)' + NEXT_WORD, 'gu'),
        _speak_time,
    ),
    # "5-й", "2-га", "3-тє", "21-го", "5-му", "1-ї", "2-гу": the suffix shows gender and case.
    SpeakPass('ordinal_uk', js(r'(?<![\p{L}\p{N}_.,:/-])(\d{1,4})-([а-яіїєґ]{1,3})(?![\p{L}\p{N}])', 'gu'), _speak_ordinal),
]


def _speak_amount(currency: Optional[Currency], whole_token: str, cents_token: Optional[str], governed: Optional[str]) -> Optional[str]:
    if not currency or governed is None:
        return None
    whole = _parse_integer(whole_token)
    if whole is None:
        return None
    cents = 0 if cents_token is None else int(cents_token)
    parts: list[str] = []
    if whole > 0 or cents == 0:
        parts.append(
            f'{integer_to_ukrainian_words(whole, currency.main.gender, governed)} {noun_form_for(currency.main, whole, governed)}'
        )
    if cents > 0:
        parts.append(
            f'{integer_to_ukrainian_words(cents, currency.sub.gender, governed)} {noun_form_for(currency.sub, cents, governed)}'
        )
    return ' '.join(parts)


def _speak_amount_scale(_match, previous_word=None, count_token=None, fraction=None, scale_token=None, currency_token=None, *_r):
    scale = AMOUNT_SCALES.get(scale_token)
    words = _speak_quantity(None, count_token, fraction, scale, governed_case(previous_word)) if scale else None
    currency = CURRENCIES.get(currency_token) if currency_token else None
    return f'{words} {currency.main.many}' if words and currency else words


_COMMAS = js(r',', 'g')


def _speak_currency_prefix(_match, previous_word=None, symbol=None, whole_token=None, cents_token=None, *_r):
    return _speak_amount(CURRENCIES.get(symbol), _COMMAS.compiled.sub('', whole_token), cents_token, governed_case(previous_word))


def _speak_currency_suffix(_match, previous_word=None, whole_token=None, cents_token=None, symbol=None, *_r):
    return _speak_amount(CURRENCIES.get(symbol), whole_token, cents_token, governed_case(previous_word))


def _speak_percent(_match, previous_word=None, sign=None, whole_token=None, fraction=None, *_r):
    return _speak_quantity(sign, whole_token, fraction, PERCENT, governed_case(previous_word))


def _speak_unit(_match, previous_word=None, sign=None, whole_token=None, fraction=None, unit=None, *_r):
    forms = UNIT_FORMS.get(unit)
    governed = governed_case(previous_word)
    # "до 18 год." is a clock time as often as a span of hours: it stays.
    if unit == 'год' and governed == 'gen':
        return None
    return _speak_quantity(sign, whole_token, fraction, forms, governed) if forms else None


def _speak_number_range(_match, previous_word=None, from_token=None, to_token=None, unit=None, next_word=None, *_r):
    start = _parse_integer(from_token)
    end = _parse_integer(to_token)
    if start is None or end is None or start >= end or _LEADING_ZERO.test(from_token) or _LEADING_ZERO.test(to_token):
        return None
    governed = governed_case(previous_word)
    if unit is not None:
        if unit == '%':
            forms = PERCENT
        else:
            forms = UNIT_FORMS.get(unit)
            if forms is None and unit in CURRENCIES:
                forms = CURRENCIES[unit].main
        if not forms or governed is None or (unit == 'год' and governed == 'gen'):
            return None
        from_words = integer_to_ukrainian_words(start, forms.gender, governed)
        to_words = integer_to_ukrainian_words(end, forms.gender, governed)
        return f'{from_words} – {to_words} {noun_form_for(forms, end, governed)}'
    if next_word and (next_word in AMOUNT_SCALES or next_word in UNIT_FORMS or next_word in CURRENCIES):
        return None
    following = _lower(next_word)
    if _may_be_year(from_token, following) or _may_be_year(to_token, following):
        return None
    from_words = _speak_count(from_token, _agreement_for(start, governed, next_word))
    to_words = _speak_count(to_token, _agreement_for(end, governed, next_word))
    return f'{from_words} – {to_words}' if from_words and to_words else None


def _speak_from_to(_match, previous_word=None, from_token=None, to_token=None, next_word=None, *_r):
    before = _lower(previous_word)
    following = _lower(next_word)
    if before not in ('від', 'з', 'із', 'зі') or not following or governed_case(following) != 'nom':
        return None
    if _may_be_year(from_token, following) or _may_be_year(to_token, following):
        return None
    start = _parse_integer(from_token)
    end = _parse_integer(to_token)
    if start is None or end is None:
        return None
    from_words = _speak_count(from_token, _agreement_for(start, 'gen', next_word))
    to_words = _speak_count(to_token, _agreement_for(end, 'gen', next_word))
    return f'{from_words} до {to_words}' if from_words and to_words else None


def _speak_decimal_pass(_match, previous_word=None, sign=None, whole=None, fraction=None, *_r):
    governed = governed_case(previous_word)
    if governed not in ('nom', 'acc'):
        return None
    if _is_ambiguous_decimal(whole, fraction):
        return None
    words = _speak_decimal(whole, fraction)
    return f'{_sign_word(sign)}{words}' if words else None


_ONE_OR_TWO_DIGITS = js(r'^\d{1,2}$', '')


def _speak_integer(_match, previous_word=None, sign=None, token=None, next_word=None, *_r):
    value = _parse_integer(token)
    if value is None:
        return spell_ukrainian_digits(token) if _ALL_DIGITS.test(token) and not sign else None
    following = _lower(next_word)
    if _may_be_year(token, following):
        return None
    # "о 18 годині", "до 18 години": the hour of the clock, an ordinal. "до 21 години" may also count
    # twenty-one hours and stays; "години" without a preposition is the plural of a count ("2 години").
    if not sign and _ONE_OR_TWO_DIGITS.test(token) and 1 <= value <= 24:
        # "до 9 ранку", "з 9 ранку до 6 вечора", "о 2 ночі": an hour of the day, an ordinal in the
        # case of its preposition. "дня" after 1 also counts one day ("до 1 дня").
        if value <= 12 and (following in CLOCK_PART_OF_DAY or (following == 'дня' and value >= 2)):
            form = _time_form_for(previous_word)
            return ordinal_to_ukrainian_words(value, form) if form else None
        if following == 'годині':
            return f"{ordinal_to_ukrainian_words(value, 'f_loc')}"
        if following == 'години' and governed_case(previous_word) == 'gen':
            return None if plural_class(value) == 0 else f"{ordinal_to_ukrainian_words(value, 'f_gen')}"
    # A unit, scale or currency symbol the passes before left as written: so does the number.
    if next_word and (next_word in UNIT_FORMS or next_word in AMOUNT_SCALES or next_word in CURRENCIES):
        return None
    around = _governed_case_around(previous_word, next_word)
    governed = None if sign and around != 'nom' else around
    # "до 18", "з 10 до 18": an hour of the clock as often as a count; without a noun behind it
    # the text does not say which.
    if governed == 'gen' and value <= 24 and (not following or governed_case(following) != 'nom'):
        return None
    return _speak_count(token, _agreement_for(value, governed, next_word), sign)


PASSES_AFTER_LIST_MARKERS: list[SpeakPass] = [
    # "5 млн", "2 тис. грн", "1,5 млн грн" ("одна ціла п'ять десятих мільйона гривень"). After a
    # scale word the currency is always the genitive plural.
    SpeakPass(
        'amount_scale_uk',
        js(
            PREVIOUS_WORD + NOT_AFTER_VALUE + r'(\d{1,3})(?:,(\d{1,3}))?[ \t ]?(тис|млн|млрд)(?![\p{L}])' + ABBREVIATION_DOT
            + r'(?:[ \t ]?(' + CURRENCY_SUFFIX_SOURCE + r')(?![\p{L}])' + ABBREVIATION_DOT + r')?(?![.,]\d)',
            'gu',
        ),
        _speak_amount_scale,
    ),
    # "₴150", "$5.99", "€1 250,50".
    SpeakPass(
        'currency_prefix_uk',
        js(
            PREVIOUS_WORD + r'(?<![\p{L}\p{N}_])(' + CURRENCY_PREFIX_SOURCE
            + r')[ \t ]?(\d{1,3}(?:[,   ]\d{3})+(?!\d)|\d+)(?:[.,](\d{2}))?(?![\p{N}]|[.,]\d)',
            'gu',
        ),
        _speak_currency_prefix,
    ),
    # "150 грн", "5,50 ₴", "20 €", "1 250 USD".
    SpeakPass(
        'currency_suffix_uk',
        js(
            PREVIOUS_WORD + NOT_AFTER_VALUE + r'(' + INTEGER_SOURCE + r')(?:[.,](\d{2}))?[ \t ]?(' + CURRENCY_SUFFIX_SOURCE
            + r')(?![\p{L}])' + ABBREVIATION_DOT,
            'gu',
        ),
        _speak_currency_suffix,
    ),
    SpeakPass(
        'percent_uk',
        js(PREVIOUS_WORD + SIGNED_START + r'(' + INTEGER_SOURCE + r')(?:,(\d{1,3}))?[ \t ]?%', 'gu'),
        _speak_percent,
    ),
    SpeakPass(
        'unit_uk',
        js(
            PREVIOUS_WORD + SIGNED_START + r'(' + INTEGER_SOURCE + r')(?:,(\d{1,3}))?[ \t ]?(' + UNIT_SOURCE
            + r')(?![\p{L}\p{N}²³/])' + ABBREVIATION_DOT,
            'gu',
        ),
        _speak_unit,
    ),
    # "5–7 днів", "2-3 години", "5–7 км": both ends agree with the noun behind the range, or with the
    # unit, which takes the form the second end asks for.
    SpeakPass(
        'number_range_uk',
        js(
            PREVIOUS_WORD + NOT_AFTER_VALUE + r'(\d{1,6})[ \t ]?[–—-][ \t ]?(\d{1,6})(?:[ \t ]?(' + UNIT_SOURCE
            + r'|' + CURRENCY_SUFFIX_SOURCE + r'|%)(?![\p{L}\p{N}²³/])' + ABBREVIATION_DOT + r')?' + NOT_BEFORE_VALUE + NEXT_WORD,
            'gu',
        ),
        _speak_number_range,
    ),
    # "від 5 до 7 днів", "з 2 до 4 годин": both values in the genitive when a noun follows the second.
    # Without one ("з 10 до 18") they may be hours of the clock and stay.
    SpeakPass(
        'from_to_uk',
        js(PREVIOUS_WORD + NOT_AFTER_VALUE + r'(\d{1,6})[ \t ]+до[ \t ]+(\d{1,6})' + NOT_BEFORE_VALUE + NEXT_WORD, 'gu'),
        _speak_from_to,
    ),
    # "3,5" is "три цілих п'ять десятих"; "3.5" (a version, a date or an English decimal) stays.
    SpeakPass('decimal_uk', js(PREVIOUS_WORD + SIGNED_START + r'(\d+),(\d+)' + NOT_BEFORE_VALUE, 'gu'), _speak_decimal_pass),
    SpeakPass(
        'integer_uk',
        js(PREVIOUS_WORD + SIGNED_START + r'(' + INTEGER_SOURCE + r')' + NOT_BEFORE_VALUE + NEXT_WORD, 'gu'),
        _speak_integer,
    ),
]

# All passes in speaking order (the TS hint layer runs them over the optimizer's input; not ported).
UKRAINIAN_SPEAK_PASSES: list[SpeakPass] = [*PASSES_BEFORE_LIST_MARKERS, *PASSES_AFTER_LIST_MARKERS]


def _run_passes(text: str, passes: list[SpeakPass], applied_rules: list[str]) -> str:
    result = text
    for speak_pass in passes:

        def callback(*args, _pass=speak_pass):
            match = args[0]
            spoken = _pass.speak(match, *args[1:-2])
            return match if spoken is None else spoken

        result = replace_with_tracking(result, speak_pass.pattern, callback, speak_pass.label, applied_rules)
    return result


def optimize_ukrainian_tts_text(text: str, options: Optional[TtsOptimizeOptions] = None) -> TtsAlgorithmOptimizationResult:
    """``optimizeUkrainianTtsText``; of the options only ``starts_inside_line`` and
    ``hold_list_opener`` count."""
    result = text or ''
    applied_rules: list[str] = []
    if not js_trim(result):
        return TtsAlgorithmOptimizationResult(result, applied_rules, 'uk')

    result = _run_passes(result, PASSES_BEFORE_LIST_MARKERS, applied_rules)
    # "1. Встановити" opens a list: "Перше: Встановити", as the neuter of "по-перше".
    result = replace_ordered_sequence_markers(
        result,
        lambda index: _capitalize(ordinal_to_ukrainian_words(index, 'n_nom') or ''),
        'list_marker_uk',
        applied_rules,
        starts_inside_line=bool(options and options.starts_inside_line),
        hold_list_opener=bool(options and options.hold_list_opener),
    )
    result = _run_passes(result, PASSES_AFTER_LIST_MARKERS, applied_rules)

    return TtsAlgorithmOptimizationResult(finalize_optimized_text(result), applied_rules, 'uk')


def ukrainian_count(value, forms) -> str:
    """``ukrainianCount``: a count with its noun in words, nominative ("п'ять рядків", "один
    стовпець"), for fixed sentences. ``forms`` has gender, one, few, many (a dict or NounForms)."""
    get = forms.get if isinstance(forms, dict) else lambda key: getattr(forms, key)
    count = max(0, int(value))
    noun_forms = NounForms(get('gender'), get('one'), get('few'), get('many'), get('one'))
    return f"{integer_to_ukrainian_words(count, get('gender'))} {noun_form_for(noun_forms, count, 'nom')}"
