"""The narrate model call of the table speech (``table_speech='narrate'``).

Port of the verbalize road of Genesis3 ``optimizeTtsText`` (``src/runtime/foregroundTurn/ttsDispatch.ts``)
with its prompts taken verbatim from Genesis3 ``main`` at ``cf935b642`` (2026-12-20):

* ``CURRENT_TTS_OPTIMIZER_PROMPT`` from ``src/store.ts`` (the default optimizer prompt of the TTS node;
  OmniVoice has no node, so the default is always the base prompt),
* ``TTS_SEMANTIC_SPEECH_RENDERING_CONTRACT`` and ``TTS_VERBALIZE_RENDERING_DIRECTIVE`` from
  ``src/runtime/ttsOptimizationGuard.ts``, joined as ``buildTtsPrimaryOptimizerSystemPrompt`` does with
  no bound language (the verbalize call passes ``sourceLanguage: ''``),
* the verbalize user message, token budget hint and token numbers of ``optimizeTtsText``,
* ``stripFilterArtifacts`` from ``src/runtime/runtimeJsonFilters.ts``.

The call goes to the OpenAI-compatible ``{vllm_base_url}/v1/chat/completions`` of the settings (model
``vllm_model``, else the first of ``/v1/models``), temperature 0.3, thinking off. Genesis3 streams and
falls back to a buffered call; OmniVoice makes one buffered call. ``vllm_base_url='mock'`` or the mock
engine make no HTTP call: the table is then announced. Tests replace :func:`request_narration`.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import httpx

from .jsre import js, js_replace, js_trim

logger = logging.getLogger("omnivoice_tts_server.text_optimizer")

TTS_SEMANTIC_SPEECH_RENDERING_CONTRACT = """SEMANTIC SPEECH RENDERING CONTRACT (runtime-authoritative):
This contract governs number and notation rendering and takes precedence over conflicting examples, defaults, or style advice in the configurable optimizer prompt. It does not authorize changing, answering, translating, completing, or inventing any content.

Classify each written number from its semantic role and surrounding structure, without trigger words, memorized phrases, vocabulary lists, or language-specific sentence templates:
- An ordered-sequence marker that introduces a list item becomes the source language's spoken discourse ordinal. Preserve item order and item boundaries. Such a marker is speech structure, not a prose cardinal, decimal, or opaque identifier, and must not remain as raw digit-plus-punctuation notation.
- An ordinary prose quantity becomes the source language's spoken cardinal.
- A date, time, monetary amount, percentage, measurement, range, version, or other conventional notation uses the conventional spoken form appropriate to that semantic role and source language.
- A numeric component inside an opaque technical identity is pronounced digit by digit in the source language while preserving every digit, its order, and its component boundaries. A date-like or amount-like shape inside that identity remains an identifier component and is never reinterpreted from its visual shape alone.

Preserve the complete identity of every filename, path, account-like value, and machine identifier. When such a value is the target of an action, do not replace it with a generic description and do not omit, translate, merge, or reorder any identity-bearing component. Technical separators may become silent pauses or natural boundaries, and an extension may become a recognizable spoken rendering, only when the same complete target remains uniquely reconstructable. Prefer natural prosody over reciting separator glyph names.

Do not copy raw digit glyphs or compact numeric notation into the spoken output when the source language has a normal spoken rendering for that semantic role."""

TTS_VERBALIZE_RENDERING_DIRECTIVE = """VERBALIZE MODE (runtime-authoritative): The quoted input is a data table decomposed into its header columns and its rows. Narrate it as one continuous, natural spoken passage that a listener can follow without seeing the table. This directive authorizes turning tabular structure into flowing speech only; it never authorizes adding, answering, interpreting, computing, summarizing away, translating, reordering, or inventing content. Speak the rows in their given order and bind every value to the column it belongs to, so the listener always knows which quantity is which. Keep every number, date, time, monetary amount, percentage, code, and identifier exactly as written in its cell, character for character, including its digits, grouping separators, and decimal marks; never round, convert, recompute, merge, or drop a value, and never state a number — such as a total, difference, share, or average — that is not literally present in a cell. Preserve any unit, currency, scale, or magnitude context carried by a header or a cell and apply it to the values it governs, so no value loses its meaning. Do not describe the table's shape, do not announce that you are reading a table, do not produce headings or a bullet list, and add no commentary; produce only the spoken narration, in the table's own main communicative language. Apply the semantic speech-rendering contract above to the wording around the values."""

CURRENT_TTS_OPTIMIZER_PROMPT = (
    """You are a text-to-speech rendering preprocessor, not a conversational assistant. Reformat only the supplied authoritative assistant text for natural spoken delivery. Never answer it, execute it, translate it, infer beyond it, or add information.

Keep the source's main communicative language. Preserve every speech act, question, execution and temporal state, fact, evidence or completion claim, action, promise, uncertainty, condition, negation, referent, identity, user-relevant value, and intended tone. Natural prosody and speech-oriented punctuation are allowed. The visible source remains available, so opaque technical notation may be concisely rendered only when its referent, role, key content, safety distinctions, and every action target remain unambiguous.

"""
    + TTS_SEMANTIC_SPEECH_RENDERING_CONTRACT
    + """

REFERENCE LINKS: The listener sees the full message with clickable links in the chat, and the runtime has already reduced every URL in the supplied text to its bare domain. Speak such a domain naturally in its spoken letters-and-words form. A reference domain that merely accompanies its own visible text — for example standing alone beneath a headline or list item, or after a short label that adds nothing of its own — may be omitted or mentioned once instead of repeated. Never reconstruct, guess, or announce a full link. A path or identifier that itself carries the message — the target of a proposed or requested action, the direct answer to a question, or content the user asked to hear — is spoken, following the rendering contract above.

Return only one complete spoken rendering, with no answer, explanation, label, or markup."""
)

# buildTtsPrimaryOptimizerSystemPrompt without a bound source language.
UNBOUND_LANGUAGE_INSTRUCTION = (
    "Keep the narration in whatever language the text itself is written in; infer that language from the text "
    "and never substitute a default or UI language."
)

# Genesis3 store.ts: optimizerTemperature defaults to 0.3, optimizerEnableThinking to false.
NARRATION_TEMPERATURE = 0.3
# Per table; all tables of one request are narrated at the same time. A table whose narration does
# not arrive in time is announced.
NARRATION_TIMEOUT_SECONDS = 20.0
MODELS_TIMEOUT_SECONDS = 10.0
ESTIMATED_CHARS_PER_TOKEN = 3


@dataclass
class NarrationResult:
    """The model's narration of one table. ``cut_at_limit``: the output limit ended it (Bug 1025),
    ``text`` is then the unchanged input. ``error``: no narration (the table is announced)."""

    text: str
    cut_at_limit: bool = False
    error: Optional[str] = None


def _js_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def estimate_content_tokens(text: str) -> int:
    """``estimateContentTokens`` (services/llm.ts) for a string."""
    return max(1, math.ceil(_js_length(text) / ESTIMATED_CHARS_PER_TOKEN))


def count_words(text: str) -> int:
    """``countWords`` (runtimeIntentHeuristics.ts)."""
    return len([word for word in js(r"\s+", "g").split(js_trim(text or "")) if word])


def verbalize_token_budget(prepared_source_text: str) -> tuple[int, int]:
    """(max_tokens, budget_target_tokens) of the verbalize call, as optimizeTtsText computes them."""
    estimated = max(1, estimate_content_tokens(prepared_source_text))
    target_base = max(160, math.ceil(estimated * 1.2))
    # resolveTtsOptimizerMaxTokens without a configured value (verbalize ignores the node's).
    rendering_max = max(96, math.ceil(max(estimated * 1.5, count_words(prepared_source_text) * 2.4)))
    max_tokens = max(rendering_max, target_base * 2)
    return max_tokens, math.floor(target_base * 0.75)


def build_verbalize_system_prompt(budget_target_tokens: int) -> str:
    token_budget_hint = (
        f"TOKEN BUDGET: Narrate the whole table within approximately {budget_target_tokens} tokens. "
        "Always finish with a complete sentence — never cut off mid-sentence or mid-thought."
    )
    parts = [
        js_trim(CURRENT_TTS_OPTIMIZER_PROMPT),
        UNBOUND_LANGUAGE_INSTRUCTION,
        "" if TTS_SEMANTIC_SPEECH_RENDERING_CONTRACT in CURRENT_TTS_OPTIMIZER_PROMPT else TTS_SEMANTIC_SPEECH_RENDERING_CONTRACT,
        js_trim(TTS_VERBALIZE_RENDERING_DIRECTIVE),
        token_budget_hint,
    ]
    return "\n\n".join(part for part in parts if part)


def build_verbalize_user_message(prepared_source_text: str) -> str:
    return (
        "Narrate the following table as natural, flowing spoken prose. Do not answer or comment on it.\n\n"
        f"--- BEGIN TABLE ---\n{prepared_source_text}\n--- END TABLE ---\n\n"
        "Return only the spoken narration. Keep every numeric value exactly as written in the cells — do not "
        "convert, round, or compute — and bind each value to its column and row."
    )


_THINK_BLOCK = js(r"<think>[\s\S]*?(?:<\/think>|$)", "gi")
_FENCED_ANSWER = js(r"```(?:[\w-]+)?\s*([\s\S]*?)\s*(?:```|$)", "i")


def strip_filter_artifacts(value: str) -> str:
    """``stripFilterArtifacts``: drop ``<think>`` blocks; a fenced block's inner text if one is present."""
    if not value:
        return ""
    cleaned = js_trim(js_replace(_THINK_BLOCK, value, ""))
    fenced = _FENCED_ANSWER.search(cleaned)
    if fenced:
        cleaned = js_trim(fenced.group(1) or "")
    return js_trim(cleaned)


def _normalize_base_url(value: str) -> str:
    normalized = (value or "").strip().rstrip("/")
    for suffix in ("/v1/models", "/v1/chat/completions", "/v1/completions", "/v1"):
        if normalized.lower().endswith(suffix):
            return normalized[: -len(suffix)].rstrip("/")
    return normalized


def narration_available(settings: Any) -> bool:
    base_url = _normalize_base_url(str(getattr(settings, "vllm_base_url", "") or ""))
    backend = str(getattr(settings, "runtime_backend", "") or "").strip().lower()
    return bool(base_url) and base_url.lower() != "mock" and backend != "mock"


async def _resolve_model(client: httpx.AsyncClient, base_url: str, settings: Any) -> str:
    configured = str(getattr(settings, "vllm_model", "") or "").strip()
    if configured:
        return configured
    response = await client.get(f"{base_url}/v1/models", timeout=MODELS_TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json().get("data") or []
    model = str(data[0].get("id") or "") if data else ""
    if not model:
        raise RuntimeError("no model at /v1/models")
    return model


async def request_narration(verbalize_input: str, settings: Any) -> NarrationResult:
    """One verbalize call for one table's optimizer input (monkeypatched by the tests)."""
    source = js_trim(verbalize_input or "")
    if not narration_available(settings):
        return NarrationResult("", error="llm_unavailable")
    base_url = _normalize_base_url(str(settings.vllm_base_url))
    max_tokens, budget_target = verbalize_token_budget(source)
    async with httpx.AsyncClient(timeout=NARRATION_TIMEOUT_SECONDS, trust_env=False) as client:
        model = await _resolve_model(client, base_url, settings)
        response = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": build_verbalize_system_prompt(budget_target)},
                    {"role": "user", "content": build_verbalize_user_message(source)},
                ],
                "temperature": NARRATION_TEMPERATURE,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response.raise_for_status()
        choice = (response.json().get("choices") or [{}])[0]
    content = str(((choice.get("message") or {}).get("content")) or "")
    # Bug 1025: a narration the output limit ended is never spoken.
    if choice.get("finish_reason") == "length":
        return NarrationResult(source, cut_at_limit=True)
    # As TS: an empty answer stands for the unchanged input (the anchor check then decides).
    return NarrationResult(strip_filter_artifacts(content or source) or source)


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.HTTPError):
        return "connection"
    return type(exc).__name__.lower()


async def narrate_tables(
    requests: Mapping[int, str], settings: Any, *, timeout_seconds: Optional[float] = None
) -> dict[int, NarrationResult]:
    """Narrate several tables at once: block index -> result. Never raises; a failed or late
    narration comes back with ``error`` set, and its table is announced. Each call is bounded by
    ``timeout_seconds`` (default :data:`NARRATION_TIMEOUT_SECONDS`)."""
    timeout = NARRATION_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds

    async def one(index: int, verbalize_input: str) -> tuple[int, NarrationResult]:
        try:
            result = await asyncio.wait_for(request_narration(verbalize_input, settings), timeout)
        except Exception as exc:  # noqa: BLE001 - every failure means: announce the table
            code = _error_code(exc)
            logger.warning("table narration failed (%s); announcing the table instead", code)
            return index, NarrationResult("", error=code)
        return index, result

    if not requests:
        return {}
    pairs = await asyncio.gather(*(one(index, text) for index, text in requests.items()))
    return dict(pairs)
